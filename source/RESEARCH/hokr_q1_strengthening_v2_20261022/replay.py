"""Frozen, post-hoc diagnostics. Never trains, selects, or unlocks a dataset."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import hashlib
import json
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter, label

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FORMAL = ROOT / 'RESEARCH/method_parallel_v1/q1_three_methods_formal_v1_20261019'
sys.path[:0] = [str(FORMAL / 'evaluation_2025'), str(FORMAL), str(ROOT)]
import common as fc
import common_2025 as ec
from data import StrongCases, SeedCases
from models import StrongReconstruction, build_corrector

ARMS = ('unet_coords', 'cams_hidden', 'climate_hidden')
KEYS = ('features', 'climate_pair', 'p0', 'keep', 'observed', 'latent',
        'kernel_base', 'prior_cams', 'prior_climate')


def sha(p):
    return fc.sha(p)


def write(p, obj):
    fc.write(p, obj)


def utc():
    return datetime.now(timezone.utc).isoformat()


def selected_path(arm, seed):
    return fc.run_dir('strong', seed) if arm == 'unet_coords' else fc.run_dir('corrector', seed, arm)


def freeze():
    if (HERE / 'FREEZE.json').exists():
        verify()
        return
    ec.verify_sources_2025()
    ec.verify_selected()
    paths = [HERE / 'PREREG.md', HERE / 'replay.py', HERE / 'aggregate.py', HERE / 'RUNTIME_DIAGNOSIS.json']
    paths += [FORMAL / f for f in ('FREEZE.json', 'FREEZE_SELECTED.json')]
    paths += [FORMAL / 'evaluation_2025' / f for f in
              ('FREEZE_2025_CASES.json', 'FREEZE_2025_SOURCE.json', 'ROWS_2025.json')]
    paths += [fc.BASE_CACHE / 'manifest.json', fc.KERNEL / 'KERNEL_FREEZE.json',
              ec.BASE_CACHE_2025, ec.KERNEL_FREEZE_2025]
    for seed in fc.SEEDS:
        paths += [fc.seed_cache(seed) / 'manifest.json', fc.seed_cache(seed) / 'INPUT_FREEZE.json',
                  ec.SEED_2025[seed] / 'manifest.json']
        for arm in ARMS:
            paths += [selected_path(arm, seed) / f for f in ('selected.pt', 'selected_dev.json', 'manifest.json')]
    payload = {'created_utc': utc(), 'scope': 'post-hoc frozen replay, not new blind confirmation',
               'files': {str(p.relative_to(ROOT)): sha(p) for p in paths}}
    write(HERE / 'FREEZE.json', payload)
    print(json.dumps({'frozen': len(paths), 'sha256': sha(HERE / 'FREEZE.json')}), flush=True)


def verify():
    d = json.loads((HERE / 'FREEZE.json').read_text())
    for p, h in d['files'].items():
        if sha(ROOT / p) != h:
            raise RuntimeError('Supplement freeze mismatch: ' + p)


def thresholds():
    p = HERE / 'TRAIN_THRESHOLDS.json'
    if p.exists():
        d = json.loads(p.read_text())
        if d['freeze_sha256'] != sha(HERE / 'FREEZE.json'):
            raise RuntimeError('thresholds do not match the freeze')
        return d
    manifest = json.loads((fc.BASE_CACHE / 'manifest.json').read_text())
    values = {r: [] for r in fc.REGIONS}
    count = {r: 0 for r in fc.REGIONS}
    for i, r in enumerate(manifest['records']):
        if r['split'] != 'train':
            continue
        if r['date'][:4] not in ('2022', '2023'):
            raise RuntimeError('non-training date in thresholds')
        fc.assert_no_2025([r])
        q = fc.BASE_CACHE / r['file']
        if sha(q) != r['sha256']:
            raise RuntimeError('threshold source mismatch')
        with np.load(q, allow_pickle=False) as z:
            valid = (z['xs'][1] > .5) | (z['miss'][0] > .5)
            v = z['y'][0][valid].astype(np.float64)
            if not np.isfinite(v).all():
                raise RuntimeError('nonfinite training threshold')
            values[r['region']].append(v)
            count[r['region']] += 1
        if i % 200 == 0:
            print(json.dumps({'threshold_cases_scanned': i}), flush=True)
    out = {'created_utc': utc(), 'freeze_sha256': sha(HERE / 'FREEZE.json'),
           'method': 'numpy linear quantiles, all target-valid training pixels, regionwise',
           'units': '1e15 molecules cm^-2', 'regions': {}}
    for region, arrays in values.items():
        v = np.concatenate(arrays)
        q = np.quantile(v, [.9, .95], method='linear')
        out['regions'][region] = {'cases': count[region], 'pixels': len(v),
                                  'q90_log10': float(q[0]), 'q95_log10': float(q[1]),
                                  'q90_linear': float(10 ** q[0]), 'q95_linear': float(10 ** q[1])}
    write(p, out)
    return out


def reference(year, arm, seed):
    if year == 2024:
        return json.loads((selected_path(arm, seed) / 'selected_dev.json').read_text())
    key = f'strong_s{seed}' if arm == 'unet_coords' else f'{arm}_s{seed}'
    return json.loads((FORMAL / 'evaluation_2025/ROWS_2025.json').read_text())[key]


def cases_for(year, arm, seed):
    if year == 2024:
        sm = json.loads((fc.seed_cache(seed) / 'manifest.json').read_text())
        if arm == 'unet_coords':
            records = [r for r in json.loads((fc.BASE_CACHE / 'manifest.json').read_text())['records']
                       if r['split'] == 'dev']
            cases = StrongCases(records)
        else:
            records = [r for r in sm['records'] if r['split'] == 'dev']
            cases = SeedCases(records, True)
            cases.bind(fc.seed_cache(seed))
    else:
        sm = json.loads((ec.SEED_2025[seed] / 'manifest.json').read_text())
        if arm == 'unet_coords':
            records = json.loads(ec.BASE_CACHE_2025.read_text())['records']
            cases = ec.Strong2025Cases(records)
        else:
            records = sm['records']
            cases = ec.Seed2025Cases(seed, records, True)
    return cases, sm


def geometry(c, pred):
    y = c['y'][0].numpy()
    miss = c['miss'][0].numpy().astype(bool)
    keep = (c['xs'][1].numpy() > .5) if 'xs' in c else c['keep'][0].numpy().astype(bool)
    if np.any(keep & miss) or not miss.any() or not keep.any():
        raise RuntimeError('invalid mask relation')
    if not np.isfinite(pred).all() or not np.isfinite(y[miss]).all():
        raise FloatingPointError('nonfinite prediction/target')
    dist = distance_transform_edt(~keep)
    lab, _ = label(miss)
    area = np.bincount(lab.ravel())[lab]
    return {'prediction': pred[miss], 'target': y[miss],
            'hidden_index': np.flatnonzero(miss), 'shape': np.array(y.shape),
            'distance_cells': dist[miss].astype(np.float32),
            'component_area': area[miss].astype(np.int32),
            'keep_fraction': np.array(keep.mean()),
            'region': np.array(c['region']), 'date': np.array(c['date']), 'donor': np.array(c['donor'])}


def metrics(a, region, th):
    pred = a['prediction'].astype(np.float64)
    target = a['target'].astype(np.float64)
    with np.errstate(over='raise', invalid='raise'):
        pe, te = 10.0 ** pred, 10.0 ** target
        de, dl = pe - te, pred - target
    d = a['distance_cells']
    area = a['component_area']
    f = float(a['keep_fraction'])
    groups = {'all': np.ones(len(pred), bool),
              'tail90': target > th['regions'][region]['q90_log10'],
              'tail95': target > th['regions'][region]['q95_log10'],
              'distance_0_2': d <= 2, 'distance_2_5': (d > 2) & (d <= 5),
              'distance_gt5': d > 5,
              'component_lt100': area < 100,
              'component_100_999': (area >= 100) & (area < 1000),
              'component_ge1000': area >= 1000,
              'support_lt10pct': np.full(len(pred), f < .1),
              'support_10_30pct': np.full(len(pred), .1 <= f < .3),
              'support_ge30pct': np.full(len(pred), f >= .3)}
    rows = []
    for group, m in groups.items():
        if not m.any():
            continue
        vals = {'mae_log10': float(np.abs(dl[m]).mean()),
                'mae_linear': float(np.abs(de[m]).mean()),
                'bias_linear': float(de[m].mean()),
                'mse_linear': float(np.square(de[m]).mean())}
        if not all(np.isfinite(x) for x in vals.values()):
            raise FloatingPointError('nonfinite supplemental metrics')
        rows.append({'group': group, 'n': int(m.sum()), **vals})
    return rows


@torch.no_grad()
def unet_predictions(model, cases):
    for idx in range(len(cases)):
        c = cases[idx]
        h, w = c['y'].shape[-2:]
        total, den = np.zeros((h, w)), np.zeros((h, w))
        edge = np.maximum(.1, 1 - np.abs(np.linspace(-1, 1, 40)))
        weight = edge[:, None] * edge[None, :]
        positions = [(i, j) for i in ec.starts(h) for j in ec.starts(w)]
        for start in range(0, len(positions), 12):
            crops = positions[start:start + 12]
            inputs = [torch.stack([c[k][:, i:i+40, j:j+40] for i, j in crops]).cuda()
                      for k in ('xs', 'xt', 'xc', 'extra')]
            pred = model(*inputs)[:, 0].cpu().numpy()
            for (i, j), p in zip(crops, pred):
                total[i:i+40, j:j+40] += p * weight
                den[i:i+40, j:j+40] += weight
        yield c, total / den
        cases.cache.clear()


@torch.no_grad()
def corrector_predictions(model, cases):
    for region in fc.REGIONS:
        ids = [i for i, r in enumerate(cases.records) if r['region'] == region]
        for start in range(0, len(ids), 8):
            batch = [cases[i] for i in ids[start:start+8]]
            p = model(*[torch.stack([c[k] for c in batch]).cuda() for k in KEYS]).cpu().numpy()
            for c, pred in zip(batch, p):
                yield c, pred[0]
            cases.cache.clear()


def replay(year, arm, seed, th):
    out = HERE / 'replay' / str(year) / f'{arm}_s{seed}'
    done = out / 'manifest.json'
    if done.exists():
        m = json.loads(done.read_text())
        if m['freeze_sha256'] != sha(HERE / 'FREEZE.json'):
            raise RuntimeError('completed output freeze mismatch')
        for f, h in m['files'].items():
            if sha(out / f) != h:
                raise RuntimeError('completed output changed')
        print(json.dumps({'skip_verified': str(out)}), flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    cases, sm = cases_for(year, arm, seed)
    model = StrongReconstruction() if arm == 'unet_coords' else build_corrector(arm, sm['statistics'], sm['latent_statistics'])
    model.load_state_dict(torch.load(selected_path(arm, seed) / 'selected.pt', map_location='cpu', weights_only=True))
    model.cuda().eval()
    ref = {(r['region'], r['date'], r['donor']): r for r in reference(year, arm, seed)}
    iterator = unet_predictions(model, cases) if arm == 'unet_coords' else corrector_predictions(model, cases)
    rows, files, max_diff = [], {}, 0.0
    seen = set()
    started = time.monotonic()
    for i, (c, pred) in enumerate(iterator):
        key = (c['region'], c['date'], c['donor'])
        if key in seen or key not in ref:
            raise RuntimeError('unexpected/duplicate replay identity')
        seen.add(key)
        a = geometry(c, pred)
        # Match original dtype/subtraction before float64 physical diagnostics.
        mae = float(np.abs(a['prediction'] - a['target']).mean())
        delta = abs(mae - ref[key]['mae'])
        max_diff = max(max_diff, delta)
        if delta > 1e-7 or len(a['prediction']) != ref[key]['n_hidden']:
            raise RuntimeError(f'log-MAE replay mismatch {key}: {delta}')
        name = c['file']
        q = out / name
        tmp = q.with_suffix('.npz.tmp')
        with tmp.open('wb') as f:
            np.savez_compressed(f, **a)
        tmp.replace(q)
        files[name] = sha(q)
        for row in metrics(a, c['region'], th):
            rows.append({'year': year, 'arm': arm, 'seed': seed, 'region': key[0],
                         'date': key[1], 'donor': key[2], **row})
        if (i + 1) % 100 == 0:
            status = {'updated_utc': utc(), 'state': 'running', 'year': year, 'arm': arm,
                      'seed': seed, 'completed_cases': i+1, 'total_cases': len(cases),
                      'max_log_replay_difference': max_diff, 'elapsed_s': time.monotonic()-started}
            write(HERE / 'status.json', status)
            print(json.dumps(status), flush=True)
    if seen != set(ref):
        raise RuntimeError('replay case set differs from reference')
    write(out / 'case_metrics.json', rows)
    files['case_metrics.json'] = sha(out / 'case_metrics.json')
    write(done, {'created_utc': utc(), 'freeze_sha256': sha(HERE / 'FREEZE.json'),
                 'checkpoint_sha256': sha(selected_path(arm, seed) / 'selected.pt'),
                 'thresholds_sha256': sha(HERE / 'TRAIN_THRESHOLDS.json'),
                 'year': year, 'arm': arm, 'seed': seed, 'cases': len(seen),
                 'max_log_replay_difference': max_diff, 'elapsed_s': time.monotonic()-started,
                 'files': files})
    print(json.dumps({'completed': str(out), 'max_difference': max_diff}), flush=True)
    del model, cases
    gc.collect()
    torch.cuda.empty_cache()


def selftest():
    th = {'regions': {'ncp': {'q90_log10': .5, 'q95_log10': 1.5}}}
    a = {'prediction': np.array([0., 2.]), 'target': np.array([0., 1.]),
         'distance_cells': np.array([1., 6.]), 'component_area': np.array([10, 1000]),
         'keep_fraction': np.array(.2)}
    r = {x['group']: x for x in metrics(a, 'ncp', th)}
    assert r['all']['mae_log10'] == .5
    assert r['all']['mae_linear'] == 45.
    assert r['all']['bias_linear'] == 45.
    assert r['tail90']['mae_linear'] == 90.
    assert 'tail95' not in r
    assert r['distance_gt5']['n'] == 1
    assert r['component_ge1000']['n'] == 1
    assert r['support_10_30pct']['n'] == 2
    print(json.dumps({'selftest_physical_inverse_masks_empty_groups': True}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('selftest', 'freeze', 'run'))
    args = p.parse_args()
    if args.action == 'selftest':
        selftest()
        return
    if args.action == 'freeze':
        freeze()
        return
    verify()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    th = thresholds()
    for year in (2024, 2025):
        # Match the two archived entry points; do not relax score tolerance.
        torch.use_deterministic_algorithms(year == 2024)
        torch.backends.cudnn.allow_tf32 = year == 2025
        for seed in fc.SEEDS:
            for arm in ARMS:
                replay(year, arm, seed, th)
    write(HERE / 'status.json', {'updated_utc': utc(), 'state': 'replay_complete',
                               'runs': 18, 'cases_per_arm_seed': {'2024': 903, '2025': 941}})


if __name__ == '__main__':
    main()
