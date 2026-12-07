import json
import math
import numpy as np
import torch

from common import (
    BASE_CACHE, CORRECTOR_ARMS, HERE, ROOT, RUNS, SEEDS,
    run_dir, seed_cache, sha, verify_freeze, write,
)
from data import SeedCases, macro
from models import (
    COKRCorrection, HOKRGlobal, HOKRHier, OSLRCorrection,
    Reconstruction, StrongReconstruction,
)


def param_counts():
    stats = {'mean': [0.] * 10, 'std': [1.] * 10,
             'climate_mean': [0.] * 2, 'climate_std': [1.] * 2}
    latent = {'mean': [0.] * 24, 'std': [1.] * 24}
    models = {
        'unet': Reconstruction('unet'),
        'unet_coords': StrongReconstruction('unet_coords'),
        'satellite_coarse': OSLRCorrection('satellite_coarse', stats),
        'satellite_fine': OSLRCorrection('satellite_fine', stats),
        'cams_fit': COKRCorrection('cams_fit', stats, latent),
        'climate_fit': COKRCorrection('climate_fit', stats, latent),
        'cams_unconditioned': COKRCorrection('cams_unconditioned', stats, latent),
        'cams_hidden': HOKRHier('cams_hidden', stats, latent),
        'climate_hidden': HOKRHier('climate_hidden', stats, latent),
        'cams_hidden_global': HOKRGlobal('cams_hidden', stats, latent),
        'climate_hidden_global': HOKRGlobal('climate_hidden', stats, latent),
    }
    expected = {
        'unet': 525818, 'unet_coords': 526250,
        'satellite_coarse': 3857, 'satellite_fine': 3857,
        'cams_fit': 4874, 'climate_fit': 4874, 'cams_unconditioned': 4874,
        'cams_hidden': 4884, 'climate_hidden': 4884,
        'cams_hidden_global': 4874, 'climate_hidden_global': 4874,
    }
    got = {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()}
    if got != expected:
        raise RuntimeError('parameter count mismatch: ' + json.dumps(
            {k: (got[k], expected[k]) for k in expected if got[k] != expected[k]}))
    return got


def check_seed0_cache():
    backbone = run_dir('backbone', 0)
    manifest = json.loads((backbone / 'manifest.json').read_text())
    teacher = sha(backbone / 'selected.pt')
    if manifest['checkpoint_sha256'] != teacher:
        raise RuntimeError('seed-0 backbone wrapper mismatch')
    cache = seed_cache(0)
    m = json.loads((cache / 'manifest.json').read_text())
    if m['teacher_sha256'] != teacher:
        raise RuntimeError('seed-0 cache is not bound to the archive backbone')
    base = json.loads((BASE_CACHE / 'manifest.json').read_text())
    key = lambda r: (r['region'], r['date'], r['donor'], r['split'], r['file'])
    if set(map(key, m['records'])) != set(map(key, base['records'])):
        raise RuntimeError('seed-0 cache record set differs from base cases')
    if len(m['statistics']['mean']) != 10 or len(m['latent_statistics']['mean']) != 24:
        raise RuntimeError('seed-0 cache statistics shapes')
    if not m.get('no_2025'):
        raise RuntimeError('seed-0 cache is not marked no_2025')
    return {'cases': len(m['records']), 'teacher_sha256': teacher}


def check_seed_cache(seed):
    backbone = run_dir('backbone', seed)
    bm = json.loads((backbone / 'manifest.json').read_text())
    teacher = sha(backbone / 'selected.pt')
    if bm['checkpoint_sha256'] != teacher:
        raise RuntimeError(f'seed {seed} backbone wrapper mismatch')
    cache = seed_cache(seed)
    m = json.loads((cache / 'manifest.json').read_text())
    if m['teacher_sha256'] != teacher:
        raise RuntimeError(f'seed {seed} cache is not bound to its backbone')
    if m.get('seed') != seed or not m.get('no_2025'):
        raise RuntimeError(f'seed {seed} cache metadata')
    if len(m['statistics']['mean']) != 10 or len(m['latent_statistics']['mean']) != 24:
        raise RuntimeError(f'seed {seed} cache statistics shapes')
    return {'cases': len(m['records']), 'teacher_sha256': teacher}


def compare_rows(rows, reference, label, tol=1e-10):
    key = lambda r: (r['region'], r['date'], r['donor'])
    ref = {key(r): r for r in reference}
    if set(ref) != set(map(key, rows)):
        raise RuntimeError(label + ': case sets differ')
    delta = max(abs(r['mae'] - ref[key(r)]['mae']) for r in rows)
    if delta > tol:
        raise RuntimeError(label + f': replay differs ({delta})')
    return delta


def check_seed0_replays():
    checks = {}
    source = {
        'backbone': ROOT / 'RESEARCH/runs/q1_cams_full_unet_s0_v1',
        'strong': ROOT / 'RESEARCH/runs/q1_unet_same_information_unet_coords_s0_v2',
        'satellite_coarse': RUNS / 'q1_cams_coarse_satellite_coarse_s0_v1',
        'cams_fit': RUNS / 'q1_ccl_cams_insample_s0_v1',
        'climate_fit': RUNS / 'q1_cka_paired_climate_fit_s0_v1',
        'cams_hidden': RUNS / 'q1_hierarchical_kernel_cams_noaux_s0_v1',
        'climate_hidden': RUNS / 'q1_hokr_hidden_climate_hidden_s0_v1',
    }
    for key, src in source.items():
        if key == 'backbone':
            out = run_dir('backbone', 0)
        elif key == 'strong':
            out = run_dir('strong', 0)
        else:
            out = run_dir('corrector', 0, key)
        if not (out / 'manifest.json').exists():
            raise RuntimeError('seed-0 wrapper missing: ' + key)
        rows = json.loads((out / 'selected_dev.json').read_text())
        ref = json.loads((src / 'selected_dev.json').read_text())
        delta = compare_rows(rows, ref, 'seed0_' + key)
        old = json.loads((src / 'manifest.json').read_text())
        new = json.loads((out / 'manifest.json').read_text())
        if abs(old['macro_mae'] - new['macro_mae']) > 1e-15:
            raise RuntimeError('seed-0 macro replay differs: ' + key)
        checks[key] = {'max_case_mae_difference': delta,
                       'macro_mae': new['macro_mae']}
    return checks


def check_zero_adapter():
    checks = {}
    archive = {
        'satellite_coarse': RUNS / 'q1_cams_coarse_satellite_coarse_s0_v1',
        'cams_fit': RUNS / 'q1_ccl_cams_insample_s0_v1',
        'climate_fit': RUNS / 'q1_cka_paired_climate_fit_s0_v1',
        'cams_hidden': RUNS / 'q1_hierarchical_kernel_cams_noaux_s0_v1',
        'climate_hidden': RUNS / 'q1_hokr_hidden_climate_hidden_s0_v1',
    }
    baseline = {r['region'] + r['date'] + r['donor']: r
                for r in json.loads((seed_cache(0) / 'teacher_dev.json').read_text())}
    for arm, src in archive.items():
        p = src / 'dev_step0000.json'
        if not p.exists():
            raise RuntimeError('missing zero-step dev: ' + str(p))
        rows = json.loads(p.read_text())
        ref = [baseline[r['region'] + r['date'] + r['donor']] for r in rows]
        checks[arm] = compare_rows(rows, ref, arm + '_zero_adapter')
    for arm in ('satellite_fine', 'cams_unconditioned', 'cams_no_aux',
                'cams_hidden_global', 'climate_hidden_global'):
        p = run_dir('corrector', 0, arm) / 'dev_step0000.json'
        if p.exists():
            rows = json.loads(p.read_text())
            ref = [baseline[r['region'] + r['date'] + r['donor']] for r in rows]
            checks[arm] = compare_rows(rows, ref, arm + '_zero_adapter')
    return checks


def check_cams_invariance():
    cache = seed_cache(0)
    manifest = json.loads((cache / 'manifest.json').read_text())
    dev_records = [r for r in manifest['records'] if r['split'] == 'dev'][:2]
    cases = SeedCases(dev_records, with_kernel=True)
    cases.bind(cache)
    batch = [cases[i] for i in range(len(cases))]
    keys = ('features', 'climate_pair', 'p0', 'keep', 'observed', 'latent',
            'kernel_base', 'prior_cams', 'prior_climate')
    tensors = [torch.stack([c[k] for c in batch]).cuda() for k in keys]
    stats, latent_stats = manifest['statistics'], manifest['latent_statistics']

    def load(arm, source):
        model = COKRCorrection(arm, stats, latent_stats)
        model.load_state_dict(torch.load(source / 'selected.pt', map_location='cpu',
                                         weights_only=True))
        return model.cuda().eval()

    cams = load('cams_fit', RUNS / 'q1_ccl_cams_insample_s0_v1')
    climate = load('climate_fit', RUNS / 'q1_cka_paired_climate_fit_s0_v1')
    with torch.no_grad():
        def forward(model, values):
            return model(*values)

        base_cams = forward(cams, tensors)
        base_climate = forward(climate, tensors)
        changed = list(tensors)
        changed[7] = changed[7] + 1.0  # prior_cams
        cams_delta = float((forward(cams, changed) - base_cams).abs().max())
        climate_delta = float((forward(climate, changed) - base_climate).abs().max())
        changed = list(tensors)
        changed[8] = changed[8] + 1.0  # prior_climate
        climate_climate_delta = float((forward(climate, changed) - base_climate).abs().max())
        cams_climate_delta = float((forward(cams, changed) - base_cams).abs().max())
    if cams_delta <= 0:
        raise RuntimeError('CAMS arm ignores prior_cams')
    if climate_delta != 0:
        raise RuntimeError('climate arm still depends on prior_cams')
    if climate_climate_delta <= 0:
        raise RuntimeError('climate arm ignores prior_climate')
    if cams_climate_delta != 0:
        raise RuntimeError('CAMS arm depends on prior_climate')
    return {'cams_prior_cams_delta': cams_delta,
            'climate_prior_cams_delta': climate_delta,
            'climate_prior_climate_delta': climate_climate_delta,
            'cams_prior_climate_delta': cams_climate_delta}


def check_bootstrap():
    from report import block_bootstrap
    rng = np.random.default_rng(7)
    daily = rng.normal(4e-4, 3e-4, 366)
    daily -= daily.mean()
    daily += 5e-4
    out = block_bootstrap(daily, float(daily.mean()), 7, 4000)
    lo, hi = out['ci95']
    if not hi > lo:
        raise RuntimeError('bootstrap interval is degenerate: %r' % (out['ci95'],))
    if not lo <= float(daily.mean()) <= hi:
        raise RuntimeError('bootstrap interval excludes the point estimate')
    if hi - lo > 1e-2:
        raise RuntimeError('bootstrap interval implausibly wide: %r' % (out['ci95'],))
    short = block_bootstrap(daily, float(daily.mean()), 28, 2000)
    if not short['ci95'][1] > short['ci95'][0]:
        raise RuntimeError('28-day bootstrap interval is degenerate')
    return {'7d_ci95': out['ci95'], '28d_ci95': short['ci95'],
            'point': float(daily.mean()), 'reps': out['reps']}


def main():
    verify_freeze()
    result = {'parameter_counts': param_counts(), 'seed0_cache': check_seed0_cache()}
    for seed in SEEDS[1:]:
        if (seed_cache(seed) / 'manifest.json').exists():
            result[f'seed{seed}_cache'] = check_seed_cache(seed)
        else:
            result[f'seed{seed}_cache'] = 'not_built'
    result['seed0_replays'] = check_seed0_replays()
    result['zero_adapter'] = check_zero_adapter()
    result['cams_replacement_invariance'] = check_cams_invariance()
    result['bootstrap'] = check_bootstrap()
    result['pass'] = True
    write(HERE / 'SELFTEST.json', result)
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == '__main__':
    main()
