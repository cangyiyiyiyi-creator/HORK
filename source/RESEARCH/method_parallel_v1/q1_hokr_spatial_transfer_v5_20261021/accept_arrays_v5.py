"""Array-level acceptance: archived tensors vs adapter rebuild, three seeds.

Reference side
  * strong    : `data.StrongCases` (archived npz + kernel cache) -> tiled inference
  * corrector : `data.SeedCases(with_kernel=True)` already carries all nine inputs
    (features, climate_pair, p0, keep, observed, latent, kernel_base,
    prior_cams, prior_climate), fed straight into the frozen corrector with no
    feature re-extraction.

Candidate side
  * case rebuilt from the raw cache by `adapter_v5`; the backbone extracts the
    features, then the same frozen corrector runs.

Verdict rule: every predefined item must be present, finite and within TOL.
A missing item is a failure, never a pass.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adapter_v5 as A  # noqa: E402

TOL = 1e-6
MANIFEST = A.CAMS_CACHE / 'manifest.json'
CORRECTOR_INPUTS = ('features', 'climate_pair', 'p0', 'keep', 'observed',
                    'latent', 'kernel_base', 'prior_cams', 'prior_climate')


def check_starts_identical():
    """The local tiling helper must equal the frozen train.unet_starts."""
    import importlib.util
    saved = sys.path[:]
    sys.path.insert(0, str(A.FORMAL))
    for stale in ('common', 'data', 'train'):
        sys.modules.pop(stale, None)
    spec = importlib.util.spec_from_file_location('formal_train_check', A.FORMAL / 'train.py')
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        for size in (90, 120, 140, 160, 200, 210):
            assert A.unet_starts(size, 40) == module.unet_starts(size, 40), size
        return True
    finally:
        sys.path[:] = saved


def tiled_strong(model, case):
    p = 40
    h, w = case['y'].shape[-2:]
    total = np.zeros((h, w))
    den = np.zeros_like(total)
    edge = np.maximum(.1, 1 - np.abs(np.linspace(-1, 1, p)))
    weight = edge[:, None] * edge[None, :]
    positions = [(i, j) for i in A.unet_starts(h, p) for j in A.unet_starts(w, p)]
    model.eval()
    with torch.no_grad():
        for start in range(0, len(positions), 12):
            crops = positions[start:start + 12]
            inputs = [torch.stack([case[k][:, i:i + p, j:j + p] for i, j in crops]).to(A.DEVICE)
                      for k in ('xs', 'xt', 'xc', 'extra')]
            pred = model(*inputs)[:, 0].cpu().numpy()
            if not np.isfinite(pred).all():
                raise FloatingPointError('prediction')
            for (i, j), a in zip(crops, pred):
                total[i:i + p, j:j + p] += a * weight
                den[i:i + p, j:j + p] += weight
    if not (den > 0).all():
        raise RuntimeError('tiling denominator')
    return total / den


@torch.no_grad()
def ref_corrector_prediction(model, ref_case):
    args = []
    for key in CORRECTOR_INPUTS:
        value = ref_case[key]
        tensor = value if isinstance(value, torch.Tensor) else torch.from_numpy(np.asarray(value))
        args.append(tensor[None].to(A.DEVICE))
    args[3] = args[3].bool()
    out = model(*args)
    prediction = out[0] if isinstance(out, tuple) else out
    return prediction.detach().cpu().numpy()[0, 0]


def main():
    starts_ok = check_starts_identical()
    manifest = json.loads(MANIFEST.read_text())
    dev = [r for r in manifest['records'] if r['split'] == 'dev']
    picks, seen = [], {}
    for r in dev:
        seen.setdefault(r['region'], 0)
        if seen[r['region']] < 2:
            picks.append(r)
            seen[r['region']] += 1

    rows, regions = [], {}
    for seed in (0, 1, 2):
        strong = A.load_strong(seed)
        backbone = A.load_backbone(seed)
        stats, latent_stats = A.seed_stats(seed)
        correctors = {arm: A.load_corrector(seed, arm, stats, latent_stats)
                      for arm in ('cams_hidden', 'climate_hidden')}
        seed_manifest = json.loads((A.fc.seed_cache(seed) / 'manifest.json').read_text())
        seed_index = {r['file']: r for r in seed_manifest['records']}
        for record in picks:
            region = record['region']
            if region not in regions:
                regions[region] = A.Region(region, beta=manifest['regions'][region]['bridge_beta'],
                                           climate_beta=manifest['regions'][region]['climate_bridge_beta'])
            built = regions[region].case(record['date'], record['donor'])
            item = dict(region=region, date=record['date'], donor=record['donor'], seed=seed)

            ref_strong = tiled_strong(strong, A.D.StrongCases([record])[0])
            cand_strong = A.predict_strong(strong, built)
            item['strong_max_abs'] = float(np.max(np.abs(ref_strong - cand_strong)))
            item['strong_finite'] = bool(np.isfinite(cand_strong).all())

            seed_cases = A.D.SeedCases([seed_index[record['file']]], with_kernel=True)
            seed_cases.bind(A.fc.seed_cache(seed))
            ref_case = seed_cases[0]
            missing_keys = [k for k in CORRECTOR_INPUTS if k not in ref_case]
            item['missing_reference_keys'] = missing_keys
            cand_case = dict(built)
            cand_case['observed'] = built['xs'][0:1]
            q = A.seed_quantities(cand_case, backbone)
            for arm, key in (('cams_hidden', 'hokr'), ('climate_hidden', 'climate')):
                if missing_keys:
                    item[f'{key}_max_abs'] = None
                    item[f'{key}_finite'] = None
                    continue
                ref_pred = ref_corrector_prediction(correctors[arm], ref_case)
                cand_pred = A.predict_corrector(correctors[arm], cand_case, q)
                item[f'{key}_max_abs'] = float(np.max(np.abs(ref_pred - cand_pred)))
                item[f'{key}_finite'] = bool(np.isfinite(cand_pred).all())
            item['complete'] = bool(not missing_keys)
            item['ok'] = bool(item['complete'] and item['strong_finite']
                              and item['hokr_finite'] and item['climate_finite']
                              and max(item['strong_max_abs'], item['hokr_max_abs'],
                                      item['climate_max_abs']) <= TOL)
            rows.append(item)
            fmt = lambda v: 'missing' if v is None else f'{v:.3e}'
            print(f"s{seed} {region:4s} {record['date']} strong={item['strong_max_abs']:.3e} "
                  f"hokr={fmt(item['hokr_max_abs'])} climate={fmt(item['climate_max_abs'])} "
                  f"ok={item['ok']}", flush=True)

    expected = {(seed, r['region'], r['date'], r['donor'])
                for seed in (0, 1, 2) for r in picks}
    present = {(r['seed'], r['region'], r['date'], r['donor']) for r in rows}
    missing_cells = sorted(expected - present)
    arms_expected = {'strong', 'hokr', 'climate'}
    arms_missing = [r for r in rows if any(r.get(f'{a}_max_abs') is None for a in arms_expected)]
    missing = [r for r in rows if not r.get('complete')] + arms_missing
    bad = [r for r in rows if not r.get('ok')]
    payload = dict(tolerance=TOL, starts_helper_identical=starts_ok,
                   comparisons=len(rows), model_comparisons=len(rows) * 3,
                   expected_cells=len(expected), present_cells=len(present),
                   missing_cells=missing_cells,
                   missing_items=len(missing), failures=bad,
                   worst_strong=max(r['strong_max_abs'] for r in rows),
                   worst_hokr=max((r['hokr_max_abs'] for r in rows if r['hokr_max_abs'] is not None), default=None),
                   worst_climate=max((r['climate_max_abs'] for r in rows if r['climate_max_abs'] is not None), default=None),
                   rows=rows)
    payload['pass_all'] = bool(starts_ok and not missing_cells and not missing and not bad)
    (HERE / 'ARRAY_ACCEPTANCE_V5.json').write_text(json.dumps(payload, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps({k: v for k, v in payload.items() if k != 'rows'}, indent=1))


if __name__ == '__main__':
    main()
