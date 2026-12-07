"""2025 array-level acceptance: frozen 2025 tensors vs the same `Region` rebuild.

Reference side
  * strong    : `common_2025.Strong2025Cases` -> frozen tiled inference
  * corrector : `common_2025.Seed2025Cases(seed, ..., with_kernel=True)` already
    carries all nine inputs (features, climate_pair, p0, keep, observed, latent,
    kernel_base, prior_cams, prior_climate), fed straight into the frozen model
    with no feature re-extraction.

Candidate side
  * every frozen 2025 case is rebuilt from the raw grid cache by the *same*
    `adapter_v5.Region` used for the 2024 acceptance; parameters (bridge betas)
    come from the frozen 2025 manifest, target dates and donors are taken
    verbatim from that manifest.

Order of proof
  1. field comparison of all frozen 2025 cases (xs, xt, xc, extra,
     extra_climate, y, miss) plus kernel inputs, CAMS hash and edge count;
  2. the same comparison for the three seed tensors (p0, latent, features,
     climate_pair) after re-extracting them with the frozen backbone;
  3. model arrays on two fixed cases per region x three seeds x three arms.
     A failure in step 1 or 2 would be located by field before any model runs.

Numeric modes are deliberately not unified:
  * cache generation / feature extraction : TF32 off (`prepare.build_seed`);
  * 2025 final inference                  : library defaults, i.e. cudnn TF32 on
    and matmul TF32 off -- `evaluation_2025/evaluate.py` never changes them.

Verdict rule: every predefined item must be present, finite and within TOL.
A missing item is a failure, never a pass.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adapter_v5 as A  # noqa: E402

EVAL = A.FORMAL / 'evaluation_2025'
if str(EVAL) not in sys.path:
    sys.path.insert(0, str(EVAL))
import common_2025 as E  # noqa: E402

TOL = 1e-6
CASE_FIELDS = ('xs', 'xt', 'xc', 'extra', 'extra_climate', 'y', 'miss')
KERNEL_FIELDS = ('kernel_base', 'prior_cams', 'prior_climate')
SEED_FIELDS = ('features', 'climate_pair', 'p0', 'latent')
CORRECTOR_INPUTS = ('features', 'climate_pair', 'p0', 'keep', 'observed',
                    'latent', 'kernel_base', 'prior_cams', 'prior_climate')
ARMS = (('cams_hidden', 'hokr'), ('climate_hidden', 'climate'))


def cache_mode():
    """Bit-reproduce the 2025 cache builder (`prepare.build_seed`)."""
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def inference_mode():
    """Bit-reproduce `evaluation_2025/evaluate.py`, which changes no flag."""
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False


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


def field_diff(ref, cand):
    ref = ref.detach().cpu().numpy() if isinstance(ref, torch.Tensor) else np.asarray(ref)
    cand = cand.detach().cpu().numpy() if isinstance(cand, torch.Tensor) else np.asarray(cand)
    note = None
    if ref.shape != cand.shape:
        # `prepare.build_seed` stores p0 with a leading batch axis; the adapter
        # keeps the unbatched array. Compare the values, not the storage layout.
        if ref.shape == (1,) + cand.shape:
            ref, note = ref[0], 'reference leading axis removed'
        elif cand.shape == (1,) + ref.shape:
            cand, note = cand[0], 'candidate leading axis removed'
        else:
            return None, f'shape {ref.shape} vs {cand.shape}', None
    if ref.dtype != cand.dtype:
        return None, f'dtype {ref.dtype} vs {cand.dtype}', note
    if not np.isfinite(cand).all():
        return None, 'candidate not finite', note
    values = np.abs(ref.astype(np.float64) - cand.astype(np.float64))
    return float(np.max(values)), None, note


def select_two_per_region(records):
    """Fixed rule: first and last frozen record of each region, manifest order."""
    picks = []
    for region in E.REGIONS:
        rows = [r for r in records if r['region'] == region]
        picks.extend((rows[0], rows[-1]))
    return picks


def load_kernel(record):
    q = E.KERNEL_2025 / record['file']
    frozen = json.loads(E.KERNEL_FREEZE_2025.read_text())['files']
    if E.sha(q) != frozen[record['file']]:
        raise RuntimeError('2025 kernel input hash mismatch')
    with np.load(q, allow_pickle=False) as z:
        return {k: torch.from_numpy(z[k].copy()) for k in KERNEL_FIELDS}


def compare_fields(record, built):
    """Field comparison against the frozen 2025 base and kernel caches."""
    ref = E.Base2025Cases([record])[0]
    report, failures = {}, []
    notes = {}
    for key in CASE_FIELDS:
        value, problem, note = field_diff(ref[key], built[key])
        report[key] = value
        if note:
            notes[key] = note
        if problem:
            failures.append({'file': record['file'], 'field': key, 'problem': problem})
    kernel = load_kernel(record)
    for key in KERNEL_FIELDS:
        value, problem, note = field_diff(kernel[key], built[key])
        report[key] = value
        if note:
            notes[key] = note
        if problem:
            failures.append({'file': record['file'], 'field': key, 'problem': problem})
    for key in ('cams_sha256', 'edge_pixels'):
        report[key] = float(ref[key] == built[key])
        if ref[key] != built[key]:
            failures.append({'file': record['file'], 'field': key,
                             'problem': f'{ref[key]} vs {built[key]}'})
    worst = max((v for k, v in report.items()
                 if k not in ('cams_sha256', 'edge_pixels')), default=0.0)
    return report, failures, worst


def main():
    E.verify_sources_2025()
    E.verify_selected()
    manifest = json.loads(E.BASE_CACHE_2025.read_text())
    records = manifest['records']
    picks = select_two_per_region(records)
    picked = {r['file'] for r in picks}
    print(json.dumps({'frozen_2025_cases': len(records),
                      'picked': [{'region': r['region'], 'date': r['date'],
                                  'donor': r['donor']} for r in picks]}), flush=True)

    cache_mode()
    field_rows, field_failures, built_cases = [], [], {}
    for region in E.REGIONS:
        rows = [r for r in records if r['region'] == region]
        model_region = A.Region(region,
                                beta=manifest['regions'][region]['bridge_beta'],
                                climate_beta=manifest['regions'][region]['climate_bridge_beta'])
        worst_local, n_local = 0.0, 0
        failures_before = len(field_failures)
        for record in rows:
            built = model_region.case(record['date'], record['donor'])
            if built is None:
                field_failures.append({'file': record['file'], 'field': 'case',
                                       'problem': 'rebuild returned None'})
                continue
            report, failures, worst = compare_fields(record, built)
            field_failures.extend(failures)
            field_rows.append({'file': record['file'], 'region': region,
                               'date': record['date'], 'donor': record['donor'],
                               'max_abs': worst})
            worst_local = max(worst_local, worst)
            n_local += 1
            if record['file'] in picked:
                built_cases[record['file']] = {k: (v.clone() if isinstance(v, torch.Tensor) else v)
                                               for k, v in built.items()}
        print(json.dumps({'field_region': region, 'cases': n_local,
                          'worst': worst_local,
                          'failures': len(field_failures) - failures_before}),
              flush=True)
        del model_region
        gc.collect()

    missing_cases = sorted(picked - set(built_cases))
    field_worst = max((r['max_abs'] for r in field_rows), default=None)
    print(json.dumps({'field_comparisons': len(field_rows),
                      'field_worst': field_worst,
                      'field_failures': len(field_failures),
                      'missing_picked': missing_cases}), flush=True)

    rows = []
    seed_field_rows = []
    if not field_failures and not missing_cases:
        cache_mode()
        for seed in (0, 1, 2):
            backbone = A.load_backbone(seed)
            seed_manifest = json.loads((E.SEED_2025[seed] / 'manifest.json').read_text())
            seed_index = {r['file']: r for r in seed_manifest['records']}
            for record in picks:
                built = built_cases[record['file']]
                cand_case = dict(built)
                cand_case['observed'] = built['xs'][0:1]
                q = A.seed_quantities(cand_case, backbone)
                ref_seed = E.Seed2025Cases(seed, [seed_index[record['file']]],
                                           with_kernel=True)[0]
                seed_report, seed_failures, seed_notes = {}, [], {}
                for key in SEED_FIELDS:
                    value, problem, note = field_diff(ref_seed[key], q[key])
                    seed_report[key] = value
                    if note:
                        seed_notes[key] = note
                    if problem:
                        seed_failures.append({'file': record['file'], 'seed': seed,
                                              'field': key, 'problem': problem})
                seed_field_rows.append({'file': record['file'], 'seed': seed,
                                        'region': record['region'],
                                        'fields': seed_report, 'notes': seed_notes,
                                        'max_abs': max((v for v in seed_report.values()
                                                        if v is not None), default=0.0)})
                for failure in seed_failures:
                    print(json.dumps({'seed_field_failure': failure}), flush=True)
            del backbone
            gc.collect()

        inference_mode()
        for seed in (0, 1, 2):
            strong = A.load_strong(seed)
            backbone = A.load_backbone(seed)
            stats, latent_stats = A.seed_stats(seed)
            correctors = {arm: A.load_corrector(seed, arm, stats, latent_stats)
                          for arm, _ in ARMS}
            seed_manifest = json.loads((E.SEED_2025[seed] / 'manifest.json').read_text())
            seed_index = {r['file']: r for r in seed_manifest['records']}
            for record in picks:
                built = built_cases[record['file']]
                cand_case = dict(built)
                cand_case['observed'] = built['xs'][0:1]
                cache_mode()
                q = A.seed_quantities(cand_case, backbone)
                inference_mode()
                item = {'region': record['region'], 'date': record['date'],
                        'donor': record['donor'], 'seed': seed}

                ref_strong = tiled_strong(strong, E.Strong2025Cases([record])[0])
                cand_strong = A.predict_strong(strong, built)
                item['strong_max_abs'] = float(np.max(np.abs(ref_strong - cand_strong)))
                item['strong_finite'] = bool(np.isfinite(cand_strong).all())

                ref_case = E.Seed2025Cases(seed, [seed_index[record['file']]],
                                           with_kernel=True)[0]
                missing_keys = [k for k in CORRECTOR_INPUTS if k not in ref_case]
                item['missing_reference_keys'] = missing_keys
                for arm, key in ARMS:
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
                print(f"s{seed} {record['region']:4s} {record['date']} "
                      f"strong={item['strong_max_abs']:.3e} "
                      f"hokr={fmt(item['hokr_max_abs'])} climate={fmt(item['climate_max_abs'])} "
                      f"ok={item['ok']}", flush=True)
            del strong, backbone, correctors
            gc.collect()

    expected = {(seed, r['region'], r['date'], r['donor'])
                for seed in (0, 1, 2) for r in picks}
    present = {(r['seed'], r['region'], r['date'], r['donor']) for r in rows}
    missing_cells = sorted(expected - present)
    arms_missing = [r for r in rows if any(r.get(f'{a}_max_abs') is None
                                           for a in ('strong', 'hokr', 'climate'))]
    incomplete = [r for r in rows if not r.get('complete')]
    bad = [r for r in rows if not r.get('ok')]
    seed_field_worst = max((r['max_abs'] for r in seed_field_rows), default=None)
    payload = dict(
        tolerance=TOL,
        numeric_modes={'cache_generation': 'cudnn TF32 off, matmul TF32 off',
                       'final_inference': 'cudnn TF32 on (library default), matmul TF32 off',
                       'source': 'evaluation_2025/prepare.build_seed vs evaluation_2025/evaluate.py'},
        frozen_cases=len(records),
        picked=[{'region': r['region'], 'date': r['date'], 'donor': r['donor']} for r in picks],
        selection_rule='first and last frozen record of each region, manifest order',
        field_comparisons=len(field_rows),
        field_worst=field_worst,
        field_failures=field_failures,
        seed_field_comparisons=len(seed_field_rows),
        seed_field_worst=seed_field_worst,
        comparisons=len(rows),
        model_comparisons=len(rows) * 3,
        expected_cells=len(expected),
        present_cells=len(present),
        missing_cells=missing_cells,
        missing_items=len(incomplete) + len(arms_missing),
        failures=bad,
        worst_strong=max((r['strong_max_abs'] for r in rows), default=None),
        worst_hokr=max((r['hokr_max_abs'] for r in rows if r['hokr_max_abs'] is not None),
                       default=None),
        worst_climate=max((r['climate_max_abs'] for r in rows
                           if r['climate_max_abs'] is not None), default=None),
        rows=rows)
    payload['pass_all'] = bool(not field_failures and not missing_cases
                               and not missing_cells and not incomplete
                               and not arms_missing and not bad
                               and len(rows) > 0)
    (HERE / 'ARRAY_ACCEPTANCE_2025.json').write_text(
        json.dumps(payload, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps({k: v for k, v in payload.items() if k != 'rows'}, indent=1))


if __name__ == '__main__':
    main()
