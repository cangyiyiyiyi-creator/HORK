"""Paired fixed-weight calendar block analysis; seeds are not independent days."""
import argparse
from datetime import date
import numpy as np
from bridge import (HERE, FORMAL, ROOT, ARMS, DETERMINISTIC, VARNET_SEEDS, fc, load, macro,
                    run_dir, sha, verify, verify_selected, write)


def daily_contributions(rows, year):
    days = (date(year+1, 1, 1) - date(year, 1, 1)).days
    cells = {}
    for r in rows:
        key = (r['region'], r['date'][5:7]); cells[key] = cells.get(key, 0) + 1
    if len(cells) != 36:
        raise RuntimeError('Need all 36 region/month cells; do not silently drop missing cells')
    daily = np.zeros(days)
    for r in rows:
        d = (date.fromisoformat(r['date']) - date(year, 1, 1)).days
        if not 0 <= d < days:
            raise RuntimeError('Wrong year')
        daily[d] += r['mae'] / (36 * cells[r['region'], r['date'][5:7]])
    if not np.isclose(daily.sum(), macro(rows), atol=1e-12, rtol=0):
        raise RuntimeError('Calendar contribution identity')
    return daily


def paired(reference, baseline, year, length=7, reps=4000):
    key = lambda r: (r['region'], r['date'], r['donor'])
    if not reference or not baseline: raise RuntimeError('Empty arm')
    # Check EVERY run, including the last reference seed against a singleton OI.
    anchor = {key(r): r for r in reference[0]}
    for rows in reference + baseline:
        candidate = {key(r): r for r in rows}
        if len(candidate) != len(rows) or candidate.keys() != anchor.keys():
            raise RuntimeError('Duplicate/mismatched paired case identities')
        if any(anchor[k]['n_hidden'] != candidate[k]['n_hidden'] for k in anchor):
            raise RuntimeError('Paired scoring population differs')
    a = np.mean([daily_contributions(rows, year) for rows in reference], 0)
    b = np.mean([daily_contributions(rows, year) for rows in baseline], 0)
    # Singleton deterministic arms are shared references, not independent seeds.
    if len(reference) == len(baseline):
        pairs = zip(reference, baseline)
    elif len(baseline) == 1:
        pairs = ((r, baseline[0]) for r in reference)
    elif len(reference) == 1:
        pairs = ((reference[0], r) for r in baseline)
    else:
        pairs = ()
    gains = [100*(1-macro(r)/macro(b)) for r,b in pairs]
    n = len(a); rng = np.random.default_rng(20261020 + length)
    starts = rng.integers(n, size=(reps, int(np.ceil(n / length))))
    ids = ((starts[:, :, None] + np.arange(length)) % n).reshape(reps, -1)[:, :n]
    ra, rb = a[ids].sum(1), b[ids].sum(1)
    rel = 100 * (1 - ra / rb)
    delta = b - a
    null = (delta - delta.mean())[ids].sum(1)
    p = (1 + np.count_nonzero(np.abs(null) >= abs(delta.sum()))) / (reps+1)
    return dict(gain_percent=100*(1-a.sum()/b.sum()), seed_gains_percent=gains,
                ci95_percent=np.quantile(rel,[.025,.975]).tolist(), p_two_sided=float(p),
                block_days=length, reps=reps, reference_mae=float(a.sum()), baseline_mae=float(b.sum()),
                reference_seed_count=len(reference), baseline_seed_count=len(baseline))


def holm(pvalues):
    order = np.argsort(pvalues); adjusted = np.ones(len(order)); last = 0.
    for j, idx in enumerate(order):
        last = max(last, (len(order)-j)*pvalues[idx]); adjusted[idx] = min(1., last)
    return adjusted.tolist()


def main():
    p = argparse.ArgumentParser(); p.add_argument('--year', type=int, choices=(2024,2025), default=2024)
    year = p.parse_args().year
    verify_selected()
    result = {}
    cost = []
    input_hashes = {}
    old2025 = load(FORMAL / 'evaluation_2025/ROWS_2025.json') if year == 2025 else None
    hokr = [load(ROOT / f'RESEARCH/runs/q1_formal_cams_hidden_s{s}_v1/selected_dev.json')
            if year == 2024 else old2025[f'cams_hidden_s{s}'] for s in range(3)]
    strong = [load(ROOT / f'RESEARCH/runs/q1_formal_unet_coords_s{s}_v1/selected_dev.json')
              if year == 2024 else old2025[f'strong_s{s}'] for s in range(3)]
    for arm in ARMS:
        rows = []
        # v4 requires all three new VarNet runs before reports are unlocked.
        seeds = (0,) if arm in DETERMINISTIC else (VARNET_SEEDS if arm == 'varnet_bilin_no2' else (0, 1, 2))
        for s in seeds:
            out = run_dir(arm, 0 if arm == 'oi_cams' else s)
            path = out / ('selected_dev.json' if year == 2024 else 'evaluation_2025.json')
            obj = load(path)
            if year == 2025 and obj['selected_freeze_sha256'] != sha(HERE / 'SELECTED_FREEZE.json'):
                raise RuntimeError('2025 result belongs to a different selected freeze')
            rows.append(obj if year == 2024 else obj['rows'])
            input_hashes[str(path.relative_to(ROOT))] = sha(path)
            if arm != 'oi_cams' or s == 0:
                m = load(out / 'manifest.json')
                cost.append(dict(arm=arm, seed=s, parameters=m['parameters'],
                    background_parameters=m.get('background_parameters',0), selected_step=m.get('selected_step'),
                    actual_steps=m.get('actual_steps',0), validation_points=m.get('validation_points',0),
                    train_and_validation_seconds=m.get('seconds'), calibration_seconds=m.get('calibration_seconds'),
                    evaluation_seconds=m.get('evaluation_seconds'),
                    evaluation_2025_seconds=load(out/'evaluation_2025.json')['seconds'] if year==2025 else None))
        result[arm] = dict(hokr_vs_baseline=paired(hokr, rows, year),
                           sensitivity28=paired(hokr, rows, year, 28),
                           baseline_vs_strong=paired(rows, strong, year),
                           seed_mae=[macro(x) for x in rows])
    adjusted = holm([result[a]['hokr_vs_baseline']['p_two_sided'] for a in ARMS])
    for arm, pval in zip(ARMS, adjusted):
        result[arm]['dev_holm_p'] = pval if year == 2024 else None
    payload = dict(year=year, comparisons=result, cost=cost, input_hashes=input_hashes,
                   source_sha256=sha(HERE/'FREEZE.json'), selected_sha256=sha(HERE/'SELECTED_FREEZE.json'),
                   inference_scope='development comparisons' if year==2024 else 'posthoc descriptive only')
    write(HERE / f'REPORT_{year}.json', payload)
    lines = [f'# External baselines {year}', '', 'Positive gain means HOKR has lower MAE.', '',
             '| Baseline | Mean MAE | HOKR gain % | 7d CI % | 28d CI % |', '|---|---:|---:|---|---|']
    for arm in ARMS:
        r=result[arm]; c=r['hokr_vs_baseline']
        lines.append(f"| {arm} | {np.mean(r['seed_mae']):.6f} | {c['gain_percent']:+.3f} | {c['ci95_percent']} | {r['sensitivity28']['ci95_percent']} |")
    lines += ['', '4DVarNet is an explicitly adapted bilinear branch, not the 2025 VAE model.',
              'OI-CAMS is deterministic and reused for seed-paired comparisons; it is not three independent runs.',
              '2025 is supplementary, previously inspected data; no pristine confirmation claim.',
              'A negative or inconclusive result must be reported; no automatic HOKR/model changes.']
    lines += ['', '| Run | Trainable parameters | Background parameters | Selected step | Training+validation seconds | OI calibration/eval seconds |',
              '|---|---:|---:|---:|---:|---|']
    for r in cost:
        lines.append(f"| {r['arm']}_s{r['seed']} | {r['parameters']} | {r['background_parameters']} | {r['selected_step']} | {r['train_and_validation_seconds']} | {r['calibration_seconds']} / {r['evaluation_seconds']} |")
    (HERE / f'REPORT_{year}.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__': main()
