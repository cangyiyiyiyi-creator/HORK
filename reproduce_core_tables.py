"""Recompute existing HOKR point estimates using Python's standard library only.

This is an arithmetic reproduction from saved per-case errors, not inference.
No labels, checkpoints, GPU, fit, bootstrap or network access is needed.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def csvload(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def csvwrite(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(audit, out):
    inputs = audit / 'inputs'
    for name, expected in load(audit / 'INPUT_SHA256.json').items():
        actual = hashlib.sha256((inputs / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError('input SHA mismatch: ' + name)
    out.mkdir(parents=True, exist_ok=False)
    errors = []
    checks = []
    def check(name, actual, expected, tolerance=1e-12):
        delta = abs(actual - expected)
        checks.append(dict(check=name, actual=actual, expected=expected, absolute_difference=delta,
                           tolerance=tolerance, passed=delta <= tolerance))
        if delta > tolerance:
            errors.append(name)

    pairs = csvload(inputs / 'paired_case_scores.csv')
    assert len(pairs) == 5532
    cell = defaultdict(list)
    hidden = defaultdict(set)
    for r in pairs:
        cell[(int(r['year']), int(r['seed']), r['region'], int(r['date'][5:7]))].append(r)
        hidden[(r['year'], r['region'], r['date'], r['donor'])].add(int(r['n_hidden']))
    assert all(len(v) == 1 for v in hidden.values())
    expected_cells = {(int(r['year']), int(r['seed']), r['region'], int(r['month'])): r
                      for r in csvload(inputs / 'figure3_all_216_cells.csv')}
    assert set(cell) == set(expected_cells) and len(cell) == 216
    cells = []
    for k, rows in sorted(cell.items()):
        h = fmean(float(r['hokr_mae']) for r in rows)
        s = fmean(float(r['strong_mae']) for r in rows)
        gain = 100 * (s - h) / s
        e = expected_cells[k]
        for field, actual in (('hokr_mae', h), ('strong_mae', s), ('gain_percent', gain), ('cases', len(rows))):
            check('cell:' + str(k) + ':' + field, actual, float(e[field]))
        cells.append(dict(year=k[0], seed=k[1], region=k[2], month=k[3], cases=len(rows),
                          hokr_mae=h, strong_mae=s, gain_percent=gain))
    csvwrite(out / 'REBUILT_216_CELLS.csv', cells)
    macro = []
    expected_macro = {(int(r['year']), int(r['seed']), r['arm']): float(r['macro_mae'])
                      for r in csvload(inputs / 'all_formal_macro_scores.csv')}
    for year in (2024, 2025):
        for seed in (0, 1, 2):
            rr = [r for r in cells if r['year'] == year and r['seed'] == seed]
            assert len(rr) == 36
            h, s = fmean(r['hokr_mae'] for r in rr), fmean(r['strong_mae'] for r in rr)
            check(f'macro:{year}:s{seed}:HOKR', h, expected_macro[(year, seed, 'cams_hidden')])
            check(f'macro:{year}:s{seed}:strong', s, expected_macro[(year, seed, 'strong')])
            macro.append(dict(year=year, seed=seed, cases=sum(r['cases'] for r in rr), cells=36,
                              hokr_mae=h, strong_mae=s, gain_percent=100 * (s - h) / s))
    csvwrite(out / 'REBUILT_MAIN_RESULTS.csv', macro)
    positive_cells = sum(r['gain_percent'] > 0 for r in cells)
    positive_cases = sum(float(r['hokr_mae']) < float(r['strong_mae']) for r in pairs)
    check('positive_cells', positive_cells, 186, 0)
    check('positive_case_seed_pairs', positive_cases, 3998, 0)

    # Linear metrics already computed in the archived frozen-model replay.
    physical = load(inputs / 'physical_all_case_metrics.json')
    expected_physical = {(r['year'], r['arm'], str(r['seed'])): r
                         for r in load(inputs / 'expected_physical_summary.json')['summaries']
                         if r['group'] == 'all'}
    metrics = ('mae_log10', 'mae_linear', 'bias_linear', 'mse_linear')
    physical_summary = []
    for year in (2024, 2025):
        for arm in ('unet_coords', 'cams_hidden'):
            allrows = [r for r in physical if r['year'] == year and r['arm'] == arm]
            by_case = defaultdict(list)
            for r in allrows:
                by_case[(r['region'], r['date'], r['donor'])].append(r)
            means = []
            for k, rr in by_case.items():
                assert len(rr) == 3 and {r['seed'] for r in rr} == {0, 1, 2}
                assert len({r['n'] for r in rr}) == 1
                means.append(dict(region=k[0], date=k[1], donor=k[2], n=rr[0]['n'],
                                  **{m: fmean(r[m] for r in rr) for m in metrics}))
            for seed in ('0', '1', '2', 'mean_of_3'):
                rr = means if seed == 'mean_of_3' else [r for r in allrows if r['seed'] == int(seed)]
                percell = defaultdict(list)
                for r in rr:
                    percell[(r['region'], r['date'][5:7])].append(r)
                assert len(percell) == 36
                result = {m: fmean(fmean(r[m] for r in group) for group in percell.values()) for m in metrics}
                result['rmse_linear'] = math.sqrt(result['mse_linear'])
                expected = expected_physical[(year, arm, seed)]
                for m, value in result.items():
                    check(f'linear:{year}:{arm}:s{seed}:{m}', value, expected[m])
                physical_summary.append(dict(year=year, arm=arm, seed=seed, cases=len(rr),
                                             pixels=sum(r['n'] for r in rr), cells=36, **result))
    csvwrite(out / 'REBUILT_LINEAR_METRICS.csv', physical_summary)

    # 2026 has multiple donors per date; each row remains a separate case.
    rows26 = load(inputs / 'rows_2026.json')
    expected26 = load(inputs / 'expected_2026.json')['author']
    summary26 = []
    for seed in (0, 1, 2):
        rr = [r for r in rows26 if r['seed'] == seed]
        percell = defaultdict(list)
        for r in rr:
            percell[(r['region'], r['date'][5:7])].append(r)
        assert len(percell) == 18 and len(rr) == 1027
        h = fmean(fmean(r['hokr'] for r in group) for group in percell.values())
        s = fmean(fmean(r['strong'] for r in group) for group in percell.values())
        gain = 100 * (s - h) / s
        e = expected26['seed' + str(seed)]['macro']
        check(f'2026:s{seed}:hokr', h, e['hokr'])
        check(f'2026:s{seed}:strong', s, e['strong'])
        check(f'2026:s{seed}:rounded_gain', gain, e['gain_pct'], 0.00051)
        summary26.append(dict(seed=seed, cases=len(rr), dates=len({r['date'] for r in rr}),
                              cells=18, hokr_mae=h, strong_mae=s, gain_percent=gain,
                              high_cases=sum(r['n_high'] > 0 for r in rr)))
    csvwrite(out / 'REBUILT_2026_MAIN_RESULTS.csv', summary26)
    csvwrite(out / 'ARITHMETIC_CHECKS.csv', checks)
    result = dict(passed=not errors, checks=len(checks), failed_checks=errors,
                  max_difference_tolerance_1e12=max(r['absolute_difference'] for r in checks if r['tolerance'] == 1e-12),
                  positive_cells=positive_cells, total_cells=len(cells),
                  positive_case_seed_pairs=positive_cases, total_case_seed_pairs=len(pairs),
                  main_results=macro, author2026_results=summary26,
                  boundaries='saved-error arithmetic only; no confidence intervals, complete table/figure reproduction or inference')
    (out / 'CORE_REAGGREGATION.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--audit', type=Path, default=Path(__file__).resolve().parent / 'audit_v1')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    main(a.audit.resolve(), a.out.resolve())
