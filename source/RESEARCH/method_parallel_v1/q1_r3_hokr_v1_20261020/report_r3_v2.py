"""R3 aggregation v2: calendar-block bootstrap and one consistent statistic.

Fix vs v1 (archived as REPORT_R3_v1_ERRATUM.md):
  * blocks are drawn on the full calendar (366/365 days), not on the 505 case dates;
  * the point estimate and every bootstrap replicate use the SAME statistic:
    macro MAE over region x month cells -> gain per seed -> mean over seeds;
  * 7-day (primary) and 28-day (sensitivity) blocks are both reported;
  * absolute macro MAE for every arm under A and B is reported.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ('strong', 'HOKR', 'COKR', 'OSLR')
REGIONS = ('ncp', 'yrd', 'scb')
YEARS = {'2024': 366, '2025': 365}
REPS = 2000


def build(year, rows):
    dates = np.array([f'{year}-01-01'], dtype='datetime64[D]') + np.arange(YEARS[year])
    index = {str(d): i for i, d in enumerate(dates)}
    cells = [(r, m) for r in REGIONS for m in range(1, 13)]
    cell_index = {c: i for i, c in enumerate(cells)}
    shape = (2, 3, len(ARMS), len(cells))          # cond, seed, arm, cell
    S = np.zeros((np.prod(shape), len(dates)))      # sum of case MAE
    C = np.zeros((np.prod(shape), len(dates)))      # case count
    for r in rows:
        if r['year'] != year:
            continue
        ci = 0 if r['condition'] == 'A' else 1
        cell = cell_index[(r['region'], int(r['target'][5:7]))]
        di = index[r['target']]
        for ai, arm in enumerate(ARMS):
            k = np.ravel_multi_index((ci, r['seed'], ai, cell), shape)
            S[k, di] += float(r[arm])
            C[k, di] += 1.0
    return dates, S, C, shape


def statistic(S, C, counts, shape):
    num = S @ counts
    den = C @ counts
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(den > 0, num / den, np.nan)
    m = mean.reshape(shape)
    with np.errstate(invalid='ignore'):
        macro = np.nanmean(m, axis=(3))             # region x month equal weight
    strong = macro[:, :, 0]
    out = {}
    for ai, arm in enumerate(ARMS[1:], start=1):
        g = 100. * (strong - macro[:, :, ai]) / strong   # cond, seed
        out[arm] = np.nanmean(g, axis=1)                  # mean over seeds
    out['macro'] = macro
    return out


def blocks_counts(n_dates, block, rng, reps=REPS):
    n_blocks = int(np.ceil(n_dates / block))
    starts = rng.integers(n_dates, size=(reps, n_blocks))
    ids = (starts[:, :, None] + np.arange(block)[None, None, :]) % n_dates
    ids = ids.reshape(reps, -1)[:, :n_dates]
    counts = np.zeros((reps, n_dates))
    for rep in range(reps):
        counts[rep] = np.bincount(ids[rep], minlength=n_dates)
    return counts


def main():
    raw = json.loads((HERE / 'ROWS_R3.json').read_text())
    rows = []
    for r in raw:
        rows.append({**{k: r[k] for k in ('year', 'region', 'target', 'condition', 'seed')},
                     **{a: float(r[a]) for a in ARMS}})
    report = {}
    rng = np.random.default_rng(20261020)
    for year in ('2024', '2025'):
        dates, S, C, shape = build(year, rows)
        point = statistic(S, C, np.ones(len(dates)), shape)
        entry = {'absolute_macro_mae': {}, 'point': {}, 'bootstrap': {}}
        for ci, cond in enumerate(('A', 'B')):
            entry['absolute_macro_mae'][cond] = {
                arm: float(np.nanmean(point['macro'][ci, :, ai]))
                for ai, arm in enumerate(ARMS)}
        for ai, arm in enumerate(ARMS[1:], start=1):
            entry['point'][arm] = {
                'gA': float(point[arm][0]), 'gB': float(point[arm][1]),
                'delta': float(point[arm][1] - point[arm][0])}
        for block in (7, 28):
            counts = blocks_counts(len(dates), block, rng)
            vals = {arm: {'A': [], 'B': []} for arm in ARMS[1:]}
            for rep in range(counts.shape[0]):
                st = statistic(S, C, counts[rep], shape)
                for arm in ARMS[1:]:
                    vals[arm]['A'].append(st[arm][0])
                    vals[arm]['B'].append(st[arm][1])
            if block == 7:
                entry['bootstrap7'] = {}
            for arm in ARMS[1:]:
                a = np.asarray(vals[arm]['A'], float)
                b = np.asarray(vals[arm]['B'], float)
                d = b - a
                summary = {
                    'gA_ci': np.nanpercentile(a, [2.5, 97.5]).tolist(),
                    'gB_ci': np.nanpercentile(b, [2.5, 97.5]).tolist(),
                    'delta_ci': np.nanpercentile(d, [2.5, 97.5]).tolist(),
                    'delta_mean': float(np.nanmean(d)),
                    'delta_positive_fraction': float(np.nanmean(d > 0)),
                }
                entry['bootstrap7' if block == 7 else 'bootstrap28'] = \
                    entry.get('bootstrap7' if block == 7 else 'bootstrap28', {})
                entry['bootstrap7' if block == 7 else 'bootstrap28'][arm] = summary
        report[year] = entry
    (HERE / 'REPORT_R3_V2.json').write_text(json.dumps(report, indent=1))

    for year, e in report.items():
        m = e['absolute_macro_mae']
        print(f'\n== {year} ==  absolute macro MAE (A / B)')
        for arm in ARMS:
            print(f'  {arm:6s} {m["A"][arm]:.5f} / {m["B"][arm]:.5f}')
        print('  arm    gA     gB    Delta   [7d CI]            [28d CI]')
        for arm in ARMS[1:]:
            p = e['point'][arm]
            c7 = e['bootstrap7'][arm]['delta_ci']
            c28 = e['bootstrap28'][arm]['delta_ci']
            print(f'  {arm:6s} {p["gA"]:6.2f} {p["gB"]:6.2f} {p["delta"]:+6.2f}  '
                  f'[{c7[0]:+.2f}, {c7[1]:+.2f}]  [{c28[0]:+.2f}, {c28[1]:+.2f}]')


if __name__ == '__main__':
    main()
