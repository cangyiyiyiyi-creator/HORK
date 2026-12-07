"""R3 aggregation v3: fixed region x month weights with date-contribution resampling.

Fixes vs v2:
  * every replicate keeps the SAME 36 cell weights (1/36); empty cells are never
    dropped or renormalised;
  * each date contributes m[d] = (1/36) * sum_cells( sum_{cases in cell on d} mae / n_cell ),
    so sum_d m[d] equals the macro MAE exactly;
  * assertions: all-ones date weights reproduce the point estimate; weights are fixed.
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
    n_dates, n_cells = len(dates), len(cells)
    # per (cond, seed, arm, cell, date): summed mae and count
    S = np.zeros((2, 3, len(ARMS), n_cells, n_dates))
    C = np.zeros((2, 3, len(ARMS), n_cells, n_dates))
    for r in rows:
        if r['year'] != year:
            continue
        ci = 0 if r['condition'] == 'A' else 1
        cell = cell_index[(r['region'], int(r['target'][5:7]))]
        di = index[r['target']]
        for ai, arm in enumerate(ARMS):
            S[ci, r['seed'], ai, cell, di] += float(r[arm])
            C[ci, r['seed'], ai, cell, di] += 1.0
    n_cell = C.sum(axis=-1)                      # (cond, seed, arm, cell)
    if not (n_cell > 0).all():
        raise RuntimeError('every cell must have at least one case')
    # date contributions with fixed 1/36 cell weights
    m = (S / n_cell[..., None]).sum(axis=3) / n_cells   # (cond, seed, arm, date)
    macro = m.sum(axis=-1)                              # (cond, seed, arm)
    return dates, m, macro


def gains_from(m, counts):
    """counts: (n_dates,) multiplicities.  Returns g per (cond, arm) averaged over seeds."""
    total = counts.sum()
    mae = (m * counts[None, None, None, :]).sum(-1) / total      # (cond, seed, arm)
    strong = mae[:, :, 0]
    out = {}
    for ai, arm in enumerate(ARMS[1:], start=1):
        g = 100. * (strong - mae[:, :, ai]) / strong               # (cond, seed)
        out[arm] = g.mean(axis=1)                                  # (cond,)
    return out, mae


def blocks(n_dates, block, rng, reps=REPS):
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
    rows = [{**{k: r[k] for k in ('year', 'region', 'target', 'condition', 'seed')},
             **{a: float(r[a]) for a in ARMS}} for r in raw]
    report = {}
    rng = np.random.default_rng(20261020)
    for year in ('2024', '2025'):
        dates, m, macro = build(year, rows)
        ones = np.ones(len(dates))
        check, mae_point = gains_from(m, ones)
        # assertion: all-ones weights reproduce the macro MAE exactly
        err = float(np.max(np.abs((m * ones).sum(-1) - macro)))
        if err > 1e-12:
            raise RuntimeError(f'point-estimate identity failed: {err}')
        entry = {'absolute_macro_mae': {}, 'point': {}, 'identity_max_abs_err': err}
        for ci, cond in enumerate(('A', 'B')):
            entry['absolute_macro_mae'][cond] = {
                arm: float(macro[ci, :, ai].mean()) for ai, arm in enumerate(ARMS)}
        for arm in ARMS[1:]:
            entry['point'][arm] = {'gA': float(check[arm][0]), 'gB': float(check[arm][1]),
                                   'delta': float(check[arm][1] - check[arm][0])}
        for block in (7, 28):
            counts = blocks(len(dates), block, rng)
            if not np.allclose(counts.sum(1), len(dates)):
                raise RuntimeError('block sampler changed total weight')
            vals = {arm: {'A': [], 'B': []} for arm in ARMS[1:]}
            for rep in range(counts.shape[0]):
                g, _ = gains_from(m, counts[rep])
                for arm in ARMS[1:]:
                    vals[arm]['A'].append(g[arm][0])
                    vals[arm]['B'].append(g[arm][1])
            key = 'bootstrap7' if block == 7 else 'bootstrap28'
            entry[key] = {}
            for arm in ARMS[1:]:
                a = np.asarray(vals[arm]['A'])
                b = np.asarray(vals[arm]['B'])
                d = b - a
                entry[key][arm] = {
                    'delta_mean': float(d.mean()),
                    'delta_ci': np.percentile(d, [2.5, 97.5]).tolist(),
                    'gA_ci': np.percentile(a, [2.5, 97.5]).tolist(),
                    'gB_ci': np.percentile(b, [2.5, 97.5]).tolist(),
                    'positive_fraction': float((d > 0).mean())}
        report[year] = entry
    (HERE / 'REPORT_R3_V3.json').write_text(json.dumps(report, indent=1))

    for year, e in report.items():
        mm = e['absolute_macro_mae']
        print(f'\n== {year} ==  (identity max err {e["identity_max_abs_err"]:.1e})')
        for arm in ARMS:
            print(f'  {arm:6s} MAE A/B = {mm["A"][arm]:.5f} / {mm["B"][arm]:.5f}')
        print('  arm    gA     gB    Delta   [7d CI]            [28d CI]')
        for arm in ARMS[1:]:
            p = e['point'][arm]
            c7, c28 = e['bootstrap7'][arm]['delta_ci'], e['bootstrap28'][arm]['delta_ci']
            print(f'  {arm:6s} {p["gA"]:6.2f} {p["gB"]:6.2f} {p["delta"]:+6.2f}  '
                  f'[{c7[0]:+.2f}, {c7[1]:+.2f}]  [{c28[0]:+.2f}, {c28[1]:+.2f}]')


if __name__ == '__main__':
    main()
