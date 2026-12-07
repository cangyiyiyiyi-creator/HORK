"""Aggregate R3 scores: g_A, g_B, Delta per region, with date-block bootstrap."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ('strong', 'HOKR', 'COKR', 'OSLR')
REGIONS = ('ncp', 'yrd', 'scb')


def load(path):
    rows = json.loads(Path(path).read_text())
    cells = defaultdict(list)
    for r in rows:
        cells[(r['year'], r['condition'], r['seed'], r['arm'], r['region'],
               r['target'][5:7])].append(r['mae'])
        cells[(r['year'], r['condition'], r['seed'], r['arm'], r['region'],
               r['target'][5:7], r['target'])].append(r['mae'])
    return rows


def cell_table(rows, keys_dates):
    """Equal weight over region x month cells (mean of case means within cell)."""
    buckets = defaultdict(list)
    for r in rows:
        buckets[(r['year'], r['condition'], r['seed'], r['arm'], r['region'],
                 r['target'][5:7])].append(r['mae'])
    return {k: float(np.mean(v)) for k, v in buckets.items()}


def macro(cells, year, cond, seed, arm, region=None):
    vals = [v for k, v in cells.items()
            if k[0] == year and k[1] == cond and k[2] == seed and k[3] == arm
            and (region is None or k[4] == region)]
    return float(np.mean(vals)) if vals else float('nan')


def gains(cells, year, cond, region=None):
    out = {}
    for arm in ARMS[1:]:
        per_seed = []
        for s in (0, 1, 2):
            a = macro(cells, year, cond, s, arm, region)
            b = macro(cells, year, cond, s, 'strong', region)
            per_seed.append(100. * (b - a) / b)
        out[arm] = float(np.mean(per_seed))
    return out


def bootstrap(rows, year, region=None, reps=2000, block=7, seed=20261020):
    dates = sorted({r['target'] for r in rows if r['year'] == year})
    by_key = defaultdict(list)
    for r in rows:
        if r['year'] != year or (region and r['region'] != region):
            continue
        by_key[(r['condition'], r['seed'], r['arm'], r['region'],
                r['target'][5:7], r['target'])].append(r['mae'])
    cell_means = {k: float(np.mean(v)) for k, v in by_key.items()}
    rng = np.random.default_rng(seed)
    n = len(dates)
    starts = rng.integers(n, size=(reps, int(np.ceil(n / block))))
    ids = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    ids = ids.reshape(reps, -1)[:, :n]
    regions = (region,) if region else REGIONS
    out = {arm: {'A': [], 'B': [], 'delta': []} for arm in ARMS[1:]}
    for rep in range(reps):
        picked = [dates[i] for i in ids[rep]]
        for arm in ARMS[1:]:
            g = {}
            for cond in ('A', 'B'):
                per_seed = []
                for s in (0, 1, 2):
                    num, den = 0., 0.
                    for d in picked:
                        for reg in regions:
                            m = d[5:7]
                            key = (cond, s, arm, reg, m, d)
                            kb = (cond, s, 'strong', reg, m, d)
                            if key in cell_means and kb in cell_means:
                                num += cell_means[kb] - cell_means[key]
                                den += cell_means[kb]
                    per_seed.append(100. * num / den if den else np.nan)
                g[cond] = float(np.nanmean(per_seed))
            out[arm]['A'].append(g['A'])
            out[arm]['B'].append(g['B'])
            out[arm]['delta'].append(g['B'] - g['A'])
    summary = {}
    for arm in ARMS[1:]:
        summary[arm] = {}
        for key in ('A', 'B', 'delta'):
            v = np.asarray(out[arm][key], float)
            summary[arm][key] = {'mean': float(np.nanmean(v)),
                                 'ci': np.nanpercentile(v, [2.5, 97.5]).tolist()}
    return summary


def main():
    raw = json.loads((HERE / 'ROWS_R3.json').read_text())
    rows = []
    for r in raw:
        for arm in ARMS:
            rows.append({'year': r['year'], 'region': r['region'], 'target': r['target'],
                         'donor': r['donor'], 'condition': r['condition'],
                         'seed': r['seed'], 'arm': arm, 'mae': float(r[arm])})
    cells = cell_table(rows, None)
    report = {'rows': len(rows), 'years': {}}
    for year in sorted({r['year'] for r in rows}):
        entry = {'overall': {}, 'by_region': {}}
        for arm in ARMS[1:]:
            per_seed = []
            for s in (0, 1, 2):
                a = macro(cells, year, 'A', s, arm)
                b = macro(cells, year, 'A', s, 'strong')
                per_seed.append(100. * (b - a) / b)
            entry['overall'][f'{arm}_gA_by_seed'] = per_seed
        entry['by_region'] = {r: {'A': gains(cells, year, 'A', r),
                                  'B': gains(cells, year, 'B', r)} for r in REGIONS}
        entry['bootstrap'] = {'overall': bootstrap(rows, year)}
        for reg in REGIONS:
            entry['bootstrap'][reg] = bootstrap(rows, year, region=reg)
        report['years'][year] = entry
    (HERE / 'REPORT_R3.json').write_text(json.dumps(report, indent=1))

    for year, e in report['years'].items():
        print(f'\n=== {year} ===')
        print('region  arm   g_A      g_B      Delta(pp)   95% CI(Delta)')
        for region in REGIONS:
            for arm in ARMS[1:]:
                ga = e['by_region'][region]['A'][arm]
                gb = e['by_region'][region]['B'][arm]
                bs = e['bootstrap'][region][arm]
                print(f'{region:6s}  {arm:4s}  {ga:6.2f}  {gb:6.2f}  {gb - ga:+7.2f}   '
                      f'[{bs["delta"]["ci"][0]:+.2f}, {bs["delta"]["ci"][1]:+.2f}]')
        print('overall (equal weight over 3 regions):')
        for arm in ARMS[1:]:
            ga = np.mean([e['by_region'][r]['A'][arm] for r in REGIONS])
            gb = np.mean([e['by_region'][r]['B'][arm] for r in REGIONS])
            print(f'  {arm:4s} g_A={ga:6.2f} g_B={gb:6.2f} Delta={gb - ga:+.2f} pp')


if __name__ == '__main__':
    main()
