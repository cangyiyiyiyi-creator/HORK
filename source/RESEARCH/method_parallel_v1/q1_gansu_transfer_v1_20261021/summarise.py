"""Summarise the frozen Gansu runs: macro log10-MAE, paired gains, block CIs.

Everything here follows `PREREG.md`: month-balanced macro over the frozen
included months, paired seed-averaged case MAE, month-stratified moving-block
bootstrap (7 days primary, 28 days sensitivity, 4000 replicates), Holm over the
pre-declared family of four tests (two comparisons x two years).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CASES = HERE / 'GANSU_CASES.json'
OUT = HERE / 'results'
REPS = 4000
SEED = 20261021
BLOCKS = (7, 28)
COMPARISONS = (('cams_hidden', 'unet_coords'), ('cams_hidden', 'climate_hidden'))
ARMS = ('cams_hidden', 'climate_hidden', 'unet_coords')


def load_rows():
    per_case = defaultdict(dict)
    for seed in (0, 1, 2):
        payload = json.loads((OUT / f'results_seed{seed}.json').read_text())
        for row in payload['rows']:
            key = (row['year'], row['date'], row['donor'])
            per_case[key][seed] = {arm: row[f'mae_{arm}'] for arm in ARMS}
            per_case[key]['meta'] = {'n_miss': row['n_miss'], 'month': row['month']}
    rows = []
    for (year, date, donor), values in sorted(per_case.items()):
        if len([k for k in values if isinstance(k, int)]) != 3:
            raise RuntimeError(f'case {date} missing a seed')
        item = {'year': year, 'date': date, 'donor': donor,
                'month': values['meta']['month'], 'n_miss': values['meta']['n_miss']}
        for arm in ARMS:
            item[arm] = float(np.mean([values[s][arm] for s in (0, 1, 2)]))
            item[f'{arm}_seeds'] = [values[s][arm] for s in (0, 1, 2)]
        rows.append(item)
    return rows


def macro(rows, arm, months):
    values = []
    for month in months:
        cell = [r[arm] for r in rows if r['month'] == month]
        if cell:
            values.append(float(np.mean(cell)))
    if not values:
        return float('nan'), 0
    return float(np.mean(values)), len(values)


def month_series(rows, months, arm):
    return {m: [r for r in rows if r['month'] == m] for m in months}


def resample(series, block, rng):
    out = {}
    for month, items in series.items():
        items = sorted(items, key=lambda r: r['date'])
        n = len(items)
        if n == 0:
            continue
        length = min(block, n)
        blocks = int(np.ceil(n / length))
        drawn = []
        for _ in range(blocks):
            start = int(rng.integers(0, n))
            drawn.extend(items[(start + i) % n] for i in range(length))
        out[month] = drawn[:n]
    return out


def bootstrap(rows, months, arm_a, arm_b, block, rng):
    series = month_series(rows, months, arm_a)
    deltas = np.empty(REPS)
    for i in range(REPS):
        sample = resample(series, block, rng)
        ma, mb = [], []
        for month, items in sample.items():
            ma.append(np.mean([r[arm_a] for r in items]))
            mb.append(np.mean([r[arm_b] for r in items]))
        deltas[i] = np.mean(ma) - np.mean(mb)
    return deltas


def holm(pvalues):
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    running = 0.0
    for rank, index in enumerate(order):
        value = (len(pvalues) - rank) * pvalues[index]
        running = max(running, min(1.0, value))
        adjusted[index] = running
    return adjusted.tolist()


def main():
    freeze = json.loads((HERE / 'GANSU_FREEZE.json').read_text())
    cases = json.loads(CASES.read_text())
    rows = load_rows()
    months = {int(year): freeze['included_months'][str(year)] for year in (2024, 2025)}

    report = {'macro': {}, 'monte_carlo': {'reps': REPS, 'seed': SEED,
                                           'block_days': list(BLOCKS)},
              'family': [], 'disclosure': freeze['disclosure']}
    for year in (2024, 2025):
        subset = [r for r in rows if r['year'] == year]
        if len(subset) != cases['counts_by_year'][str(year)]:
            raise RuntimeError(f'case count mismatch for {year}')
        report['macro'][str(year)] = {
            'cases': len(subset),
            'months_included': len(months[year]),
            'n_hidden_cells_mean': float(np.mean([r['n_miss'] for r in subset])),
            'arms': {arm: macro(subset, arm, months[year])[0] for arm in ARMS},
            'monthly': {arm: {m: float(np.mean([r[arm] for r in subset if r['month'] == m]))
                              for m in months[year]} for arm in ARMS},
        }

    for year in (2024, 2025):
        subset = [r for r in rows if r['year'] == year]
        for arm_a, arm_b in COMPARISONS:
            point = macro(subset, arm_a, months[year])[0] - macro(subset, arm_b, months[year])[0]
            entry = {'year': year, 'a': arm_a, 'b': arm_b, 'delta': point,
                     'per_seed': {}, 'ci': {}}
            for index, seed in enumerate((0, 1, 2)):
                per_seed_rows = [{'month': r['month'], 'date': r['date'],
                                  arm_a: r[f'{arm_a}_seeds'][index],
                                  arm_b: r[f'{arm_b}_seeds'][index]} for r in subset]
                entry['per_seed'][str(seed)] = (
                    macro(per_seed_rows, arm_a, months[year])[0]
                    - macro(per_seed_rows, arm_b, months[year])[0])
            for block in BLOCKS:
                rng = np.random.default_rng(SEED + year * 100 + block)
                deltas = bootstrap(subset, months[year], arm_a, arm_b, block, rng)
                low, high = np.percentile(deltas, [2.5, 97.5])
                p_low = float(np.mean(deltas <= 0))
                p_high = float(np.mean(deltas >= 0))
                entry['ci'][f'{block}d'] = {
                    'low': float(low), 'high': float(high),
                    'p_two_sided': float(min(1.0, 2 * min(p_low, p_high))),
                    'fraction_a_better': float(np.mean(deltas < 0)),
                }
            entry['cases_a_better'] = int(sum(1 for r in subset if r[arm_a] < r[arm_b]))
            entry['cases_b_better'] = int(sum(1 for r in subset if r[arm_b] < r[arm_a]))
            entry['median_paired_delta'] = float(np.median([r[arm_a] - r[arm_b]
                                                            for r in subset]))
            report['family'].append(entry)

    primary = [e['ci']['7d']['p_two_sided'] for e in report['family']]
    adjusted = holm(primary)
    for entry, value in zip(report['family'], adjusted):
        entry['holm_p_7d'] = float(value)
        entry['significant_7d_holm'] = bool(value < 0.05)
        entry['label'] = (f"{entry['a']} - {entry['b']} ({entry['year']})")

    (HERE / 'RESULTS.json').write_text(
        json.dumps(report, indent=1, ensure_ascii=False) + '\n')

    lines = ['# 甘宁冻结迁移结果（2024 / 2025）', '',
             f"案例数：2024={report['macro']['2024']['cases']}，"
             f"2025={report['macro']['2025']['cases']}；"
             f"进入宏平均的月份：2024={report['macro']['2024']['months_included']}，"
             f"2025={report['macro']['2025']['months_included']}", '',
             '| 年份 | 臂 | 宏平均 log10-MAE |', '|---|---|---|']
    for year in ('2024', '2025'):
        for arm in ARMS:
            lines.append(f"| {year} | {arm} | {report['macro'][year]['arms'][arm]:.5f} |")
    lines += ['', '| 对比 | 年份 | Δ | 95% CI (7d) | 95% CI (28d) | Holm p | 显著 |',
              '|---|---|---|---|---|---|---|']
    for entry in report['family']:
        ci7, ci28 = entry['ci']['7d'], entry['ci']['28d']
        lines.append(
            f"| {entry['a']} − {entry['b']} | {entry['year']} | {entry['delta']:+.5f} | "
            f"[{ci7['low']:+.5f}, {ci7['high']:+.5f}] | "
            f"[{ci28['low']:+.5f}, {ci28['high']:+.5f}] | "
            f"{entry['holm_p_7d']:.4f} | {'是' if entry['significant_7d_holm'] else '否'} |")
    (HERE / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(json.dumps({'done': True}))


if __name__ == '__main__':
    main()
