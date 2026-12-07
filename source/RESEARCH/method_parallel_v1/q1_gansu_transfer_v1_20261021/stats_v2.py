"""Corrected Gansu statistics (v2) -- see STATS_V2_SPEC.md, written first.

Changes vs `summarise.py` (v1, kept unchanged):
  * resampling unit is the year-long ordered case sequence (circular moving
    block), not a per-month position block that degenerates when a month has
    <= block-length cases;
  * p-values come from a null-centred bootstrap test with finite resolution
    1/(R+1), not from counting sign reversals of the raw bootstrap;
  * Holm is applied to those p-values and reported with the replicate count;
  * a month-cluster bootstrap is added as the conservative sensitivity.

No model is run and no score is recomputed: the per-case MAE files are reused.
"""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CASES = HERE / 'GANSU_CASES.json'
FREEZE = HERE / 'GANSU_FREEZE.json'
SPEC = HERE / 'STATS_V2_SPEC.md'
OUT = HERE / 'results'
REPS = 4000
SEED = 20261021
BLOCKS = (7, 28)
COMPARISONS = (('cams_hidden', 'unet_coords'), ('cams_hidden', 'climate_hidden'))
ARMS = ('cams_hidden', 'climate_hidden', 'unet_coords')
MAX_REDRAW = 200


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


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
    cells = [[r[arm] for r in rows if r['month'] == m] for m in months]
    cells = [c for c in cells if c]
    if not cells:
        return float('nan')
    return float(np.mean([np.mean(c) for c in cells]))


def relative(arm_value, control_value):
    return 100.0 * (control_value - arm_value) / control_value


def year_block_bootstrap(rows, months, arm_a, arm_b, block, rng, reps=REPS):
    """Circular moving-block bootstrap over the year-long ordered case list."""
    ordered = sorted(rows, key=lambda r: r['date'])
    n = len(ordered)
    length = min(block, n)
    needed = int(np.ceil(n / length))
    deltas = np.empty(reps)
    redraws = 0
    produced = 0
    while produced < reps:
        attempt = 0
        while True:
            index = []
            for _ in range(needed):
                start = int(rng.integers(0, n))
                index.extend((start + i) % n for i in range(length))
            sample = [ordered[i] for i in index[:n]]
            present = {r['month'] for r in sample}
            if len(present) == len(months):
                break
            attempt += 1
            redraws += 1
            if attempt > MAX_REDRAW:
                raise RuntimeError('too many redraws; month coverage unstable')
        ma = np.mean([np.mean([r[arm_a] for r in sample if r['month'] == m])
                      for m in months])
        mb = np.mean([np.mean([r[arm_b] for r in sample if r['month'] == m])
                      for m in months])
        deltas[produced] = ma - mb
        produced += 1
    return deltas, redraws


def month_cluster_bootstrap(rows, months, arm_a, arm_b, rng, reps=REPS):
    means = {}
    for month in months:
        cell = [r for r in rows if r['month'] == month]
        means[month] = (np.mean([r[arm_a] for r in cell]),
                        np.mean([r[arm_b] for r in cell]))
    stacked = np.array([means[m] for m in months])
    deltas = np.empty(reps)
    for i in range(reps):
        pick = rng.integers(0, len(months), len(months))
        deltas[i] = stacked[pick, 0].mean() - stacked[pick, 1].mean()
    return deltas


def summarise_draws(deltas, observed):
    low, high = np.percentile(deltas, [2.5, 97.5])
    centre = float(np.mean(deltas))
    exceed = int(np.sum(np.abs(deltas - centre) >= abs(observed)))
    p = (1.0 + exceed) / (len(deltas) + 1.0)
    return {'low': float(low), 'high': float(high),
            'p_two_sided': float(p),
            'p_value_floor': float(1.0 / (len(deltas) + 1.0)),
            'replicates': int(len(deltas)),
            'exceedances': exceed,
            'resampled_fraction_favouring_a': float(np.mean(deltas < 0))}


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
    freeze = json.loads(FREEZE.read_text())
    cases = json.loads(CASES.read_text())
    months = {int(y): freeze['included_months'][str(y)] for y in (2024, 2025)}
    rows = load_rows()

    report = {
        'spec_sha256': sha(SPEC),
        'erratum_sha256': sha(HERE / 'ERRATUM_METRIC_V1.md'),
        'metric': 'log10-MAE; relative improvement = (control - arm)/control',
        'case_index_sha256': freeze['case_index_sha256'],
        'replicates': REPS,
        'rng_seed': SEED,
        'primary_block_days': BLOCKS[0],
        'macro': {}, 'family': [],
        'v1_retained': 'RESULTS.json (not used for inference)',
    }

    for year in (2024, 2025):
        subset = [r for r in rows if r['year'] == year]
        if len(subset) != cases['counts_by_year'][str(year)]:
            raise RuntimeError(f'case count mismatch for {year}')
        arms = {arm: macro(subset, arm, months[year]) for arm in ARMS}
        counts = {m: len([r for r in subset if r['month'] == m]) for m in months[year]}
        report['macro'][str(year)] = {
            'cases': len(subset),
            'months_included': len(months[year]),
            'arms': arms,
            'improvement_percent': {
                'hokr_vs_unet': relative(arms['cams_hidden'], arms['unet_coords']),
                'cams_vs_climate': relative(arms['cams_hidden'], arms['climate_hidden']),
            },
            'cases_per_month': counts,
            'months_with_at_most_28_cases': sorted(m for m, n in counts.items() if n <= 28),
            'monthly': {arm: {m: float(np.mean([r[arm] for r in subset if r['month'] == m]))
                              for m in months[year]} for arm in ARMS},
        }

    for year in (2024, 2025):
        subset = [r for r in rows if r['year'] == year]
        for arm_a, arm_b in COMPARISONS:
            observed = (macro(subset, arm_a, months[year])
                        - macro(subset, arm_b, months[year]))
            entry = {'year': year, 'a': arm_a, 'b': arm_b, 'delta': observed,
                     'per_seed': {}, 'variants': {}}
            for index, seed in enumerate((0, 1, 2)):
                per_seed_rows = [{'month': r['month'], 'date': r['date'],
                                  arm_a: r[f'{arm_a}_seeds'][index],
                                  arm_b: r[f'{arm_b}_seeds'][index]} for r in subset]
                entry['per_seed'][str(seed)] = (
                    macro(per_seed_rows, arm_a, months[year])
                    - macro(per_seed_rows, arm_b, months[year]))
            for block in BLOCKS:
                rng = np.random.default_rng(SEED + year * 100 + block)
                deltas, redraws = year_block_bootstrap(subset, months[year], arm_a,
                                                       arm_b, block, rng)
                entry['variants'][f'year_block_{block}d'] = {
                    **summarise_draws(deltas, observed), 'redraws': redraws}
            rng = np.random.default_rng(SEED + year * 1000 + 13)
            deltas = month_cluster_bootstrap(subset, months[year], arm_a, arm_b, rng)
            entry['variants']['month_cluster'] = summarise_draws(deltas, observed)
            entry['cases_a_better'] = int(sum(1 for r in subset if r[arm_a] < r[arm_b]))
            entry['cases_b_better'] = int(sum(1 for r in subset if r[arm_b] < r[arm_a]))
            entry['median_paired_delta'] = float(np.median([r[arm_a] - r[arm_b]
                                                            for r in subset]))
            entry['improvement_percent'] = relative(
                macro(subset, arm_a, months[year]), macro(subset, arm_b, months[year]))
            report['family'].append(entry)

    primary = [e['variants']['year_block_7d']['p_two_sided'] for e in report['family']]
    adjusted = holm(primary)
    for entry, value in zip(report['family'], adjusted):
        entry['holm_p_7d'] = float(value)
        entry['significant_7d_holm'] = bool(value < 0.05)
        entry['label'] = f"{entry['a']} - {entry['b']} ({entry['year']})"

    (HERE / 'RESULTS_V2.json').write_text(
        json.dumps(report, indent=1, ensure_ascii=False) + '\n')

    lines = ['# 甘宁迁移结果 v2（统计修正版）', '',
             f"规格 `STATS_V2_SPEC.md` sha256 `{report['spec_sha256'][:16]}…`；"
             f"重抽 {REPS} 次；主口径 7 天年序列块。", '',
             '## 宏平均与相对改善', '',
             '| 年份 | HOKR | 强 U-Net | HOKR 改善 | 气候态 | CAMS 改善 | 案例数 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for year in ('2024', '2025'):
        m = report['macro'][year]
        lines.append(
            f"| {year} | {m['arms']['cams_hidden']:.6f} | {m['arms']['unet_coords']:.6f} | "
            f"{m['improvement_percent']['hokr_vs_unet']:.2f}% | "
            f"{m['arms']['climate_hidden']:.6f} | "
            f"{m['improvement_percent']['cams_vs_climate']:.2f}% | {m['cases']} |")
    lines += ['', '## 配对差与区间（Δ = arm − control，负值更优）', '',
              '| 对比 | 年份 | Δ | 7d 块 [95% CI] | 28d 块 [95% CI] | 月簇 [95% CI] | p(7d) | Holm |',
              '|---|---|---:|---|---|---|---:|---:|']
    for e in report['family']:
        v7 = e['variants']['year_block_7d']
        v28 = e['variants']['year_block_28d']
        vc = e['variants']['month_cluster']
        lines.append(
            f"| {e['a']} − {e['b']} | {e['year']} | {e['delta']:+.6f} | "
            f"[{v7['low']:+.6f}, {v7['high']:+.6f}] | "
            f"[{v28['low']:+.6f}, {v28['high']:+.6f}] | "
            f"[{vc['low']:+.6f}, {vc['high']:+.6f}] | "
            f"{v7['p_two_sided']:.6f} | {e['holm_p_7d']:.6f} |")
    (HERE / 'RESULTS_V2.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(json.dumps({'spec_sha256': report['spec_sha256'], 'done': True}))


if __name__ == '__main__':
    main()
