"""Descriptive, calendar-paired aggregation for the frozen supplement."""
import argparse
import calendar
import csv
import json
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METRICS = ('mae_log10', 'mae_linear', 'bias_linear', 'mse_linear')
ARMS = ('unet_coords', 'cams_hidden', 'climate_hidden')
SEASON = {12: 'DJF', 1: 'DJF', 2: 'DJF', 3: 'MAM', 4: 'MAM', 5: 'MAM',
          6: 'JJA', 7: 'JJA', 8: 'JJA', 9: 'SON', 10: 'SON', 11: 'SON'}


def dump_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def macro(rows, metric):
    cells = {}
    for r in rows:
        cells.setdefault((r['region'], r['date'][5:7]), []).append(r[metric])
    if not cells:
        raise ValueError('empty macro')
    return float(np.mean([np.mean(v) for v in cells.values()])), len(cells)


def key(r):
    return r['region'], r['date'], r['donor']


def seed_mean(rows):
    by = {}
    for r in rows:
        by.setdefault(key(r), []).append(r)
    result = []
    for _, vals in by.items():
        if len(vals) != 3 or {v['seed'] for v in vals} != {0, 1, 2}:
            raise ValueError('exactly three distinct seeds required')
        if len({v['n'] for v in vals}) != 1:
            raise ValueError('different mask counts across seeds')
        out = {k: vals[0][k] for k in ('region', 'date', 'donor', 'n')}
        out.update({m: float(np.mean([v[m] for v in vals])) for m in METRICS})
        result.append(out)
    return result


def contributions(rows, metric, year):
    days = 366 if calendar.isleap(year) else 365
    counts = {}
    for r in rows:
        c = (r['region'], r['date'][5:7])
        counts[c] = counts.get(c, 0) + 1
    if not counts:
        raise ValueError('no cells')
    daily = np.zeros(days)
    for r in rows:
        idx = (date.fromisoformat(r['date']) - date(year, 1, 1)).days
        if not 0 <= idx < days:
            raise ValueError('date outside calendar year')
        daily[idx] += days * r[metric] / (len(counts) * counts[(r['region'], r['date'][5:7])])
    if abs(daily.mean() - macro(rows, metric)[0]) > 1e-10:
        raise ValueError('macro contribution identity failed')
    return daily


def paired(treatment, control, metric, year, length, reps=2000):
    t, c = {key(r): r for r in treatment}, {key(r): r for r in control}
    if set(t) != set(c):
        raise ValueError('paired cases differ')
    if any(t[k]['n'] != c[k]['n'] for k in t):
        raise ValueError('paired pixel counts differ')
    dt, dc = contributions(treatment, metric, year), contributions(control, metric, year)
    ndays = len(dt)
    rng = np.random.default_rng(20261022)
    starts = rng.integers(ndays, size=(reps, int(np.ceil(ndays / length))))
    ids = (starts[:, :, None] + np.arange(length)[None, None, :]) % ndays
    ids = ids.reshape(reps, -1)[:, :ndays]
    bt, bc = dt[ids].mean(1), dc[ids].mean(1)
    valid = bc > 0
    if valid.sum() < .99 * reps:
        raise ValueError('too many undefined bootstrap ratios')
    gain = 100 * (1 - bt[valid] / bc[valid])
    point_t, cells = macro(treatment, metric)
    point_c, _ = macro(control, metric)
    lo, hi = np.quantile(gain, [.025, .975])
    dlo, dhi = np.quantile(bc - bt, [.025, .975])
    return {'treatment': point_t, 'control': point_c, 'gain_percent': 100 * (1-point_t/point_c),
            'gain_ci_low': float(lo), 'gain_ci_high': float(hi),
            'absolute_improvement': point_c-point_t,
            'absolute_ci_low': float(dlo), 'absolute_ci_high': float(dhi),
            'cells': cells, 'cases': len(t), 'pixels': sum(r['n'] for r in treatment),
            'valid_bootstrap_draws': int(valid.sum()), 'block_days': length}


def groups(rows):
    all_groups = {}
    for r in rows:
        all_groups.setdefault(r['group'], []).append(r)
        if r['group'] == 'all':
            all_groups.setdefault('region_' + r['region'], []).append(r)
            s = SEASON[int(r['date'][5:7])]
            all_groups.setdefault('season_' + s, []).append(r)
    return all_groups


def selftest():
    rows = [{'region': 'ncp', 'date': '2024-01-01', 'donor': '2024-01-02',
             'n': 2, 'mae_linear': 2., 'mae_log10': .2, 'bias_linear': -1., 'mse_linear': 4.},
            {'region': 'yrd', 'date': '2024-02-01', 'donor': '2024-02-02',
             'n': 1, 'mae_linear': 4., 'mae_log10': .4, 'bias_linear': 1., 'mse_linear': 16.}]
    assert macro(rows, 'mae_linear') == (3., 2)
    assert abs(contributions(rows, 'mae_linear', 2024).mean()-3.) < 1e-12
    replicas = [{**r, 'seed': s} for s in range(3) for r in rows]
    assert len(seed_mean(replicas)) == 2
    # Spread synthetic support over the calendar; two isolated dates genuinely
    # leave many resamples undefined and should fail the coverage guard.
    covered = [{**rows[m % 2], 'date': f'2024-{m:02d}-01',
                'donor': f'2024-{m:02d}-02'} for m in range(1, 13)]
    c = [{**r, 'mae_linear': r['mae_linear'] * 2} for r in covered]
    b = paired(covered, c, 'mae_linear', 2024, 7, 2000)
    assert b['gain_percent'] == 50. and abs(b['gain_ci_low'] - 50) < 1e-10
    print(json.dumps({'selftest_macro_missing_cells_leap_calendar_seed_counts_paired_ratio': True}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('selftest', 'run'))
    args = p.parse_args()
    if args.action == 'selftest':
        selftest()
        return
    import replay
    replay.verify()
    if (HERE / 'SUMMARY.json').exists():
        raise RuntimeError('completed analysis already exists; preserve it')
    summaries, comparisons, verification = [], [], []
    for year in (2024, 2025):
        by_arm = {}
        for arm in ARMS:
            rows = []
            for seed in range(3):
                out = HERE / 'replay' / str(year) / f'{arm}_s{seed}'
                m = json.loads((out / 'manifest.json').read_text())
                if m['freeze_sha256'] != replay.sha(HERE / 'FREEZE.json'):
                    raise RuntimeError('run freeze differs')
                for f, h in m['files'].items():
                    if replay.sha(out / f) != h:
                        raise RuntimeError('run artifact changed')
                verification.append({k: m[k] for k in ('year', 'arm', 'seed', 'cases', 'max_log_replay_difference')})
                these = json.loads((out / 'case_metrics.json').read_text())
                rows += these
                for group, subset in groups(these).items():
                    entry = {'year': year, 'arm': arm, 'seed': str(seed), 'group': group,
                             'cases': len(subset), 'pixels': sum(r['n'] for r in subset)}
                    for metric in METRICS:
                        entry[metric], entry['cells'] = macro(subset, metric)
                    entry['rmse_linear'] = float(np.sqrt(entry['mse_linear']))
                    summaries.append(entry)
            by_arm[arm] = {g: seed_mean(s) for g, s in groups(rows).items()}
            for group, subset in by_arm[arm].items():
                entry = {'year': year, 'arm': arm, 'seed': 'mean_of_3', 'group': group,
                         'cases': len(subset), 'pixels': sum(r['n'] for r in subset)}
                for metric in METRICS:
                    entry[metric], entry['cells'] = macro(subset, metric)
                entry['rmse_linear'] = float(np.sqrt(entry['mse_linear']))
                summaries.append(entry)
        for control in ('unet_coords', 'climate_hidden'):
            for group, t in by_arm['cams_hidden'].items():
                if group not in by_arm[control]:
                    raise RuntimeError('missing control group')
                for metric in ('mae_log10', 'mae_linear'):
                    for length in (7, 28):
                        result = paired(t, by_arm[control][group], metric, year, length)
                        comparisons.append({'year': year, 'control_arm': control, 'group': group,
                                            'metric': metric, **result})
    dump_csv(HERE / 'SUMMARY.csv', summaries)
    dump_csv(HERE / 'COMPARISONS.csv', comparisons)
    result = {'scope': 'post-hoc descriptive frozen replay; not new confirmation',
              'freeze_sha256': replay.sha(HERE / 'FREEZE.json'),
              'replay_verification': verification, 'summaries': summaries, 'comparisons': comparisons,
              'units': 'linear: 1e15 molecules cm^-2; log10 dimensionless',
              'seeds': 'all three, averaged per case before paired calendar bootstrap',
              'bootstrap': '2000 synchronized 7/28-day circular blocks; original cell denominators fixed'}
    replay.write(HERE / 'SUMMARY.json', result)
    lines = ['# 冻结模型物理尺度补充诊断', '',
             '性质：事后、描述性；不训练、不重新选模、不改变主指标。线性单位为10^15 molecules cm^-2。', '',
             '| 年份 | 分层 | 强U-Net线性MAE | HOKR线性MAE | HOKR增益% | 7天描述性95%区间% | 案例/单元 |',
             '|---|---|---:|---:|---:|---|---|']
    for r in comparisons:
        if r['control_arm'] == 'unet_coords' and r['metric'] == 'mae_linear' and r['block_days'] == 7:
            lines.append(f"| {r['year']} | {r['group']} | {r['control']:.6f} | {r['treatment']:.6f} | "
                         f"{r['gain_percent']:+.3f} | [{r['gain_ci_low']:.3f}, {r['gain_ci_high']:.3f}] | {r['cases']}/{r['cells']} |")
    lines += ['', '全部种子、bias、RMSE、气候对照与28天敏感性见SUMMARY.csv/COMPARISONS.csv。',
              '正增益表示HOKR误差降低；负值、跨零区间及偏差向不利方向变化均保留。',
              '高值阈值来自过滤后的训练期有效像元，不代表未过滤极端或自然缺口精度。']
    (HERE / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    replay.write(HERE / 'status.json', {'updated_utc': replay.utc(), 'state': 'analysis_complete',
                                     'runs': len(verification), 'summary_rows': len(summaries),
                                     'comparison_rows': len(comparisons)})
    print(json.dumps({'complete': True, 'runs': len(verification), 'comparisons': len(comparisons)}))


if __name__ == '__main__':
    main()
