import argparse
import csv
import json
from datetime import date
import time

import numpy as np

from common import (
    BACKBONE_STEPS, BASE_CACHE, CONTINUE_STEPS, CORRECTOR_ARMS, CORRECTOR_STEPS,
    HERE, PRIMARY_COMPARISONS, REGIONS, ROOT, SEEDS, STRONG_STEPS,
    run_dir, seed_cache, sha, verify_freeze, write,
)
from data import macro


def load_run(kind, seed, arm=None):
    path = run_dir(kind, seed, arm)
    manifest_path = path / 'manifest.json'
    rows_path = path / 'selected_dev.json'
    if not manifest_path.exists() or not rows_path.exists():
        raise RuntimeError('missing completed run: ' + str(path))
    return json.loads(manifest_path.read_text()), json.loads(rows_path.read_text()), path


def resolve(ref, seed):
    if ref == '__strong__':
        return run_dir('strong', seed)
    if ref == '__unet__':
        return run_dir('backbone', seed)
    if ref == '__continue__':
        return run_dir('continue', seed)
    return run_dir('corrector', seed, ref)


def paired_rows(treatment, control):
    key = lambda r: (r['region'], r['date'], r['donor'])
    t = {key(r): r for r in treatment}
    c = {key(r): r for r in control}
    if set(t) != set(c):
        raise RuntimeError('paired case sets differ')
    return t, c


def daily_contributions(treatment, control):
    key = lambda r: (r['region'], r['date'], r['donor'])
    t = {key(r): r for r in treatment}
    c = {key(r): r for r in control}
    if set(t) != set(c):
        raise RuntimeError('paired case sets differ')
    counts = {}
    for row in treatment:
        group = (row['region'], row['date'][5:7])
        counts[group] = counts.get(group, 0) + 1
    if len(counts) != 36:
        raise RuntimeError('expected 36 region-month groups')
    daily = np.zeros(366)
    for row in treatment:
        k = key(row)
        day = (date.fromisoformat(row['date']) - date(2024, 1, 1)).days
        if not 0 <= day < 366:
            raise RuntimeError('development date outside 2024')
        group = (row['region'], row['date'][5:7])
        daily[day] += 366 * (c[k]['mae'] - row['mae']) / (36 * counts[group])
    expected = macro(control) - macro(treatment)
    if abs(daily.mean() - expected) > 1e-12:
        raise RuntimeError('daily contribution identity failed')
    return daily, expected


def block_bootstrap(daily, expected, length, reps=4000):
    rng = np.random.default_rng(20261019)
    # The first draw is kept only so the RNG stream consumed below is unchanged;
    # the interval and the null distribution then share one block resample matrix.
    rng.integers(366, size=int(np.ceil(366 / length)))
    starts = rng.integers(366, size=(reps, int(np.ceil(366 / length))))
    ids = (starts[:, :, None] + np.arange(length)[None, None, :]) % 366
    ids = ids.reshape(reps, -1)[:, :366]
    draws = daily[ids].mean(axis=1)
    lo, hi = np.quantile(draws, [.025, .975]).tolist()
    if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
        raise RuntimeError('degenerate bootstrap interval')
    centred = daily - daily.mean()
    null = centred[ids].mean(axis=1)
    p = (1 + int(np.sum(np.abs(null) >= abs(expected)))) / (reps + 1)
    return {
        'point_absolute_improvement': float(expected),
        'block_days': int(length),
        'ci95': [float(lo), float(hi)],
        'p_two_sided': float(p),
        'reps': int(reps),
        'scope': 'fixed region/month weights, circular daily-contribution block bootstrap; '
                 'development conditional on selected checkpoints',
    }


def holm(entries, alpha=0.05):
    m = len(entries)
    order = sorted(range(m), key=lambda i: entries[i]['p_two_sided'])
    previous = 0.
    for rank, index in enumerate(order):
        adjusted = min(1.0, entries[index]['p_two_sided'] * (m - rank))
        adjusted = max(previous, adjusted)
        previous = adjusted
        entries[index]['holm_rank'] = rank + 1
        entries[index]['holm_adjusted_p'] = float(adjusted)
        entries[index]['holm_reject_0_05'] = bool(adjusted <= alpha)
    return entries


def gain(treatment, control):
    return 1. - macro(treatment) / macro(control)


def build():
    verify_freeze()
    runs = {}
    for seed in SEEDS:
        runs[seed] = {}
        for kind in ('backbone', 'strong', 'continue'):
            manifest, rows, path = load_run(kind, seed)
            runs[seed][kind] = {'manifest': manifest, 'rows': rows, 'path': str(path)}
        for arm in CORRECTOR_ARMS:
            manifest, rows, path = load_run('corrector', seed, arm)
            runs[seed][arm] = {'manifest': manifest, 'rows': rows, 'path': str(path)}

    primary = []
    secondary = []
    for seed in SEEDS:
        for name, treatment_ref, control_ref in PRIMARY_COMPARISONS:
            treatment = runs[seed][treatment_ref]['rows'] if treatment_ref in runs[seed] else \
                json.loads((resolve(treatment_ref, seed) / 'selected_dev.json').read_text())
            control = runs[seed][control_ref]['rows'] if control_ref in runs[seed] else \
                json.loads((resolve(control_ref, seed) / 'selected_dev.json').read_text())
            daily, expected = daily_contributions(treatment, control)
            entry = {
                'seed': seed, 'comparison': name,
                'treatment': treatment_ref, 'control': control_ref,
                'treatment_macro_mae': macro(treatment), 'control_macro_mae': macro(control),
                'relative_gain': gain(treatment, control),
            }
            entry.update(block_bootstrap(daily, expected, 7, 4000))
            entry['interval_28d'] = block_bootstrap(daily, expected, 28, 2000)
            primary.append(entry)
        for name, treatment_ref, control_ref in (
                ('cokr_without_kernel_vs_cokr', 'cams_unconditioned', 'cams_fit'),
                ('cokr_without_aux_vs_cokr', 'cams_no_aux', 'cams_fit'),
                ('hokr_global_cams_vs_climate', 'cams_hidden_global', 'climate_hidden_global'),
                ('cokr_cams_vs_oslr', 'cams_fit', 'satellite_coarse'),
                ('hokr_cams_vs_oslr', 'cams_hidden', 'satellite_coarse')):
            treatment = runs[seed][treatment_ref]['rows']
            control = runs[seed][control_ref]['rows']
            daily, expected = daily_contributions(treatment, control)
            entry = {
                'seed': seed, 'comparison': name,
                'treatment': treatment_ref, 'control': control_ref,
                'treatment_macro_mae': macro(treatment), 'control_macro_mae': macro(control),
                'relative_gain': gain(treatment, control),
            }
            entry.update(block_bootstrap(daily, expected, 7, 2000))
            secondary.append(entry)

    primary = holm(primary)
    for entry in secondary:
        entry['holm_adjusted_p'] = None
        entry['holm_reject_0_05'] = None

    macro_table = {}
    for seed in SEEDS:
        macro_table[str(seed)] = {}
        for key in ('backbone', 'strong', 'continue') + CORRECTOR_ARMS:
            macro_table[str(seed)][key] = {
                'macro_mae': runs[seed][key]['manifest']['macro_mae'],
                'selected_step': runs[seed][key]['manifest']['selected_step'],
                'regions': runs[seed][key]['manifest']['regions'],
                'parameters': runs[seed][key]['manifest'].get(
                    'parameters', runs[seed][key]['manifest'].get('parameters_trainable')),
                'seconds': runs[seed][key]['manifest']['seconds'],
            }

    result = {
        'scope': '2024 development only; no 2025 scoring',
        'seeds': list(SEEDS),
        'primary_family_size': len(primary),
        'holm_family_alpha': .05,
        'primary': primary,
        'secondary_exploratory': secondary,
        'macro_table': macro_table,
        'note': 'Seed is a training replicate, not an independent date sample. '
                'Intervals are conditional on selected checkpoints and the common teacher/caches.',
    }
    write(HERE / 'DEV_RESULTS.json', result)
    write_report(result)
    return result


def fmt(x, digits=6):
    return f'{x:.{digits}f}'


def relative_ci(entry):
    scale = entry['control_macro_mae']
    lo, hi = entry['ci95']
    return lo / scale, hi / scale


def write_report(result):
    lines = [
        '# OSLR / COKR / HOKR 正式验证：2024 开发集结果',
        '',
        '状态：仅 2024 开发；未读取/未评分 2025。所有臂、所有种子均报告；负结果保留。',
        '主指标为区域×月份等权 log10-MAE；种子是训练复现，不是独立日期样本。',
        '',
        '## 全部臂',
        '',
        '| 臂 | s0 | s1 | s2 |',
        '|---|---:|---:|---:|',
    ]
    order = ('backbone', 'strong', 'continue') + CORRECTOR_ARMS
    for key in order:
        vals = []
        for seed in SEEDS:
            vals.append(fmt(result['macro_table'][str(seed)][key]['macro_mae'], 9))
        lines.append(f"| `{key}` | " + ' | '.join(vals) + ' |')
    lines += [
        '',
        '`backbone`=`unet` 4800；`strong`=`unet_coords` 7200；`continue`=`unet` 4800+2400。',
        '',
        '## 主要比较（7 天块 bootstrap；Holm 家族 α=0.05）',
        '',
        '| 种子 | 比较 | 处理 | 对照 | 相对增益 | 7d 95% CI | p | Holm adj | 拒绝 |',
        '|---:|---|---|---|---:|---|---:|---:|---|',
    ]
    for e in sorted(result['primary'], key=lambda x: (x['seed'], x['comparison'])):
        lo, hi = relative_ci(e)
        lines.append(
            f"| {e['seed']} | `{e['comparison']}` | `{e['treatment']}` | `{e['control']}` | "
            f"{e['relative_gain']:.3%} | [{lo:.3%}, {hi:.3%}] | "
            f"{e['p_two_sided']:.4f} | {e['holm_adjusted_p']:.4f} | "
            f"{'yes' if e['holm_reject_0_05'] else 'no'} |")
    lines += [
        '',
        '28 天块区间见 `DEV_RESULTS.json`；它不是挑选显著性的备选分析。',
        '区间与增益同尺度（相对），由 `ci95`（绝对改进）除以对照宏平均 MAE 得到；'
        'bootstrap 对 366 个日贡献重抽块，块长 7 天、4000 次。',
        '',
        '## CAMS 独立贡献',
        '',
        '| 种子 | COKR CAMS | COKR 气候 | 增益 | HOKR CAMS | HOKR 气候 | 增益 |',
        '|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for seed in SEEDS:
        a = result['macro_table'][str(seed)]
        cg = 1 - a['cams_fit']['macro_mae'] / a['climate_fit']['macro_mae']
        hg = 1 - a['cams_hidden']['macro_mae'] / a['climate_hidden']['macro_mae']
        lines.append(
            f"| {seed} | {a['cams_fit']['macro_mae']:.9f} | {a['climate_fit']['macro_mae']:.9f} | "
            f"{cg:.3%} | {a['cams_hidden']['macro_mae']:.9f} | "
            f"{a['climate_hidden']['macro_mae']:.9f} | {hg:.3%} |")
    lines += [
        '',
        '## 结构/预算对照',
        '',
        '| 种子 | OSLR 低频 | OSLR 全分辨率 | 低频增益 | HOKR 分层 | HOKR 全局 | 局部增益 | U-Net 4800 | U-Net +2400 | 继续训练增益 |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for seed in SEEDS:
        a = result['macro_table'][str(seed)]
        lg = 1 - a['satellite_coarse']['macro_mae'] / a['satellite_fine']['macro_mae']
        hg = 1 - a['cams_hidden']['macro_mae'] / a['cams_hidden_global']['macro_mae']
        cg = 1 - a['continue']['macro_mae'] / a['backbone']['macro_mae']
        lines.append(
            f"| {seed} | {a['satellite_coarse']['macro_mae']:.9f} | "
            f"{a['satellite_fine']['macro_mae']:.9f} | {lg:.3%} | "
            f"{a['cams_hidden']['macro_mae']:.9f} | {a['cams_hidden_global']['macro_mae']:.9f} | "
            f"{hg:.3%} | {a['backbone']['macro_mae']:.9f} | "
            f"{a['continue']['macro_mae']:.9f} | {cg:.3%} |")
    lines += [
        '',
        '## 探索性机制比较（未纳入 Holm）',
        '',
        '| 种子 | 比较 | 处理 | 对照 | 相对增益 | 7d 95% CI | p |',
        '|---:|---|---|---|---:|---|---:|',
    ]
    for e in sorted(result['secondary_exploratory'], key=lambda x: (x['seed'], x['comparison'])):
        lo, hi = relative_ci(e)
        lines.append(
            f"| {e['seed']} | `{e['comparison']}` | `{e['treatment']}` | `{e['control']}` | "
            f"{e['relative_gain']:.3%} | [{lo:.3%}, {hi:.3%}] | "
            f"{e['p_two_sided']:.4f} |")
    lines += [
        '',
        '## 判读限制',
        '',
        '- 2024 开发区间是条件区间，已用于选 checkpoint；不能当作独立确认。',
        '- 三种子不是三个独立日期样本；不把种子合并扩大样本量。',
        '- 相同更新次数不等于相同计算量；参数量/时间见 manifest。',
        '- 2025 尚未评分；必须在 `FREEZE_SELECTED.json` 后一次性执行。',
    ]
    (HERE / 'REPORT_DEV.md').write_text('\n'.join(lines) + '\n')


def freeze_selected():
    verify_freeze()
    if not (HERE / 'DEV_RESULTS.json').exists() or not (HERE / 'REPORT_DEV.md').exists():
        raise RuntimeError('run the development report before freezing selected weights')
    payload = {
        'source_freeze_sha256': sha(HERE / 'FREEZE.json'),
        'prereg_sha256': sha(HERE / 'PREREG.md'),
        'dev_results_sha256': sha(HERE / 'DEV_RESULTS.json'),
        'dev_report_sha256': sha(HERE / 'REPORT_DEV.md'),
        'seeds': list(SEEDS),
        'budgets': {
            'backbone': BACKBONE_STEPS, 'strong': STRONG_STEPS,
            'continue': CONTINUE_STEPS, 'corrector': CORRECTOR_STEPS},
        'primary_family': [list(x) for x in PRIMARY_COMPARISONS],
        'runs': {},
        'seed_caches': {},
        '2025_allowed': True,
        '2025_policy': 'one-time external evaluation after this freeze; no method/seed tuning',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    for seed in SEEDS:
        for kind in ('backbone', 'strong', 'continue'):
            path = run_dir(kind, seed)
            manifest = json.loads((path / 'manifest.json').read_text())
            checkpoint = path / 'selected.pt'
            if manifest['checkpoint_sha256'] != sha(checkpoint):
                raise RuntimeError('checkpoint/manifest mismatch: ' + str(path))
            payload['runs'][f'{kind}_s{seed}'] = {
                'manifest_sha256': sha(path / 'manifest.json'),
                'selected_dev_sha256': sha(path / 'selected_dev.json'),
                'checkpoint_sha256': sha(checkpoint),
                'macro_mae': manifest['macro_mae'],
                'selected_step': manifest['selected_step'],
            }
        payload['seed_caches'][str(seed)] = {
            'manifest_sha256': sha(seed_cache(seed) / 'manifest.json'),
            'input_freeze_sha256': sha(seed_cache(seed) / 'INPUT_FREEZE.json'),
            'teacher_sha256': json.loads((seed_cache(seed) / 'manifest.json').read_text())['teacher_sha256'],
        }
        for arm in CORRECTOR_ARMS:
            path = run_dir('corrector', seed, arm)
            manifest = json.loads((path / 'manifest.json').read_text())
            checkpoint = path / 'selected.pt'
            if manifest['checkpoint_sha256'] != sha(checkpoint):
                raise RuntimeError('corrector checkpoint/manifest mismatch: ' + str(path))
            payload['runs'][f'{arm}_s{seed}'] = {
                'manifest_sha256': sha(path / 'manifest.json'),
                'selected_dev_sha256': sha(path / 'selected_dev.json'),
                'checkpoint_sha256': sha(checkpoint),
                'macro_mae': manifest['macro_mae'],
                'selected_step': manifest['selected_step'],
                'seed_cache_sha256': manifest['seed_cache_sha256'],
            }
    destination = HERE / 'FREEZE_SELECTED.json'
    if destination.exists():
        old = json.loads(destination.read_text())
        old.pop('created_utc', None)
        new = dict(payload)
        new.pop('created_utc', None)
        if old != new:
            raise RuntimeError('selected freeze changed after 2025 gate')
    else:
        write(destination, payload)
    print(json.dumps({'freeze_selected': str(destination), 'runs': len(payload['runs'])}),
          flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze-selected', action='store_true')
    args = parser.parse_args()
    if args.freeze_selected:
        freeze_selected()
    else:
        build()
