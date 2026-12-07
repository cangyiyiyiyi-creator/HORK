import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import torch

from common_2025 import (
    BASE_2025, BASE_CACHE_2025, CORRECTOR_ARMS, HERE, KERNEL_2025, KERNEL_FREEZE_2025,
    REGIONS, SEED_2025, SEEDS, Base2025Cases, Seed2025Cases, Strong2025Cases,
    evaluate_corrector, evaluate_unet, macro_available, month_available,
    region_available, sha, stack, verify_selected, verify_sources_2025, write,
)
import common as fc
from models import Reconstruction, StrongReconstruction, build_corrector

OSLR_ARMS = ('satellite_coarse', 'satellite_fine')
CORRECTOR_KEYS = {
    'oslr': ('features', 'climate_pair', 'p0', 'keep', 'observed'),
    'meta': ('features', 'climate_pair', 'p0', 'keep', 'observed', 'latent',
             'kernel_base', 'prior_cams', 'prior_climate'),
}


def verify_case_freeze():
    p = HERE / 'FREEZE_2025_CASES.json'
    if not p.exists():
        raise RuntimeError('FREEZE_2025_CASES.json is missing; run prepare.py first')
    frozen = json.loads(p.read_text())
    if sha(BASE_CACHE_2025) != frozen['base_manifest_sha256']:
        raise RuntimeError('2025 base manifest changed after case freeze')
    for seed in SEEDS:
        if sha(SEED_2025[seed] / 'manifest.json') != frozen['seed_manifest_sha256'][str(seed)]:
            raise RuntimeError('2025 seed manifest changed after case freeze')
    if sha(KERNEL_FREEZE_2025) != frozen['kernel_freeze_sha256']:
        raise RuntimeError('2025 kernel freeze changed')
    return frozen


def load_model(path, model):
    model.load_state_dict(torch.load(path / 'selected.pt', map_location='cpu',
                                     weights_only=True))
    return model.cuda().eval()


def resolve_rows(seed, ref, rows_by_key):
    if ref == '__strong__':
        return rows_by_key[f'strong_s{seed}']
    if ref == '__unet__':
        return rows_by_key[f'backbone_s{seed}']
    if ref == '__continue__':
        return rows_by_key[f'continue_s{seed}']
    return rows_by_key[f'{ref}_s{seed}']


def daily_2025(treatment, control):
    key = lambda r: (r['region'], r['date'], r['donor'])
    t = {key(r): r for r in treatment}
    c = {key(r): r for r in control}
    if set(t) != set(c):
        raise RuntimeError('2025 paired case sets differ')
    counts = {}
    for row in treatment:
        group = (row['region'], row['date'][5:7])
        counts[group] = counts.get(group, 0) + 1
    cells = len(counts)
    days = 365
    daily = np.zeros(days)
    for row in treatment:
        k = key(row)
        day = (date.fromisoformat(row['date']) - date(2025, 1, 1)).days
        if not 0 <= day < days:
            raise RuntimeError('2025 date outside year')
        group = (row['region'], row['date'][5:7])
        daily[day] += days * (c[k]['mae'] - row['mae']) / (cells * counts[group])
    macro_t, cells_t = macro_available(treatment)
    macro_c, cells_c = macro_available(control)
    if cells_t != cells_c or cells_t != cells:
        raise RuntimeError('2025 macro cell coverage mismatch')
    expected = macro_c - macro_t
    if abs(daily.mean() - expected) > 1e-12:
        raise RuntimeError('2025 daily contribution identity failed')
    return daily, expected, cells


def block_2025(treatment, control, length, reps=2000):
    daily, expected, cells = daily_2025(treatment, control)
    rng = np.random.default_rng(20261019)
    # The first draw is kept only so the RNG stream consumed below is unchanged;
    # the interval and the null distribution then share one block resample matrix.
    rng.integers(365, size=int(np.ceil(365 / length)))
    starts = rng.integers(365, size=(reps, int(np.ceil(365 / length))))
    ids = (starts[:, :, None] + np.arange(length)[None, None, :]) % 365
    ids = ids.reshape(reps, -1)[:, :365]
    draws = daily[ids].mean(axis=1)
    lo, hi = np.quantile(draws, [.025, .975]).tolist()
    if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
        raise RuntimeError('degenerate bootstrap interval')
    centred = daily - daily.mean()
    null = centred[ids].mean(axis=1)
    p = (1 + int(np.sum(np.abs(null) >= abs(expected)))) / (reps + 1)
    return {
        'point_absolute_improvement': float(expected),
        'relative_gain': float(expected / (expected + macro_available(treatment)[0]))
        if expected + macro_available(treatment)[0] else None,
        'cells': int(cells),
        'block_days': int(length),
        'ci95_descriptive': [float(lo), float(hi)],
        'p_two_sided_descriptive': float(p),
        'reps': int(reps),
        'scope': '2025 post-freeze descriptive; not used for selection or tuning',
    }


def main():
    if (HERE / 'EVAL_2025.json').exists():
        raise RuntimeError('EVAL_2025.json already exists; 2025 evaluation is one-time')
    verify_sources_2025()
    selected = verify_selected()
    case_freeze = verify_case_freeze()
    base = json.loads(BASE_CACHE_2025.read_text())
    records = base['records']
    rows_by_key = {}
    macro_table = {}

    for seed in SEEDS:
        seed_manifest = json.loads((SEED_2025[seed] / 'manifest.json').read_text())
        seed_records = seed_manifest['records']
        # Full U-Net baselines.
        for kind, model_cls, cases_cls, arm in (
                ('backbone', Reconstruction, Base2025Cases, 'unet'),
                ('strong', StrongReconstruction, Strong2025Cases, 'unet_coords'),
                ('continue', Reconstruction, Base2025Cases, 'unet_continue')):
            key = f'{kind}_s{seed}'
            path = fc.run_dir(kind, seed)
            if sha(path / 'selected.pt') != selected['runs'][key]['checkpoint_sha256']:
                raise RuntimeError('2025 checkpoint differs from freeze: ' + key)
            model = model_cls('unet' if kind != 'strong' else 'unet_coords')
            model = load_model(path, model)
            cases = cases_cls(base['records'] if kind != 'strong' else records)
            rows = evaluate_unet(model, cases, 'cuda')
            rows_by_key[key] = rows
            value, cells = macro_available(rows)
            macro_table[key] = {
                'macro_mae': value, 'cells': cells,
                'regions': {r: region_available(rows, r)[0] for r in REGIONS},
                'months': {str(m): month_available(rows, m)[0] for m in range(1, 13)},
            }
            print(json.dumps({'2025_eval': key, 'macro_mae': value, 'cells': cells}),
                  flush=True)
        # Correctors.
        with_kernel = True
        for arm in CORRECTOR_ARMS:
            key = f'{arm}_s{seed}'
            path = fc.run_dir('corrector', seed, arm)
            if sha(path / 'selected.pt') != selected['runs'][key]['checkpoint_sha256']:
                raise RuntimeError('2025 checkpoint differs from freeze: ' + key)
            use_kernel = arm not in OSLR_ARMS
            cases = Seed2025Cases(seed, seed_records, use_kernel)
            model = build_corrector(arm, seed_manifest['statistics'],
                                    seed_manifest['latent_statistics'])
            model = load_model(path, model)
            keys = CORRECTOR_KEYS['oslr'] if not use_kernel else CORRECTOR_KEYS['meta']
            rows = evaluate_corrector(model, cases, 'cuda', keys)
            rows_by_key[key] = rows
            value, cells = macro_available(rows)
            macro_table[key] = {
                'macro_mae': value, 'cells': cells,
                'regions': {r: region_available(rows, r)[0] for r in REGIONS},
                'months': {str(m): month_available(rows, m)[0] for m in range(1, 13)},
            }
            print(json.dumps({'2025_eval': key, 'macro_mae': value, 'cells': cells}),
                  flush=True)

    comparisons = []
    for seed in SEEDS:
        for name, treatment_ref, control_ref in (
                ('cokr_cams_vs_exact_climate', 'cams_fit', 'climate_fit'),
                ('hokr_cams_vs_exact_climate', 'cams_hidden', 'climate_hidden'),
                ('hokr_local_vs_global', 'cams_hidden', 'cams_hidden_global'),
                ('oslr_lowfreq_vs_fullres', 'satellite_coarse', 'satellite_fine'),
                ('cokr_vs_strong_unet', 'cams_fit', '__strong__'),
                ('hokr_vs_strong_unet', 'cams_hidden', '__strong__'),
                ('oslr_vs_satellite_unet', 'satellite_coarse', '__unet__'),
                ('continue_vs_backbone', '__continue__', '__unet__')):
            t = resolve_rows(seed, treatment_ref, rows_by_key)
            c = resolve_rows(seed, control_ref, rows_by_key)
            entry = {
                'seed': seed, 'comparison': name,
                'treatment': treatment_ref, 'control': control_ref,
                'treatment_macro_mae': macro_available(t)[0],
                'control_macro_mae': macro_available(c)[0],
                'relative_gain': 1 - macro_available(t)[0] / macro_available(c)[0],
            }
            entry.update(block_2025(t, c, 7, 2000))
            entry['interval_28d'] = block_2025(t, c, 28, 1000)
            comparisons.append(entry)

    coverage = {
        'cases': len(records),
        'regions': {r: len([x for x in records if x['region'] == r]) for r in REGIONS},
        'months': {str(m): len([x for x in records if x['date'][5:7] == f'{m:02d}'])
                   for m in range(1, 13)},
        'date_min': min(x['date'] for x in records),
        'date_max': max(x['date'] for x in records),
        'cells_total': len({(x['region'], x['date'][5:7]) for x in records}),
    }
    result = {
        'scope': 'one-time 2025 external evaluation after FREEZE_SELECTED; no selection or tuning',
        'disclosure': '2025 was previously used by other project methods; this is not a first-contact blind test.',
        'case_freeze': case_freeze,
        'selected_freeze_sha256': sha(HERE.parent / 'FREEZE_SELECTED.json'),
        'coverage': coverage,
        'macro_table': macro_table,
        'comparisons_descriptive': comparisons,
        'note': '2025 point estimates and descriptive block intervals are reported after freezing; '
                'they are not used to pick methods, seeds, or settings. Missing region-month cells '
                'are excluded from the equal-weight macro, never imputed as zero.',
    }
    write(HERE / 'ROWS_2025.json', rows_by_key)
    write(HERE / 'EVAL_2025.json', result)
    write_report(result, rows_by_key)
    print(json.dumps({'2025_evaluation_complete': True, 'cases': len(records),
                      'arms': len(rows_by_key)}), flush=True)
    return result


def fmt(x, digits=6):
    return 'nan' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{digits}f}'


def write_report(result, rows_by_key):
    lines = [
        '# OSLR / COKR / HOKR：2025 时间外评价',
        '',
        '状态：在 `FREEZE_SELECTED.json` 之后一次性执行；未用 2025 分数选择方法/种子/参数。',
        '2025 年份此前已被项目其他方法使用；这不是首次接触的盲测。',
        '自然缺口按可用区域×月份单元等权，不做零占位。',
        '',
        f"案例数：{result['coverage']['cases']}；日期 {result['coverage']['date_min']} 至 "
        f"{result['coverage']['date_max']}；可用区域×月份单元 "
        f"{result['coverage']['cells_total']}/36。",
        '',
        '## 全部臂',
        '',
        '| 臂 | s0 | s1 | s2 | 单元数 |',
        '|---|---:|---:|---:|---:|',
    ]
    keys = ['backbone_s0', 'strong_s0', 'continue_s0']
    order = []
    for seed in SEEDS:
        for kind in ('backbone', 'strong', 'continue'):
            order.append(f'{kind}_s{seed}')
        for arm in CORRECTOR_ARMS:
            order.append(f'{arm}_s{seed}')
    # One row per arm, columns seeds, using the first seed's cell count.
    arm_names = ['unet', 'unet_coords', 'unet_continue'] + list(CORRECTOR_ARMS)
    for arm in arm_names:
        vals = []
        cells = None
        for seed in SEEDS:
            key = (f'{arm}_s{seed}' if arm in CORRECTOR_ARMS else
                   ('backbone_s' + str(seed) if arm == 'unet' else
                    ('strong_s' + str(seed) if arm == 'unet_coords' else
                     'continue_s' + str(seed))))
            m = result['macro_table'][key]
            vals.append(fmt(m['macro_mae'], 9))
            cells = m['cells']
        lines.append(f"| `{arm}` | " + ' | '.join(vals) + f' | {cells} |')
    lines += [
        '',
        '## CAMS 独立贡献（2025）',
        '',
        '| 种子 | COKR CAMS | COKR 气候 | 增益 | HOKR CAMS | HOKR 气候 | 增益 |',
        '|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for seed in SEEDS:
        a = result['macro_table']
        cg = 1 - a[f'cams_fit_s{seed}']['macro_mae'] / a[f'climate_fit_s{seed}']['macro_mae']
        hg = 1 - a[f'cams_hidden_s{seed}']['macro_mae'] / a[f'climate_hidden_s{seed}']['macro_mae']
        lines.append(
            f"| {seed} | {a[f'cams_fit_s{seed}']['macro_mae']:.9f} | "
            f"{a[f'climate_fit_s{seed}']['macro_mae']:.9f} | {cg:.3%} | "
            f"{a[f'cams_hidden_s{seed}']['macro_mae']:.9f} | "
            f"{a[f'climate_hidden_s{seed}']['macro_mae']:.9f} | {hg:.3%} |")
    lines += [
        '',
        '## 结构/预算对照（2025）',
        '',
        '| 种子 | OSLR 低频 | OSLR 全分辨率 | 低频增益 | HOKR 分层 | HOKR 全局 | 局部增益 | U-Net 4800 | +2400 | 继续增益 |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for seed in SEEDS:
        a = result['macro_table']
        lg = 1 - a[f'satellite_coarse_s{seed}']['macro_mae'] / a[f'satellite_fine_s{seed}']['macro_mae']
        hg = 1 - a[f'cams_hidden_s{seed}']['macro_mae'] / a[f'cams_hidden_global_s{seed}']['macro_mae']
        cg = 1 - a[f'continue_s{seed}']['macro_mae'] / a[f'backbone_s{seed}']['macro_mae']
        lines.append(
            f"| {seed} | {a[f'satellite_coarse_s{seed}']['macro_mae']:.9f} | "
            f"{a[f'satellite_fine_s{seed}']['macro_mae']:.9f} | {lg:.3%} | "
            f"{a[f'cams_hidden_s{seed}']['macro_mae']:.9f} | "
            f"{a[f'cams_hidden_global_s{seed}']['macro_mae']:.9f} | {hg:.3%} | "
            f"{a[f'backbone_s{seed}']['macro_mae']:.9f} | "
            f"{a[f'continue_s{seed}']['macro_mae']:.9f} | {cg:.3%} |")
    lines += [
        '',
        '## 主要比较（2025 描述性 7 天块区间）',
        '',
        '| 种子 | 比较 | 处理 | 对照 | 相对增益 | 7d 95% CI | 单元 |',
        '|---:|---|---|---|---:|---|---:|',
    ]
    for e in sorted(result['comparisons_descriptive'],
                    key=lambda x: (x['seed'], x['comparison'])):
        lines.append(
            f"| {e['seed']} | `{e['comparison']}` | `{e['treatment']}` | `{e['control']}` | "
            f"{e['relative_gain']:.3%} | [{e['ci95_descriptive'][0]:.3%}, "
            f"{e['ci95_descriptive'][1]:.3%}] | {e['cells']} |")
    lines += [
        '',
        '## 判读限制',
        '',
        '- 2025 是冻结后的一次性时间外评价；点估计与描述性区间不用于挑方法/种子。',
        '- 三种子不是三个独立日期样本；不合并扩大样本量。',
        '- 缺失的区域×月份单元被排除，不填入 0，也不改变 donor 协议。',
        '- 完整逐案例行见 `ROWS_2025.json`；汇总见 `EVAL_2025.json`。',
    ]
    (HERE / 'REPORT_2025.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
