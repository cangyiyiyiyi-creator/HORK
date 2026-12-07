"""Shared E2 machinery: dataset registry, frozen case rebuilding, feature extraction.

Everything here is inference-time visible only. No hidden truth, no model errors,
no `n_high`. The truth-destruction test in `audit_leakage.py` enforces this.

Case reconstruction uses the same frozen adapter (`adapter_r3.Region.case`) that
produced the per-case rows, so the rebuilt geometry matches the evaluated cases.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

P = Path(__file__).resolve().parent
ROOT = next(x for x in P.parents if (x / 'research_v3').is_dir())
R3 = ROOT / 'RESEARCH/method_parallel_v1/q1_r3_hokr_v1_20261020'
FORMAL = ROOT / 'RESEARCH/method_parallel_v1/q1_three_methods_formal_v1_20261019'
V5 = ROOT / 'RESEARCH/hokr_submission_en_v5_20261102'
for p in (str(R3), str(FORMAL)):
    if p not in sys.path:
        sys.path.insert(0, p)

import adapter_r3 as A  # noqa: E402
import common as fc  # noqa: E402

HIGH = 1.0733914613723756
CAMS_MAIN = ROOT / 'RESEARCH/method_parallel_v1/q1_cams_gee_full_20261019/full'
CAMS_2021H2 = ROOT / 'RESEARCH/data/q1_cams_crossyear_2021h2'

DATASETS = {
    '2021H2': {
        'rows': V5 / 'VALIDATION_2021H2/ROWS_2021H2_s0-1-2.json',
        'cases': V5 / 'VALIDATION_2021H2/CASES_2021H2_s0-1-2.json',
        'kind': 'legacy', 'cams': str(CAMS_2021H2), 'role': 'fit',
    },
    '2024DEV': {
        'rows': P / 'ROWS_2024_DEV_s0-1-2.json',
        'cases': None,  # taken from cache_s0 manifest, split == dev
        'kind': 'manifest', 'cams': str(CAMS_MAIN), 'role': 'fit',
    },
    '2025': {
        'rows': V5 / 'VALIDATION_2025/ROWS_2025_s0-1-2_dedup.json',
        'cases': V5 / 'VALIDATION_2025/CASES_2025_s0-1-2_dedup.json',
        'kind': 'legacy', 'cams': str(CAMS_MAIN), 'role': 'calibrate',
    },
    '2026AUTHOR': {
        'rows': V5 / 'VALIDATION_2026_AUTHOR/ROWS_2026_AUTHOR_s0-1-2.json',
        'cases': V5 / 'VALIDATION_2026_AUTHOR/CASES_2026_AUTHOR.json',
        'kind': 'author2026', 'cams': str(CAMS_MAIN), 'role': 'test',
    },
    '2026PREREG': {
        'rows': V5 / 'VALIDATION_2026/ROWS_2026_CAMS_s0-1-2.json',
        'cases': V5 / 'VALIDATION_2026/CASES_2026_CAMS.json',
        'kind': 'legacy', 'cams': str(CAMS_MAIN), 'role': 'test_secondary',
    },
}

REGIONS = ('ncp', 'yrd', 'scb')

FEATURES = (
    'coverage', 'visible_fraction', 'log_hidden', 'hidden_frac',
    'dist_mean', 'dist_p90', 'support_mean', 'support_p10',
    'connectivity', 'log_gap_components', 'largest_gap_frac',
    'prior_mean', 'prior_std', 'innov_abs_mean', 'innov_abs_p90', 'innov_bias',
    'month_sin', 'month_cos', 'gap_lat', 'gap_lon',
)


def sha(path):
    import hashlib
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def dev_records():
    """The 903 frozen 2024 dev records (split == 'dev' in the training cache)."""
    manifest = json.loads((FORMAL / 'cache_s0/manifest.json').read_text())
    out = []
    for r in manifest['records']:
        if r['split'] != 'dev':
            continue
        if r['region'] not in REGIONS:
            continue
        out.append({'region': r['region'], 'date': r['date'], 'donor': r['donor']})
    seen, uniq = set(), []
    for r in out:
        key = (r['region'], r['date'], r['donor'])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)
    return uniq


def dataset_cases(name):
    spec = DATASETS[name]
    if spec['kind'] == 'manifest':
        return dev_records()
    records = json.loads(Path(spec['cases']).read_text())
    seen, uniq = set(), []
    for r in records:
        key = (r['region'], r['date'], r['donor'])
        if key in seen:
            continue
        seen.add(key)
        uniq.append({'region': r['region'], 'date': r['date'], 'donor': r['donor']})
    return uniq


def load_rows(name):
    """Per-case rows, one entry per (region, date, donor, seed)."""
    path = Path(DATASETS[name]['rows'])
    rows = json.loads(path.read_text())
    out = []
    for r in rows:
        out.append({'region': r['region'], 'date': r['date'], 'donor': r['donor'],
                    'seed': int(r.get('seed', 0)),
                    'hokr': float(r['hokr']), 'strong': float(r['strong'])})
    return out


def label_table(name):
    """One row per (region, date, donor): hokr/strong per seed and the tie-safe label."""
    rows = load_rows(name)
    table = {}
    for r in rows:
        key = (r['region'], r['date'], r['donor'])
        rec = table.setdefault(key, {'region': r['region'], 'date': r['date'],
                                     'donor': r['donor']})
        rec[f"hokr_s{r['seed']}"] = r['hokr']
        rec[f"strong_s{r['seed']}"] = r['strong']
    for rec in table.values():
        for seed in (0, 1, 2):
            h, s = rec.get(f'hokr_s{seed}'), rec.get(f'strong_s{seed}')
            if h is None or s is None:
                continue
            gap = s - h  # positive => HOKR better
            rec[f'gap_s{seed}'] = gap
            if abs(h - s) <= 1e-6 * s:
                rec[f'label_s{seed}'] = 0
                rec[f'tie_s{seed}'] = 1
            else:
                rec[f'label_s{seed}'] = int(gap > 0)
                rec[f'tie_s{seed}'] = 0
    return table


def _region_builders(name):
    """Yield (region_key, region_object) with the correct CAMS directory per dataset."""
    spec = DATASETS[name]
    A.CAMS = Path(spec['cams'])
    if spec['kind'] == 'author2026':
        author_dir = str(V5 / 'VALIDATION_2026_AUTHOR')
        if author_dir not in sys.path:
            sys.path.insert(0, author_dir)
        import run_eval_2026_author as E26
        for key in REGIONS:
            yield key, E26.Region2026Author(key)
        return
    for key in REGIONS:
        yield key, A.Region(key)


def case_features(case, region, date):
    """Pre-registered features from one rebuilt case. Never touches hidden truth."""
    keep = np.asarray(case['keep'], bool)
    miss = case['miss'].numpy()[0].astype(bool)
    valid = np.asarray(case['valid'], bool)
    xs = case['xs'].numpy()
    base = xs[0].astype('float64')
    support = xs[3].astype('float64')
    dist_score = np.clip(xs[2].astype('float64'), 1e-12, 1.0)
    prior = case['prior_cams'].numpy()[0].astype('float64')

    dist_km = -30.0 * np.log(dist_score)
    neigh = ndimage.convolve(keep.astype('float64'), np.ones((3, 3)), mode='constant')
    connectivity = float((neigh[miss] > 0).mean()) if miss.any() else 0.0
    labels, count = ndimage.label(miss, structure=np.ones((3, 3), int))
    sizes = ndimage.sum(miss, labels, range(1, count + 1)) if count else np.array([0.0])

    innov = (base - prior)[keep]
    yy, xx = np.mgrid[0:miss.shape[0], 0:miss.shape[1]]
    weight = miss.astype('float64')
    total = weight.sum() if weight.sum() > 0 else 1.0
    gap_lat = float((yy * weight).sum() / total)
    gap_lon = float((xx * weight).sum() / total)
    month = int(str(date)[5:7])
    angle = 2 * math.pi * (month - 1) / 12.0

    feats = {
        'coverage': float(valid.mean()),
        'visible_fraction': float(keep.mean()),
        'log_hidden': float(np.log1p(miss.sum())),
        'hidden_frac': float(miss.sum() / max(valid.sum(), 1)),
        'dist_mean': float(dist_km[miss].mean()) if miss.any() else 0.0,
        'dist_p90': float(np.quantile(dist_km[miss], .9)) if miss.any() else 0.0,
        'support_mean': float(support[miss].mean()) if miss.any() else 0.0,
        'support_p10': float(np.quantile(support[miss], .1)) if miss.any() else 0.0,
        'connectivity': connectivity,
        'log_gap_components': float(np.log1p(count)),
        'largest_gap_frac': float(sizes.max() / max(miss.sum(), 1)),
        'prior_mean': float(prior[miss].mean()) if miss.any() else float(prior.mean()),
        'prior_std': float(prior[miss].std()) if miss.any() else float(prior.std()),
        'innov_abs_mean': float(np.abs(innov).mean()) if innov.size else 0.0,
        'innov_abs_p90': float(np.quantile(np.abs(innov), .9)) if innov.size else 0.0,
        'innov_bias': float(innov.mean()) if innov.size else 0.0,
        'month_sin': float(np.sin(angle)),
        'month_cos': float(np.cos(angle)),
        'gap_lat': gap_lat,
        'gap_lon': gap_lon,
        'region': region,
    }
    return feats


def build_dataset(name, limit=0, verbose=True):
    """Rebuild every case of a dataset and return feature rows keyed by case."""
    cases = dataset_cases(name)
    wanted = {}
    for r in cases:
        wanted.setdefault(r['region'], []).append((r['date'], r['donor']))
    out = []
    for region, obj in _region_builders(name):
        picks = wanted.get(region, [])
        if limit:
            picks = picks[:limit]
        for date, donor in picks:
            try:
                case = obj.case(date, donor)
            except Exception as exc:  # missing CAMS day, empty mask, ...
                if verbose:
                    print(json.dumps({'skip': [region, date, donor],
                                      'error': str(exc)[:120]}), flush=True)
                continue
            if case is None:
                continue
            feats = case_features(case, region, date)
            feats.update({'date': date, 'donor': donor})
            out.append(feats)
        if verbose:
            print(json.dumps({'dataset': name, 'region': region,
                              'rows': sum(1 for r in out if r['region'] == region)}),
                  flush=True)
        del obj
    return out


def merge_labels(features, name):
    table = label_table(name)
    merged, missing = [], 0
    for f in features:
        key = (f['region'], f['date'], f['donor'])
        rec = table.get(key)
        if rec is None:
            missing += 1
            continue
        row = dict(f)
        for seed in (0, 1, 2):
            for field in (f'hokr_s{seed}', f'strong_s{seed}', f'gap_s{seed}',
                          f'label_s{seed}', f'tie_s{seed}'):
                row[field] = rec.get(field)
        merged.append(row)
    return merged, missing


def date_block_ci(dates, values, reps=5000, seed=0, alpha=0.05):
    """Date-block bootstrap CI for the mean of `values` (resample dates, not cases)."""
    dates = np.asarray(dates)
    values = np.asarray(values, float)
    uniq, idx = np.unique(dates, return_inverse=True)
    sums = np.bincount(idx, weights=values, minlength=len(uniq))
    counts = np.bincount(idx, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(uniq), (reps, len(uniq)))
    stats = sums[pick].sum(1) / counts[pick].sum(1)
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
