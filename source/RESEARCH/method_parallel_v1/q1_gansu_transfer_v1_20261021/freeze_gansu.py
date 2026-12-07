"""Freeze the Gansu-Ningxia transfer cases and parameters (no scoring).

Steps, in order, with no model inference:
  1. load the raw nw_ganning cache through the same `Region` used for 2024/2025;
  2. fit local climatology on 2022-2023 (inside `Region`) and the bridge
     coefficients with the production `bridge_fit` estimator (2022-2023 only);
  3. build the frozen case index for 2024 and 2025 under the pre-registered
     rules in `PREREG.md`, recording every exclusion with a reason;
  4. hash the cache, the frozen models, the dependencies and the case index;
  5. write `GANSU_FREEZE.json` with `ready_for_scoring`.

`ready_for_scoring` is true only when every check passes. A second run must
reproduce the stored freeze byte-for-byte, otherwise it refuses.
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
V5 = HERE.parent / 'q1_hokr_spatial_transfer_v5_20261021'
if str(V5) not in sys.path:
    sys.path.insert(0, str(V5))
import adapter_v5 as A  # noqa: E402

from research_v2.multiyear_method import make_multiyear_case  # noqa: E402
from research_v2.train_multiyear_fusion import donor_dates  # noqa: E402

REGION = 'nw_ganning'
DATA_ROOT = A.ROOT / 'RESEARCH/data/q1_spatial_transfer_v2'
TARGET_YEARS = (2024, 2025)
COVERAGE = 0.08
MIN_MONTH_CASES = 5
FREEZE = HERE / 'GANSU_FREEZE.json'
CASES = HERE / 'GANSU_CASES.json'
ARRAYS = ('field_linear', 'count', 'qa', 'cloud')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + '\n')
    tmp.replace(path)


def main():
    region = A.Region(REGION, data_root=DATA_ROOT)
    years = region.dates.astype('datetime64[Y]').astype(int) + 1970
    legal_train = np.isin(years, [2022, 2023]) & ~region.is_protected
    beta, climate_beta, used, refs = A.cams_data.bridge_fit(
        region.arrays, region.dates, region.lat, region.lon, region.climate, legal_train)
    beta = np.asarray(beta, float)
    climate_beta = np.asarray(climate_beta, float)
    if not (np.isfinite(beta).all() and np.isfinite(climate_beta).all()):
        raise RuntimeError('non-finite bridge coefficients')
    if any(str(region.dates[i])[:4] not in ('2022', '2023') for i in np.flatnonzero(legal_train)):
        raise RuntimeError('bridge fit used a year outside 2022/2023')
    region.beta = beta
    region.climate_beta = climate_beta
    print(json.dumps({'bridge_beta': beta.tolist(),
                      'climate_bridge_beta': climate_beta.tolist(),
                      'bridge_train_days': len(used)}), flush=True)

    coverage = (np.isfinite(region.arrays['field_linear']) &
                (region.arrays['field_linear'] > 0)).mean((1, 2))
    records, exclusions = [], []
    for year in TARGET_YEARS:
        for day in np.flatnonzero((years == year) & (coverage >= COVERAGE)
                                  & ~region.is_protected):
            date = str(region.dates[day])
            month = int(date[5:7])
            donors = donor_dates(region.dates, coverage, year, month, 1)
            if not donors:
                exclusions.append({'date': date, 'reason': 'no_donor_in_month'})
                continue
            for donor in donors:
                donor_date = str(region.dates[donor])
                if donor == day:
                    exclusions.append({'date': date, 'donor': donor_date,
                                       'reason': 'donor_equals_target'})
                    continue
                try:
                    A.locked_dates.assert_not_protected([date, donor_date],
                                                        context='gansu case')
                except PermissionError:
                    exclusions.append({'date': date, 'donor': donor_date,
                                       'reason': 'protected_date'})
                    continue
                target = region.arrays['field_linear'][day]
                valid = np.isfinite(target) & (target > 0)
                donor_field = region.arrays['field_linear'][donor]
                donor_visible = np.isfinite(donor_field) & (donor_field > 0)
                keep = int((valid & donor_visible).sum())
                hidden = int((valid & ~donor_visible).sum())
                case = make_multiyear_case(
                    *(region.arrays[k] for k in ARRAYS), region.dates, region.lat,
                    region.lon, region.climate, day, donor, 'gansu')
                if case is None:
                    exclusions.append({'date': date, 'donor': donor_date,
                                       'reason': 'insufficient_keep_or_miss',
                                       'keep': keep, 'miss': hidden})
                    continue
                try:
                    _cams, edge, cams_sha = A.read_cams(region.dates[day], region.lat,
                                                        region.lon)
                except Exception as error:  # missing or failed CAMS day
                    exclusions.append({'date': date, 'donor': donor_date,
                                       'reason': 'cams_unavailable',
                                       'detail': f'{type(error).__name__}: {error}'})
                    continue
                miss = case['miss'][0].numpy().astype(bool)
                if (int(miss.sum()) != hidden or int((valid & ~miss).sum()) != keep
                        or int((miss & ~valid).sum()) != 0):
                    raise RuntimeError('hidden-cell bookkeeping mismatch: ' + date)
                records.append({
                    'region': REGION, 'date': date, 'donor': donor_date,
                    'year': year, 'month': date[5:7],
                    'coverage': float(coverage[day]),
                    'n_keep': keep, 'n_miss': hidden,
                    'edge_pixels': int(edge), 'cams_sha256': cams_sha,
                })
        print(json.dumps({'year': year,
                          'cases': len([r for r in records if r['year'] == year]),
                          'exclusions': len(exclusions)}), flush=True)

    # keep/miss from the case itself (the arithmetic above is only a guard)
    for row in records:
        if row['n_miss'] < 50:
            raise RuntimeError('frozen case with fewer than 50 hidden cells: ' + row['date'])

    counts = Counter(r['year'] for r in records)
    monthly = Counter((r['year'], r['month']) for r in records)
    included_months = {str(y): sorted(m for (yy, m), n in monthly.items()
                                      if yy == y and n >= MIN_MONTH_CASES)
                       for y in TARGET_YEARS}
    thin = [{'year': y, 'month': m, 'cases': n} for (y, m), n in sorted(monthly.items())
            if n < MIN_MONTH_CASES]
    reasons = Counter(e['reason'] for e in exclusions)

    cache_dir = DATA_ROOT / REGION
    source = {str(p.relative_to(A.ROOT)): sha(p)
              for p in sorted(cache_dir.glob('*.npy'))}
    source[str((DATA_ROOT / 'dates.npy').relative_to(A.ROOT))] = sha(DATA_ROOT / 'dates.npy')
    dependencies = {
        'selected_freeze_sha256': sha(A.FORMAL / 'FREEZE_SELECTED.json'),
        'formal_source_freeze_sha256': sha(A.FORMAL / 'FREEZE.json'),
        'evaluation_2025_source_freeze_sha256': sha(
            A.FORMAL / 'evaluation_2025/FREEZE_2025_SOURCE.json'),
        'multiyear_method_sha256': sha(A.ROOT / 'research_v2/multiyear_method.py'),
        'train_multiyear_fusion_sha256': sha(
            A.ROOT / 'research_v2/train_multiyear_fusion.py'),
        'adapter_v5_sha256': sha(V5 / 'adapter_v5.py'),
        'prereg_sha256': sha(HERE / 'PREREG.md'),
        'freeze_script_sha256': sha(HERE / 'freeze_gansu.py'),
    }
    case_payload = {
        'region': REGION, 'target_years': list(TARGET_YEARS),
        'coverage_threshold': COVERAGE, 'min_month_cases': MIN_MONTH_CASES,
        'selection': 'all target days with coverage>=0.08, one donor per year-month '
                     '(donor_dates(...,1)), protected dates refused',
        'records': records, 'exclusions': exclusions,
        'counts_by_year': {str(k): v for k, v in counts.items()},
        'counts_by_year_month': {f'{y}-{m}': n for (y, m), n in sorted(monthly.items())},
        'included_months': included_months,
        'thin_months_excluded_from_macro': thin,
        'exclusion_reasons': dict(reasons),
        'n_excluded_total': len(exclusions),
    }
    if CASES.exists():
        old = json.loads(CASES.read_text())
        if old != case_payload:
            raise RuntimeError('case list changed; open a new version directory')
    else:
        write(CASES, case_payload)

    payload = {
        'region': REGION,
        'bridge_beta': beta.tolist(),
        'climate_bridge_beta': climate_beta.tolist(),
        'bridge_train_years': [2022, 2023],
        'bridge_train_days': len(used),
        'case_index_sha256': sha(CASES),
        'case_counts': {str(k): v for k, v in counts.items()},
        'included_months': included_months,
        'source_cache': source,
        'dependencies': dependencies,
        'disclosure': 'frozen-model transfer using local 2022-2023 climatology and '
                      'bridge coefficients; CAMS grid clips 6.26% of the region',
        'no_training': True,
        'embedded_protected_dates_used': False,
    }
    if FREEZE.exists():
        old = json.loads(FREEZE.read_text())
        old.pop('ready_for_scoring', None)
        if old != payload:
            raise RuntimeError('freeze changed; open a new version directory')
    payload['ready_for_scoring'] = True
    write(FREEZE, payload)
    print(json.dumps({'cases': dict(counts), 'included_months': included_months,
                      'exclusions': dict(reasons), 'ready_for_scoring': True}))
    _ = torch  # adapter import already configured determinism; no model is run here


if __name__ == '__main__':
    main()
