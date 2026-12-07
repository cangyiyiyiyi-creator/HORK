"""Model-input identity on the three development regions (v5 acceptance step 1).

The rebuild calls the canonical functions directly (`make_multiyear_case`,
`fit_harmonic_climatology`, `innovation_features`, `read_cams`) with the frozen
bridge coefficients stored in the archived CAMS manifest, and compares every
array against the archived case file.  No tolerance is applied: any difference
stops the pipeline.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/home/hfuu/桌面/大气')
CAMS_PKG = ROOT / 'RESEARCH/method_parallel_v1/q1_cams_innovation_full_s0_v1_20261019'
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(CAMS_PKG))
sys.path.insert(1, str(ROOT))

from data import bridge_fit, innovation_features, read_cams  # noqa: E402
import locked_dates  # noqa: E402
from research_v2.multiyear_method import fit_harmonic_climatology, make_multiyear_case  # noqa: E402

CACHE = CAMS_PKG / 'cache'
DATA = ROOT / 'RESEARCH/data/q1_multiregion_point_v1'
PROTECTED_ROWS = None  # filled from the guard below


def load_arrays(region):
    folder = DATA / region
    length = int(np.searchsorted(np.load(DATA / 'dates.npy'), np.datetime64('2025-01-01')))
    arrays = {k: np.array(np.load(folder / f'{k}.npy', mmap_mode='r')[:length], copy=True)
              for k in ('field_linear', 'count', 'qa', 'cloud')}
    dates = np.load(DATA / 'dates.npy')[:length].astype('datetime64[D]')
    lat = np.load(folder / 'lat.npy')
    lon = np.load(folder / 'lon.npy')
    return arrays, dates, lat, lon


def main(sample=12):
    manifest = json.loads((CACHE / 'manifest.json').read_text())
    records = manifest['records']
    by_region = {}
    for r in records:
        by_region.setdefault(r['region'], []).append(r)
    picks = []
    rng = np.random.default_rng(20261021)
    for region, rows in by_region.items():
        for split in ('train', 'dev'):
            sel = [r for r in rows if r['split'] == split]
            idx = rng.choice(len(sel), min(2, len(sel)), replace=False)
            picks += [sel[i] for i in idx]
    results = []
    for region in by_region:
        arrays, dates, lat, lon = load_arrays(region)
        years = dates.astype('datetime64[Y]').astype(int) + 1970
        # Canonical prepare() blanks protected rows BEFORE building cases; the
        # history window then sees NaN instead of a labelled day.
        protected = locked_dates.protected_dates()
        is_protected = np.array([locked_dates.normalize_date(str(d)) in protected for d in dates])
        for key, arr in arrays.items():
            arr[is_protected] = 0 if key == 'count' else np.nan
        train = np.isin(years, [2022, 2023]) & ~is_protected
        climate = fit_harmonic_climatology(arrays['field_linear'], dates, train, arrays['count']).predict(dates)
        beta = np.asarray(manifest['regions'][region]['bridge_beta'], float)
        climate_beta = np.asarray(manifest['regions'][region]['climate_bridge_beta'], float)
        for r in [x for x in picks if x['region'] == region]:
            day = int(np.flatnonzero(dates == np.datetime64(r['date']))[0])
            donor = int(np.flatnonzero(dates == np.datetime64(r['donor']))[0])
            case = make_multiyear_case(*(arrays[k] for k in ('field_linear', 'count', 'qa', 'cloud')),
                                       dates, lat, lon, climate, day, donor, r['split'])
            if case is None:
                results.append(dict(region=region, date=r['date'], rebuilt=False,
                                    note='case rejected by canonical builder'))
                continue
            cams, edge, digest = read_cams(dates[day], lat, lon)
            prior = (beta[0] + beta[1] * (cams + 5) + beta[2] * climate[day]).astype('float32')
            extra = innovation_features(prior, case['xs'].numpy())
            cprior = (climate_beta[0] + climate_beta[1] * climate[day]).astype('float32')
            extra_climate = innovation_features(cprior, case['xs'].numpy())
            archived = np.load(CACHE / r['file'], allow_pickle=False)
            checks = {}
            for key in ('xs', 'xt', 'xc', 'y', 'miss'):
                new = case[key].numpy()
                old = archived[key]
                checks[key] = dict(equal=bool(np.array_equal(old, new)),
                                   max_abs=float(np.max(np.abs(old.astype(np.float64) - new.astype(np.float64)))))
            for key, new in (('extra', extra), ('extra_climate', extra_climate)):
                old = archived[key]
                checks[key] = dict(equal=bool(np.array_equal(old, new)),
                                   max_abs=float(np.max(np.abs(old.astype(np.float64) - new.astype(np.float64)))))
            results.append(dict(region=region, date=r['date'], donor=r['donor'], split=r['split'],
                                rebuilt=True, edge_pixels=int(edge), cams_sha_match=bool(digest == r['cams_sha256']),
                                checks=checks,
                                all_equal=all(v['equal'] for v in checks.values())))
    bad = [r for r in results if not r.get('rebuilt', False) or not r.get('all_equal', False)]
    payload = dict(pass_all=not bad, cases=len(results), failures=bad,
                   worst_max_abs=max((v['max_abs'] for r in results if r.get('rebuilt')
                                      for v in r['checks'].values()), default=None),
                   rows=results)
    (HERE / 'INPUT_ACCEPTANCE_V5.json').write_text(json.dumps(payload, indent=1, ensure_ascii=False) + '\n')
    print(f"cases {len(results)} pass_all={payload['pass_all']} worst={payload['worst_max_abs']}")
    for r in results:
        if r.get('rebuilt'):
            print(f"{r['region']:4s} {r['date']} {r['split']:5s} equal={r['all_equal']} "
                  f"cams_sha={r['cams_sha_match']} worst={max(v['max_abs'] for v in r['checks'].values()):.3e}")
        else:
            print(r)


if __name__ == '__main__':
    main()
