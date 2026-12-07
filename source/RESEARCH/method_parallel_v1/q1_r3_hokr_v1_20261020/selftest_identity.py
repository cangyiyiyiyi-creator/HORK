"""Layer-1 identity self-test for the R3 adapter.

For a stratified sample of official v1 cases (all three regions, low/median/high
visible fraction), rebuild the case with `keep = valid & donor_visible` through the
adapter and require bit-identical `xs/xt/xc/y/miss` versus the original
`make_multiyear_case`.  Reads raw arrays only; writes nothing.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parent / 'q1_three_methods_formal_v1_20261019'
BASE = PKG.parent / 'q1_cams_innovation_full_s0_v1_20261019'
sys.path.insert(0, str(HERE.parents[2]))          # repo root for research_v2
sys.path.insert(0, str(HERE))

from research_v2.multiyear_method import (  # noqa: E402
    fit_harmonic_climatology, make_multiyear_case,
)
from research_v2.train_multiyear_fusion import donor_dates  # noqa: E402
from case_builder import build_case  # noqa: E402

DATA = HERE.parents[1] / 'data/q1_multiregion_point_v1'
PER_REGION = 6


def main():
    records = json.loads((BASE / 'cache/manifest.json').read_text())['records']
    dev = [r for r in records if r['split'] == 'dev']
    print('dev records', len(dev))

    all_dates = np.load(DATA / 'dates.npy', allow_pickle=False).astype('datetime64[D]')
    index = {str(d): i for i, d in enumerate(all_dates)}
    results, failures = [], []
    for region in ('ncp', 'yrd', 'scb'):
        rows = [r for r in dev if r['region'] == region]
        rows.sort(key=lambda r: r['edge_pixels'])
        picks = [rows[0], rows[len(rows) // 2], rows[-1]] + rows[1:4]
        for rec in picks[:PER_REGION]:
            folder = DATA / region
            arrays = {k: np.array(np.load(folder / (k + '.npy'), mmap_mode='r'), copy=True)
                      for k in ('field_linear', 'count', 'qa', 'cloud')}
            lat = np.load(folder / 'lat.npy')
            lon = np.load(folder / 'lon.npy')
            years = all_dates.astype('datetime64[Y]').astype(int) + 1970
            train = np.isin(years, [2022, 2023])
            climate = fit_harmonic_climatology(
                arrays['field_linear'], all_dates, train, arrays['count']).predict(all_dates)
            day, donor = index[rec['date']], index[rec['donor']]
            ref = make_multiyear_case(
                *(arrays[k] for k in ('field_linear', 'count', 'qa', 'cloud')),
                all_dates, lat, lon, climate, day, donor, 'dev')
            valid = np.isfinite(arrays['field_linear'][day]) & (arrays['field_linear'][day] > 0)
            donor_visible = np.isfinite(arrays['field_linear'][donor]) & (arrays['field_linear'][donor] > 0)
            got = build_case(
                *(arrays[k] for k in ('field_linear', 'count', 'qa', 'cloud')),
                all_dates, lat, lon, climate, day, donor, keep=valid & donor_visible)
            if ref is None or got is None:
                failures.append((region, rec['date'], 'case_none'))
                continue
            diffs = {k: float(np.max(np.abs(ref[k].numpy().astype('float64')
                                             - got[k].numpy().astype('float64'))))
                     for k in ('xs', 'xt', 'xc', 'y', 'miss')}
            exact = all(np.array_equal(ref[k].numpy(), got[k].numpy())
                        for k in ('xs', 'xt', 'xc', 'y', 'miss'))
            results.append({'region': region, 'date': rec['date'], 'donor': rec['donor'],
                            'visible_fraction': got['visible_fraction'],
                            'exact': exact, 'max_abs_diff': diffs})
            if not exact:
                failures.append((region, rec['date'], diffs))

    print('cases tested', len(results), '| exact', sum(r['exact'] for r in results))
    for r in results:
        print(f"  {r['region']} {r['date']} vis={r['visible_fraction']:.3f} "
              f"exact={r['exact']} maxdiff={max(r['max_abs_diff'].values()):.2e}")
    if failures:
        print('FAILURES:', failures)
        raise SystemExit(1)
    print('LAYER-1 IDENTITY: PASS')


if __name__ == '__main__':
    main()
