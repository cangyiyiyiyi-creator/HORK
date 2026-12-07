"""2026 holdout with the CAMS prior: the manuscript's main configuration.

CAMS NRT has the NO2 column from 2022 onward, so 2026 supports the same
`cams_hidden` workflow and the same-information strong U-Net used in the paper.
Uses the frozen 2022-2023 bridges, statistics and checkpoints; inference only.

Reuses adapter_r3.Region for CAMS reading, prior construction and case building,
so the 2026 pipeline is the training pipeline.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np  # noqa: E402
import torch  # noqa: E402

P = Path(__file__).resolve().parent
ROOT = next(x for x in P.parents if (x / 'research_v3').is_dir())
R3 = ROOT / 'RESEARCH/method_parallel_v1/q1_r3_hokr_v1_20261020'
FORMAL = ROOT / 'RESEARCH/method_parallel_v1/q1_three_methods_formal_v1_20261019'
sys.path.insert(0, str(R3))
sys.path.insert(0, str(FORMAL))
import adapter_r3 as A  # noqa: E402
import common as fc  # noqa: E402
from research_v2.train_multiyear_fusion import donor_dates  # noqa: E402

TARGET_YEAR = 2026
HIGH_THRESHOLD = 1.0733914613723756  # frozen training-set threshold, log10 units
ARRAYS = ('field_linear', 'count', 'qa', 'cloud')
COVERAGE_MIN = 0.08


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def build_cases(regions, donors):
    records = []
    for region, reg in regions.items():
        coverage = (np.isfinite(reg.arrays['field_linear'])
                    & (reg.arrays['field_linear'] > 0)).mean((1, 2))
        years = reg.dates.astype('datetime64[Y]').astype(int) + 1970
        days = np.flatnonzero((years == TARGET_YEAR) & (coverage >= COVERAGE_MIN) & ~reg.is_protected)
        for day in days:
            month = int(str(reg.dates[day])[5:7])
            for donor in sorted(set(donor_dates(reg.dates, coverage, TARGET_YEAR, month, donors))):
                if day != donor:
                    records.append({'region': region, 'date': str(reg.dates[day]),
                                    'donor': str(reg.dates[donor])})
    return records


class Region2026Author(A.Region):
    """A.Region pointed at the author-provided 2026 grid (Jan-Jun 2026).

    The author product is daily point-level TROPOMI after QA and IQR screening;
    it was binned to the frozen 0.05-degree regional grid by grid_2026_author.py.
    December 2025 history comes from the frozen 2021-2025 product.
    """

    def __init__(self, key, history_start=np.datetime64('2025-12-01')):
        self.region = key
        grid = ROOT / 'RESEARCH/data/q1_multiregion_point_2026_author'
        dates26 = np.load(grid / 'dates.npy').astype('datetime64[D]')
        folder = grid / key
        arrays26 = {name: np.array(np.load(folder / f'{name}.npy', mmap_mode='r'), copy=True)
                    for name in ('field_linear', 'count', 'qa', 'cloud')}
        ref = A.Region(key)  # frozen 2021-2025 product
        keep = (ref.dates >= history_start) & (ref.dates < dates26[0])
        self.dates = np.concatenate([ref.dates[keep], dates26])
        self.arrays = {name: np.concatenate([ref.arrays[name][keep], arrays26[name]], axis=0)
                       for name in ('field_linear', 'count', 'qa', 'cloud')}
        self.lat = np.load(folder / 'lat.npy')
        self.lon = np.load(folder / 'lon.npy')
        self.index = {str(d): i for i, d in enumerate(self.dates)}
        protected = fc.locked_dates.protected_dates()
        self.is_protected = np.array(
            [fc.locked_dates.normalize_date(str(d)) in protected for d in self.dates])
        for name, array in self.arrays.items():
            array[self.is_protected] = 0 if name == 'count' else np.nan
        from grid_2026_author import _reference_climatology
        self.climate = _reference_climatology(key).predict(self.dates)
        base = json.loads((A.D.BASE_CACHE / 'manifest.json').read_text())
        self.beta = np.asarray(base['regions'][key]['bridge_beta'], float)
        self.climate_beta = np.asarray(base['regions'][key]['climate_bridge_beta'], float)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', default='0')
    parser.add_argument('--donors', type=int, default=3)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]

    regions = {name: Region2026Author(name) for name in ('ncp', 'yrd', 'scb')}
    records = build_cases(regions, args.donors)
    if args.limit:
        step = max(1, len(records) // args.limit)
        records = records[::step][:args.limit]
    print(json.dumps({'cases': len(records),
                      'by_region': {r: sum(1 for x in records if x['region'] == r) for r in regions}}),
          flush=True)

    (P / 'CASES_2026_AUTHOR.json').write_text(json.dumps(records, ensure_ascii=False, indent=2))
    (P / 'FREEZE_2026_AUTHOR.json').write_text(json.dumps({
        'state': 'frozen_before_2026_author_grid_inference',
        'target_year': TARGET_YEAR, 'seeds': seeds, 'donors': args.donors,
        'cases': len(records), 'cases_sha256': sha(P / 'CASES_2026_AUTHOR.json'),
        'coverage_min': COVERAGE_MIN,
        'source': 'author China_mainland_2026_IQR_filtered (Jan-Jun 2026)',
        'grid': 'RESEARCH/data/q1_multiregion_point_2026_author',
        'prior': 'CAMS NRT NO2 with 2022-2023 frozen bridge',
        'checkpoints': {f'cams_hidden_s{s}': sha(fc.run_dir('corrector', s, 'cams_hidden') / 'selected.pt')
                        for s in seeds},
        'strong': {f'unet_coords_s{s}': sha(fc.run_dir('strong', s) / 'selected.pt') for s in seeds},
        'no_training': True,
    }, indent=2))

    rows = []
    for seed in seeds:
        strong = A.load_strong(seed)
        backbone = A.load_backbone(seed)
        man = json.loads((fc.seed_cache(seed) / 'manifest.json').read_text())
        corrector = A.load_corrector(seed, 'cams_hidden', man['statistics'], man['latent_statistics'])
        for i, rec in enumerate(records):
            reg = regions[rec['region']]
            try:
                case = reg.case(rec['date'], rec['donor'])
            except Exception as exc:
                print(json.dumps({'skip': rec, 'error': str(exc)[:100]}), flush=True)
                continue
            if case is None:
                continue
            miss = case['miss'].numpy()[0].astype(bool)
            y = case['y'].numpy()[0].astype('float64')
            q = A.seed_quantities(case, backbone)
            pred_hokr = A.predict_corrector(corrector, case, q)
            pred_strong = A.predict_strong(strong, case)
            high = y[miss] > HIGH_THRESHOLD
            row = {'region': rec['region'], 'date': rec['date'], 'donor': rec['donor'],
                   'seed': seed, 'n_query': int(miss.sum()),
                   'n_high': int(high.sum()),
                   'coverage': float(case['valid'].mean()),
                   'hokr': float(np.abs(pred_hokr[miss] - y[miss]).mean()),
                   'strong': float(np.abs(pred_strong[miss] - y[miss]).mean()),
                   'high_hokr': float(np.abs(pred_hokr[miss][high] - y[miss][high]).mean())
                   if high.any() else None,
                   'high_strong': float(np.abs(pred_strong[miss][high] - y[miss][high]).mean())
                   if high.any() else None}
            rows.append(row)
            if (i + 1) % 100 == 0:
                print(json.dumps({'seed': seed, 'done': i + 1, 'total': len(records)}), flush=True)

    out = P / f'ROWS_2026_AUTHOR_s{"-".join(str(s) for s in seeds)}.json'
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    print(json.dumps({'rows': len(rows), 'out': out.name}))


if __name__ == '__main__':
    main()
