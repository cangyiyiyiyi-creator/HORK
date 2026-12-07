"""Grid 2026 scatter archives to 0.05 deg and evaluate the frozen climate-prior arms.

Step 1 (grid): bin every available iqr_2026/*.nc onto the same 0.05 deg grid as
the training dataset, using the identical histogram2d aggregation.
Step 2 (eval): build 2026 cases, apply the frozen climatology fitted on 2022-2023,
and score backbone vs climate_hidden.

CAMS NRT has no NO2 band before 2022, so the CAMS-prior workflow cannot be
evaluated on 2026 either; the climate-prior arms share the architecture and are
the frozen substitutes defined in the manuscript.

Writes only inside this directory and RESEARCH/data/q1_multiregion_point_2026.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from netCDF4 import Dataset

P = Path(__file__).resolve().parent
ROOT = next(x for x in P.parents if (x / 'research_v3').is_dir())
R3 = ROOT / 'RESEARCH/method_parallel_v1/q1_r3_hokr_v1_20261020'
FORMAL = ROOT / 'RESEARCH/method_parallel_v1/q1_three_methods_formal_v1_20261019'
sys.path.insert(0, str(R3))
sys.path.insert(0, str(FORMAL))
import adapter_r3 as A  # noqa: E402
import common as fc  # noqa: E402
import data as D  # noqa: E402
from case_builder import build_case  # noqa: E402
from research_v2.multiyear_method import fit_harmonic_climatology  # noqa: E402
from research_v2.train_multiyear_fusion import donor_dates  # noqa: E402
from research_v3.protocol import REGIONS  # noqa: E402

ARRAYS = ('field_linear', 'count', 'qa', 'cloud')
GRID = ROOT / 'RESEARCH/data/q1_multiregion_point_2026_author'
SOURCE = P / 'author_iqr_2026'
YEAR = 2026
RESOLUTION = 0.05
QA_MIN = 0.75  # the archived 2021-2025 grids keep qa >= 0.75 only
VARIABLES = ARRAYS


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def grid_edges(region):
    lat_edges = np.arange(region.lat_min, region.lat_max + RESOLUTION / 2, RESOLUTION)
    lon_edges = np.arange(region.lon_min, region.lon_max + RESOLUTION / 2, RESOLUTION)
    lat = ((lat_edges[:-1] + lat_edges[1:]) / 2).astype(np.float32)
    lon = ((lon_edges[:-1] + lon_edges[1:]) / 2).astype(np.float32)
    return lat, lon, lat_edges, lon_edges


def mean_grid(y, x, value, good, lat_edges, lon_edges):
    number = np.histogram2d(y[good], x[good], bins=(lat_edges, lon_edges))[0]
    total = np.histogram2d(y[good], x[good], bins=(lat_edges, lon_edges), weights=value[good])[0]
    mean = np.full(number.shape, np.nan, dtype=np.float32)
    np.divide(total, number, out=mean, where=number > 0)
    return mean, number


def build_dataset():
    dates = np.arange(np.datetime64(f'{YEAR}-01-01'), np.datetime64(f'{YEAR + 1}-01-01'))
    if GRID.exists():
        existing = np.load(GRID / 'dates.npy')
        assert np.array_equal(existing, dates), 'date axis mismatch'
    else:
        GRID.mkdir(parents=True)
        np.save(GRID / 'dates.npy', dates.astype('datetime64[D]'))
        for key in REGIONS:
            region = REGIONS[key]
            folder = GRID / key
            folder.mkdir()
            lat, lon, _, _ = grid_edges(region)
            np.save(folder / 'lat.npy', lat)
            np.save(folder / 'lon.npy', lon)
            shape = (len(dates), len(lat), len(lon))
            for name, dtype in (('field_linear', np.float32), ('count', np.uint16),
                                ('qa', np.float32), ('cloud', np.float32)):
                arr = np.lib.format.open_memmap(folder / f'{name}.npy', 'w+', dtype, shape)
                arr.fill(0 if name == 'count' else np.nan)
                arr.flush()
            (folder / 'metadata.json').write_text(json.dumps({
                'region': region.__dict__, 'resolution_degrees': RESOLUTION,
                'grid_shape': [len(lat), len(lon)], 'days': len(dates),
                'source_geometry': 'filtered point centres',
                'aggregation': 'point-centre arithmetic binning',
                'footprint_warning': 'Not area-weighted L2 footprint oversampling.',
                'units': '1e15 molecules/cm2',
                'cloud_note': 'cloud_fraction absent from reduced L2; stored as 0 and unused by any model',
            }, indent=2, ensure_ascii=False))
    index = {str(d): i for i, d in enumerate(dates)}
    arrays = {key: {name: np.lib.format.open_memmap(GRID / key / f'{name}.npy', 'r+')
                    for name in VARIABLES} for key in REGIONS}
    edges = {key: grid_edges(REGIONS[key])[2:] for key in REGIONS}
    filled, skipped, missing = 0, 0, []
    for path in sorted(SOURCE.glob('tropomi_no2_*.nc')):
        key = path.stem.split('_')[2]
        date = f'{key[:4]}-{key[4:6]}-{key[6:8]}'
        if date not in index:
            continue
        row = index[date]
        if int(arrays['ncp']['count'][row].sum()) > 0:
            skipped += 1
            continue
        with Dataset(path) as ds:
            y = np.asarray(ds.variables['lat'][:], float)
            x = np.asarray(ds.variables['lon'][:], float)
            no2 = np.asarray(ds.variables['no2_total_column'][:], float) * 6.02214e4
            qa = np.asarray(ds.variables['qa_value'][:], float)
            cloud = np.asarray(ds.variables['cloud'][:], float)
        for region_key, region in REGIONS.items():
            arr = arrays[region_key]
            lat_edges, lon_edges = edges[region_key]
            arr['field_linear'][row].fill(np.nan)
            arr['qa'][row].fill(np.nan)
            arr['cloud'][row].fill(np.nan)
            arr['count'][row].fill(0)
            inside = (np.isfinite(y) & np.isfinite(x) & np.isfinite(no2)
                      & (y >= region.lat_min) & (y <= region.lat_max)
                      & (x >= region.lon_min) & (x <= region.lon_max)
                      & np.isfinite(qa) & (qa >= QA_MIN))
            values, number = mean_grid(y, x, no2, inside, lat_edges, lon_edges)
            arr['field_linear'][row] = values
            arr['count'][row] = np.minimum(number, np.iinfo(np.uint16).max).astype(np.uint16)
            qa_values, _ = mean_grid(y, x, qa, inside & np.isfinite(qa), lat_edges, lon_edges)
            cloud_values, _ = mean_grid(y, x, cloud, inside & np.isfinite(cloud), lat_edges, lon_edges)
            arr['qa'][row] = qa_values
            arr['cloud'][row] = cloud_values
        filled += 1
    for arr in arrays.values():
        for array in arr.values():
            array.flush()
    available = int((arrays['ncp']['count'].sum(axis=(1, 2)) > 0).sum())
    report = {'source_files': len(list(SOURCE.glob('*.nc'))), 'filled_now': filled,
              'already_filled': skipped, 'days_with_data_ncp': available,
              'grid': str(GRID.relative_to(ROOT))}
    report['source'] = 'author China_mainland_2026_IQR_filtered (Jan-Jun 2026, point observations)'
    report['grid_note'] = ('Author point product; QA>=0.75 and region bbox applied here; '
                           'not our reconstructed 2026 scatter.')
    (P / 'GRID_STATUS_AUTHOR.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False))


class Region2026:
    """2026 region with climatology fitted on 2022-2023 only."""

    def __init__(self, key):
        self.region = key
        self.dates = np.load(GRID / 'dates.npy').astype('datetime64[D]')
        folder = GRID / key
        self.arrays = {name: np.array(np.load(folder / f'{name}.npy', mmap_mode='r'), copy=True)
                       for name in VARIABLES}
        self.lat = np.load(folder / 'lat.npy')
        self.lon = np.load(folder / 'lon.npy')
        self.index = {str(d): i for i, d in enumerate(self.dates)}
        protected = fc.locked_dates.protected_dates()
        self.is_protected = np.array(
            [fc.locked_dates.normalize_date(str(d)) in protected for d in self.dates])
        for name, array in self.arrays.items():
            array[self.is_protected] = 0 if name == 'count' else np.nan
        self.climate = _reference_climatology(key).predict(self.dates)
        base = json.loads((D.BASE_CACHE / 'manifest.json').read_text())
        self.beta = np.asarray(base['regions'][key]['bridge_beta'], float)
        self.climate_beta = np.asarray(base['regions'][key]['climate_bridge_beta'], float)


_CLIMATOLOGY = {}


def _reference_climatology(key):
    """Harmonic climatology fitted on 2022-2023 from the frozen 2021-2025 archive."""
    if key not in _CLIMATOLOGY:
        ref = A.Region(key)
        _CLIMATOLOGY[key] = fit_harmonic_climatology(
            ref.arrays['field_linear'], ref.dates, ref.train, ref.arrays['count'])
    return _CLIMATOLOGY[key]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['grid', 'eval'], default='grid')
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    if args.stage == 'grid':
        build_dataset()
        return
    raise SystemExit('eval stage is implemented in run_eval_2026.py')


if __name__ == '__main__':
    main()
