"""v5 cache builder: continuous calendar axis, guard-before-read, faithful counts.

Fixes the three v3 defects reported in REVIEW_V3_FOLLOWUP.md

  1. rows cover the full calendar (2021-01-01 .. 2025-12-31, 1826 days) and
     `dates.npy` is written, so `day - N` row slicing keeps its real date
     distance.  Missing-source and protected days occupy a calendar row but stay
     empty (NaN / count 0).
  2. the real date guard runs BEFORE the member is opened; a refused day never
     opens the archive and never reads a value.  On legal days only coordinates
     are read first, the candidate & non-protected index is computed, and NO2/QA/
     cloud are read at those indices only.
  3. counts keep the canonical uint16 saturation (min to 65535 before the cast),
     and validity is reported twice: cells with any value and cells that are
     actually scorable (finite & positive).

Refuses to overwrite a directory that already holds a completion manifest.
"""
import argparse
import hashlib
import json
import re
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

ROOT = Path('/home/hfuu/桌面/大气')
FORMAL = ROOT / 'RESEARCH/method_parallel_v1/q1_three_methods_formal_v1_20261019'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(FORMAL))

from research_v3.prepare_multiregion import _array, _grid, _mean_grid  # noqa: E402
from common import locked_dates  # noqa: E402

UNIT = 6.02214e4
PROTECTED = {'fenwei': (33.5, 36.5, 106.5, 111.5), 'prd': (21.0, 25.0, 109.0, 116.0)}
DEV = {'ncp': (34.0, 41.0, 112.0, 120.0), 'yrd': (27.0, 34.0, 115.0, 123.0),
       'scb': (27.0, 33.0, 101.5, 108.5)}
NEW = {'nw_ganning': (36.5, 41.0, 101.0, 111.5)}
CALENDAR = (np.datetime64('2021-01-01'), np.datetime64('2025-12-31'))
REAL_READS = {'coords': 0, 'values': 0}


@dataclass
class RegionCfg:
    key: str
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    name: str = ''
    role: str = 'spatial_transfer_candidate'
    lat_strict: bool = False


def region_of(key):
    if key in NEW:
        return RegionCfg(key, *NEW[key], name='Gansu-Ningxia upper reach', lat_strict=True)
    if key in DEV:
        return RegionCfg(key, *DEV[key], name=key.upper(), role='development')
    raise KeyError(key)


def protected_mask(y, x):
    out = np.zeros(y.shape, bool)
    for (y0, y1, x0, x1) in PROTECTED.values():
        out |= (y >= y0) & (y <= y1) & (x >= x0) & (x <= x1)
    return out


def guard(key):
    try:
        locked_dates.assert_not_protected([key, key], context='v5 cache build')
        return True
    except PermissionError:
        return False


def read_coords(archive, member):
    REAL_READS['coords'] += 1
    with Dataset('mem.nc', memory=archive.read(member)) as ds:
        return _array(ds, 'lat'), _array(ds, 'lon')


def _index_array(index):
    index = np.asarray(index)
    if index.ndim != 1 or index.dtype.kind not in 'iu':
        raise ValueError('point index must be a one-dimensional integer array')
    if np.any(index < 0):
        raise ValueError('negative point indices are not allowed')
    return index


def _array_at(dataset, name, index):
    variable = dataset[name]
    if variable.ndim != 1:
        raise ValueError(f'{name}: expected one-dimensional point variable')
    if index.size and np.any(index >= variable.shape[0]):
        raise IndexError(f'{name}: point index outside variable')
    # Index the NetCDF variable BEFORE materialising and converting its values.
    # Keep the original _array mask-fill and float64 conversion semantics.
    selected = variable[index]
    return np.asarray(np.ma.filled(selected, np.nan), dtype=np.float64)


def read_values_at(archive, member, index):
    index = _index_array(index)
    if index.size == 0:
        return tuple(np.empty(0, dtype=np.float64) for _ in range(3))
    REAL_READS['values'] += 1
    with Dataset('mem.nc', memory=archive.read(member)) as ds:
        no2 = _array_at(ds, 'no2_total_column', index) * UNIT
        qa = _array_at(ds, 'qa_value', index)
        cloud = _array_at(ds, 'cloud', index)
    return no2, qa, cloud


def build_day(archive, member, region, lat_edges, lon_edges):
    y, x = read_coords(archive, member)
    coord_ok = np.isfinite(y) & np.isfinite(x)
    if region.lat_strict:
        in_box = coord_ok & (y > region.lat_min) & (y <= region.lat_max) & \
            (x >= region.lon_min) & (x <= region.lon_max)
    else:
        in_box = coord_ok & (y >= region.lat_min) & (y <= region.lat_max) & \
            (x >= region.lon_min) & (x <= region.lon_max)
    in_prot = in_box & protected_mask(y, x)
    keep = in_box & ~in_prot
    idx = np.flatnonzero(keep)
    stats = dict(points_total=int(coord_ok.sum()), points_in_box=int(in_box.sum()),
                 points_in_protected=int(in_prot.sum()), points_used=int(idx.size))
    shape2 = (len(lat_edges) - 1, len(lon_edges) - 1)
    nan = np.full(shape2, np.nan, np.float32)
    if idx.size == 0:
        stats.update(points_finite_no2=0, cells_with_data=0, cells_scorable=0,
                     cells_total=int(nan.size), valid_fraction=0.0, scorable_fraction=0.0)
        return nan, np.zeros(shape2, np.uint16), nan.copy(), nan.copy(), stats
    no2, qa, cloud = read_values_at(archive, member, idx)
    good = np.isfinite(no2)
    yk, xk = y[idx], x[idx]
    field, number = _mean_grid(yk, xk, no2, good, lat_edges, lon_edges)
    qa_field, _ = _mean_grid(yk, xk, qa, good & np.isfinite(qa), lat_edges, lon_edges)
    cl_field, _ = _mean_grid(yk, xk, cloud, good & np.isfinite(cloud), lat_edges, lon_edges)
    sat = np.minimum(number, np.iinfo(np.uint16).max).astype(np.uint16)
    with_data = int((number > 0).sum())
    scorable = int((np.isfinite(field) & (field > 0)).sum())
    stats.update(points_finite_no2=int(good.sum()), cells_with_data=with_data,
                 cells_scorable=scorable, cells_total=int(field.size),
                 valid_fraction=round(with_data / field.size, 4),
                 scorable_fraction=round(scorable / field.size, 4))
    return field, sat, qa_field, cl_field, stats


def status_of(stats, allowed):
    if not allowed:
        return 'protected'
    if stats['points_used'] == 0:
        return 'missing_source_or_empty' if stats['points_total'] == 0 else 'zero_obs'
    if stats['cells_with_data'] == 0:
        return 'zero_obs'
    if stats['valid_fraction'] < 0.05:
        return 'partial'
    return 'ok'


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--region', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--resolution', type=float, default=0.05)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    region = region_of(args.region)
    out = Path(args.out) / region.key
    if (out / 'manifest.json').exists() and not args.force:
        raise SystemExit(f'{out} already complete; use --force with a new directory')
    out.mkdir(parents=True, exist_ok=True)

    dates = np.arange(CALENDAR[0], CALENDAR[1] + np.timedelta64(1, 'D'), dtype='datetime64[D]')
    np.save(Path(args.out) / 'dates.npy', dates)
    np.save(out / 'dates.npy', dates)
    lat, lon, lat_edges, lon_edges = _grid(region, args.resolution)
    shape = (len(dates), len(lat), len(lon))
    arrs = {n: np.lib.format.open_memmap(out / f'{n}.npy', 'w+',
                                        np.uint16 if n == 'count' else np.float32, shape)
            for n in ('field_linear', 'count', 'qa', 'cloud')}
    np.save(out / 'lat.npy', lat); np.save(out / 'lon.npy', lon)

    members = {}
    for year in sorted({int(str(d)[:4]) for d in dates}):
        z = ROOT / f'China_mainland_{year}_IQR_filtered.zip'
        found = {}
        if z.exists():
            with zipfile.ZipFile(z) as a:
                for n in a.namelist():
                    m = re.search(r'tropomi_no2_(\d{8})_IQR_grid\.nc$', n)
                    if m and m.group(1)[:4] == str(year):
                        found[m.group(1)] = n
        members[year] = found
        print(f'{year}: {len(found)} members', flush=True)

    shape2 = (len(lat), len(lon))
    blank = np.full(shape2, np.nan, np.float32)
    zero_count = np.zeros(shape2, np.uint16)
    records, started = [], time.monotonic()
    for i, d in enumerate(dates):
        key = str(d).replace('-', '')
        allowed = guard(key)               # guard runs before any archive access
        member = members.get(int(key[:4]), {}).get(key) if allowed else None
        stats = dict(points_total=0, points_in_box=0, points_in_protected=0, points_used=0,
                     points_finite_no2=0, cells_with_data=0, cells_scorable=0,
                     cells_total=int(np.prod(shape2)), valid_fraction=0.0, scorable_fraction=0.0)
        if allowed and member is not None:
            z = ROOT / f'China_mainland_{key[:4]}_IQR_filtered.zip'
            with zipfile.ZipFile(z) as archive:
                field, count, qa, cl, stats = build_day(archive, member, region, lat_edges, lon_edges)
            status = status_of(stats, True)
        else:
            field = qa = cl = blank
            count = zero_count
            status = 'protected' if not allowed else 'missing_source'
        if status in ('protected', 'zero_obs', 'missing_source'):
            field = qa = cl = blank
            count = zero_count
        arrs['field_linear'][i] = field
        arrs['count'][i] = count
        arrs['qa'][i] = qa
        arrs['cloud'][i] = cl
        records.append(dict(date=key, status=status, **stats))
        if (i + 1) % 200 == 0:
            for a in arrs.values():
                a.flush()
            print(f'{i + 1}/{len(dates)} elapsed={time.monotonic() - started:.0f}s', flush=True)
    for a in arrs.values():
        a.flush()

    summary = {}
    for r in records:
        summary[r['status']] = summary.get(r['status'], 0) + 1
    (out / 'daily_stats.json').write_text(json.dumps(records, indent=1, ensure_ascii=False))
    (out / 'metadata.json').write_text(json.dumps(dict(
        region=region.__dict__, resolution_degrees=args.resolution,
        grid_shape=[len(lat), len(lon)], days=len(dates),
        calendar=[str(dates[0]), str(dates[-1])], has_dates_axis=True,
        source_geometry='filtered point centres', aggregation='point-centre arithmetic binning',
        units='1e15 molecules/cm2',
        protection='date guard before archive access; spatial mask before value read',
        lat_strict=region.lat_strict, status_counts=summary), indent=2, ensure_ascii=False))
    hashes = {p.name: sha256(p) for p in out.iterdir() if p.is_file() and p.name != 'manifest.json'}
    (out / 'manifest.json').write_text(json.dumps(dict(
        region=region.key, days=len(dates), status_counts=summary,
        value_reads=REAL_READS, hashes=hashes), indent=1))
    print('status summary', summary, 'reads', REAL_READS)


if __name__ == '__main__':
    main()
