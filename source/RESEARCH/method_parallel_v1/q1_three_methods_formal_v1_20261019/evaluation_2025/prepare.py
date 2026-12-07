import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

from common_2025 import (
    BASE_2025, BASE_CACHE_2025, CORRECTOR_ARMS, HERE, KERNEL_2025,
    KERNEL_FREEZE_2025, REGIONS, SEED_2025, SEEDS, features, freeze_sources_2025,
    kernel_features, sha, teacher_extract, verify_selected, verify_sources_2025, write,
)
import common as fc
from research_v2.multiyear_method import fit_harmonic_climatology, make_multiyear_case
from research_v2.train_multiyear_fusion import donor_dates

LAT = np.round(np.arange(40.8, 27.1, -.4), 1)
LON = np.round(np.arange(101.2, 122.9, .4), 1)
DATA = fc.DATA
CAMS = fc.CAMS


def read_cams(date, lat, lon):
    date = str(date)
    p = CAMS / 'daily' / date[:4] / date[5:7] / (date + '.npy')
    meta = json.loads(p.with_suffix('.json').read_text())
    expected = str(np.datetime64(date) - np.timedelta64(1, 'D')) + 'T12:00:00Z'
    if meta['init_utc'] != expected or meta['valid_utc'] != date + 'T06:00:00Z' or \
            meta['lead_hours'] != 18:
        raise RuntimeError('CAMS time mismatch')
    if sha(p) != meta['sha256']:
        raise RuntimeError('CAMS hash mismatch')
    a = np.load(p, allow_pickle=False)
    if a.dtype.names:
        if a.dtype.names != ('total_column_nitrogen_dioxide_surface',):
            raise ValueError('band')
        a = a[a.dtype.names[0]]
    if a.shape != (35, 55) or not np.isfinite(a).all() or not (a > 0).all():
        raise ValueError('CAMS values')
    yy, xx = np.meshgrid(np.asarray(lat, dtype=np.float64),
                         np.asarray(lon, dtype=np.float64), indexing='ij')
    if yy.min() < 27 or yy.max() > 41 or xx.min() < 101 or xx.max() > 123:
        raise ValueError('outside CAMS footprints')
    edge = (yy < LAT.min()) | (yy > LAT.max()) | (xx < LON.min()) | (xx > LON.max())
    points = np.stack((np.clip(yy, LAT.min(), LAT.max()),
                       np.clip(xx, LON.min(), LON.max())), -1)
    grid = RegularGridInterpolator(
        (LAT[::-1], LON), np.log10(np.asarray(a, float))[::-1],
        bounds_error=True)(points)
    return grid.astype('float32'), int(edge.sum()), meta['sha256']


def innovation_features(prior, xs):
    keep = np.asarray(xs[1] > .5)
    observed = np.asarray(xs[0], dtype=np.float64)
    support = gaussian_filter(keep.astype(float), 4, mode='constant', cval=0)
    innovation = np.where(keep, observed - prior, 0.)
    correction = gaussian_filter(innovation, 4, mode='constant', cval=0) / (support + .02)
    return np.stack((prior, prior + correction, support)).astype('float32')


def build_base():
    verify_sources_2025()
    verify_selected()
    BASE_2025.mkdir(parents=True, exist_ok=True)
    if BASE_CACHE_2025.exists():
        m = json.loads(BASE_CACHE_2025.read_text())
        if m.get('case_list_frozen') and m.get('no_training'):
            return m
        raise RuntimeError('2025 base manifest exists but is not frozen')
    if list(BASE_2025.glob('*.npz')):
        raise RuntimeError('partial 2025 base cache; preserve and diagnose')

    all_dates = np.load(DATA / 'dates.npy', allow_pickle=False).astype('datetime64[D]')
    years = all_dates.astype('datetime64[Y]').astype(int) + 1970
    protected = fc.locked_dates.protected_dates()
    is_protected = np.array([fc.locked_dates.normalize_date(str(d)) in protected
                             for d in all_dates])
    base = json.loads((fc.BASE_CACHE / 'manifest.json').read_text())
    records = []
    regions = {}
    source = {}
    for region in REGIONS:
        folder = DATA / region
        arrays = {k: np.array(np.load(folder / (k + '.npy'), mmap_mode='r'), copy=True)
                  for k in ('field_linear', 'count', 'qa', 'cloud')}
        for key, a in arrays.items():
            a[is_protected] = 0 if key == 'count' else np.nan
        lat = np.load(folder / 'lat.npy')
        lon = np.load(folder / 'lon.npy')
        train = np.isin(years, [2022, 2023]) & ~is_protected
        climate = fit_harmonic_climatology(
            arrays['field_linear'], all_dates, train, arrays['count']).predict(all_dates)
        beta = np.asarray(base['regions'][region]['bridge_beta'], float)
        climate_beta = np.asarray(base['regions'][region]['climate_bridge_beta'], float)
        coverage = (np.isfinite(arrays['field_linear']) &
                    (arrays['field_linear'] > 0)).mean((1, 2))
        n = 0
        for day in np.flatnonzero((years == 2025) & (coverage >= .08) & ~is_protected):
            month = int(str(all_dates[day])[5:7])
            for donor in donor_dates(all_dates, coverage, 2025, month, 1):
                try:
                    fc.locked_dates.assert_not_protected(
                        [str(all_dates[day]), str(all_dates[donor])],
                        context='2025 case')
                except PermissionError:
                    continue
                if day == donor:
                    continue
                case = make_multiyear_case(
                    *(arrays[k] for k in ('field_linear', 'count', 'qa', 'cloud')),
                    all_dates, lat, lon, climate, day, donor, 'eval2025')
                if case is None:
                    continue
                cams, edge, cams_sha = read_cams(all_dates[day], lat, lon)
                prior = (beta[0] + beta[1] * (cams + 5) + beta[2] * climate[day]).astype('float32')
                extra = innovation_features(prior, case['xs'].numpy())
                climate_prior = (climate_beta[0] + climate_beta[1] * climate[day]).astype('float32')
                extra_climate = innovation_features(climate_prior, case['xs'].numpy())
                name = f'eval2025_{region}_{str(all_dates[day])}_{str(all_dates[donor])}.npz'
                p = BASE_2025 / name
                np.savez(p, **{k: case[k].numpy() for k in ('xs', 'xt', 'xc', 'y', 'miss')},
                         extra=extra, extra_climate=extra_climate)
                records.append({
                    'file': name, 'sha256': sha(p), 'region': region,
                    'date': str(all_dates[day]), 'donor': str(all_dates[donor]),
                    'split': 'eval2025', 'edge_pixels': edge, 'cams_sha256': cams_sha})
                n += 1
                if n % 100 == 0:
                    print(json.dumps({'2025_base': region, 'cases': n}), flush=True)
        regions[region] = {
            'bridge_beta': beta.tolist(),
            'climate_bridge_beta': climate_beta.tolist(),
            'cases': n,
            'coverage_threshold': .08,
            'target_year': 2025,
        }
        for key in ('field_linear', 'count', 'qa', 'cloud', 'lat', 'lon'):
            p = folder / (key + '.npy')
            source[str(p.relative_to(fc.ROOT))] = sha(p)
        print(json.dumps({'prepared_2025_region': region, 'cases': n}), flush=True)
        del arrays, climate
        gc.collect()
    manifest = {
        'records': records,
        'regions': regions,
        'year': 2025,
        'coverage_threshold': .08,
        'case_list_frozen': True,
        'no_training': True,
        '2025_only': True,
        'training_years': [2022, 2023],
        'source_base_cache_sha256': sha(fc.BASE_CACHE / 'manifest.json'),
        'dates_sha256': sha(DATA / 'dates.npy'),
        'satellite_hashes': source,
        'protected_date_masking': True,
        'donor_protocol': 'one fixed donor per region/month, identical to 2022/23 train and 2024 dev',
    }
    write(BASE_CACHE_2025, manifest)
    value = {str(BASE_CACHE_2025.relative_to(HERE)): sha(BASE_CACHE_2025)}
    value.update({str((BASE_2025 / r['file']).relative_to(HERE)): r['sha256']
                  for r in records})
    write(HERE / 'INPUT_FREEZE_2025_BASE.json', value)
    print(json.dumps({'2025_base_cases': len(records)}), flush=True)
    return manifest


def build_seed(seed):
    verify_sources_2025()
    verify_selected()
    base = json.loads(BASE_CACHE_2025.read_text())
    out = SEED_2025[seed]
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'manifest.json'
    backbone = fc.run_dir('backbone', seed)
    teacher_sha = sha(backbone / 'selected.pt')
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text())
        if m['teacher_sha256'] != teacher_sha:
            raise RuntimeError('2025 seed cache belongs to another backbone')
        return m
    if list(out.glob('*.npz')):
        raise RuntimeError('partial 2025 seed cache; preserve and diagnose')

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    device = torch.device('cuda')
    from models import Reconstruction
    model = Reconstruction('unet')
    model.load_state_dict(torch.load(backbone / 'selected.pt', map_location='cpu',
                                     weights_only=True))
    model = model.to(device).eval()
    train_manifest = json.loads((fc.seed_cache(seed) / 'manifest.json').read_text())
    records = []
    for index, row in enumerate(base['records']):
        source = BASE_2025 / row['file']
        if sha(source) != row['sha256']:
            raise RuntimeError('2025 base case changed')
        with np.load(source, allow_pickle=False) as z:
            z = {k: z[k].copy() for k in
                 ('xs', 'xt', 'xc', 'extra', 'extra_climate', 'y', 'miss')}
        p0, raw, latent = teacher_extract(model, z, device)
        f, cp = features(z['xs'], z['xt'], z['xc'], z['extra'], z['extra_climate'], p0, raw)
        p = out / row['file']
        np.savez(p, features=f, climate_pair=cp, p0=p0[None], latent=latent,
                 y=z['y'], miss=z['miss'], keep=(z['xs'][1:2] > .5),
                 observed=z['xs'][0:1])
        records.append({
            'region': row['region'], 'date': row['date'], 'donor': row['donor'],
            'split': 'eval2025', 'file': row['file'], 'sha256': sha(p)})
        if (index + 1) % 100 == 0:
            print(json.dumps({'2025_seed': seed, 'cases': index + 1,
                              'total': len(base['records'])}), flush=True)
    m = {
        'records': records,
        'statistics': train_manifest['statistics'],
        'latent_statistics': train_manifest['latent_statistics'],
        'normalization_from_train': True,
        'teacher_sha256': teacher_sha,
        'base_2025_manifest_sha256': sha(BASE_CACHE_2025),
        'source_seed_cache_sha256': sha(fc.seed_cache(seed) / 'manifest.json'),
        'no_training': True,
        '2025_only': True,
        'seed': seed,
    }
    write(manifest_path, m)
    print(json.dumps({'2025_seed_cases': seed, 'cases': len(records)}), flush=True)
    return m


def build_kernel():
    verify_sources_2025()
    verify_selected()
    base = json.loads(BASE_CACHE_2025.read_text())
    KERNEL_2025.mkdir(parents=True, exist_ok=True)
    if KERNEL_FREEZE_2025.exists():
        return json.loads(KERNEL_FREEZE_2025.read_text())
    if list(KERNEL_2025.glob('*.npz')):
        raise RuntimeError('partial 2025 kernel cache; preserve and diagnose')
    files = {}
    source = {}
    for region in REGIONS:
        lat = np.load(DATA / region / 'lat.npy')
        lon = np.load(DATA / region / 'lon.npy')
        for key in ('lat', 'lon'):
            p = DATA / region / (key + '.npy')
            source[str(p.relative_to(fc.ROOT))] = sha(p)
        rows = [r for r in base['records'] if r['region'] == region]
        for index, row in enumerate(rows):
            p = BASE_2025 / row['file']
            if sha(p) != row['sha256']:
                raise RuntimeError('2025 base case changed')
            with np.load(p, allow_pickle=False) as z:
                xt = z['xt'].copy()
                xc = z['xc'].copy()
                prior = z['extra'][0:1].copy()
                climate = z['extra_climate'][0:1].copy()
            inputs = kernel_features(xt, xc[0], xc[3:5], lat, lon)
            q = KERNEL_2025 / row['file']
            np.savez(q, kernel_base=inputs, prior_cams=prior, prior_climate=climate)
            files[q.name] = sha(q)
            if (index + 1) % 100 == 0:
                print(json.dumps({'2025_kernel': region, 'cases': index + 1}), flush=True)
    value = {
        'files': files,
        'sources': source,
        'no_training': True,
        '2025_only': True,
        'current_value_free_kernel_design': True,
        'base_2025_manifest_sha256': sha(BASE_CACHE_2025),
    }
    write(KERNEL_FREEZE_2025, value)
    print(json.dumps({'2025_kernel_cases': len(files)}), flush=True)
    return value


def freeze_cases():
    verify_sources_2025()
    verify_selected()
    base = json.loads(BASE_CACHE_2025.read_text())
    seeds = {str(seed): sha(SEED_2025[seed] / 'manifest.json') for seed in SEEDS}
    kernel = sha(KERNEL_FREEZE_2025)
    value = {
        'base_manifest_sha256': sha(BASE_CACHE_2025),
        'seed_manifest_sha256': seeds,
        'kernel_freeze_sha256': kernel,
        'case_count': len(base['records']),
        'regions': {r: len([x for x in base['records'] if x['region'] == r])
                    for r in REGIONS},
        'date_min': min(x['date'] for x in base['records']),
        'date_max': max(x['date'] for x in base['records']),
        'source_freeze_2025_sha256': sha(HERE / 'FREEZE_2025_SOURCE.json'),
        'prepared_after_selected_freeze': True,
        'case_list_frozen': True,
        'no_training': True,
        '2025_only': True,
    }
    destination = HERE / 'FREEZE_2025_CASES.json'
    if destination.exists():
        old = json.loads(destination.read_text())
        if old != value:
            raise RuntimeError('2025 case freeze changed')
    else:
        write(destination, value)
    print(json.dumps(value), flush=True)
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', default='all',
                        choices=('all', 'source-freeze', 'base', 'seeds', 'kernel', 'freeze'))
    args = parser.parse_args()
    if args.stage == 'source-freeze':
        freeze_sources_2025()
    else:
        if args.stage in ('all',):
            freeze_sources_2025()
            build_base()
            for seed in SEEDS:
                build_seed(seed)
            build_kernel()
            freeze_cases()
        elif args.stage == 'base':
            build_base()
        elif args.stage == 'seeds':
            for seed in SEEDS:
                build_seed(seed)
        elif args.stage == 'kernel':
            build_kernel()
        elif args.stage == 'freeze':
            freeze_cases()
