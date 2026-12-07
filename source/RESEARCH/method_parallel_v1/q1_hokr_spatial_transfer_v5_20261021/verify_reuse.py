"""Compare new indexed reader to already archived grids; no model/scoring."""
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
import build_cache as B

HERE = Path(__file__).resolve().parent
CACHE = B.ROOT/'RESEARCH/data/q1_spatial_transfer_v2/nw_ganning'
# Fixed before execution: four years plus three original development domains.
CASES = [('nw_ganning', d) for d in ('2022-01-15', '2023-01-15', '2024-01-15', '2025-01-15')]
CASES += [(r, '2024-01-01') for r in ('ncp', 'yrd', 'scb')]


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def verify_manifest():
    m = json.loads((CACHE/'manifest.json').read_text())
    for name, digest in m['hashes'].items():
        if sha(CACHE/name) != digest:
            raise RuntimeError('cache artifact changed: ' + name)
    return sha(CACHE/'manifest.json')


def main():
    digest = verify_manifest()
    old = B.ROOT/'RESEARCH/method_parallel_v1/q1_hokr_spatial_transfer_v4_20261021/build_cache.py'
    if sha(old) != (HERE/'SOURCE_V4.sha256').read_text().split()[0]:
        raise RuntimeError('v4 source changed during repair')
    rows = []
    for region_key, iso in CASES:
        key = iso.replace('-', '')
        if not B.guard(key):
            raise RuntimeError('fixed sample is protected')
        region = B.region_of(region_key)
        _, _, lat_edges, lon_edges = B._grid(region, .05)
        with zipfile.ZipFile(B.ROOT/f'China_mainland_{iso[:4]}_IQR_filtered.zip') as archive:
            names = [n for n in archive.namelist() if n.endswith(f'tropomi_no2_{key}_IQR_grid.nc')]
            if len(names) != 1:
                raise RuntimeError('missing/ambiguous date')
            field, count, qa, cloud, _ = B.build_day(archive, names[0], region, lat_edges, lon_edges)
        root = CACHE if region_key == 'nw_ganning' else B.ROOT/'RESEARCH/data/q1_multiregion_point_v1'/region_key
        date_path = root/'dates.npy' if (root/'dates.npy').exists() else root.parent/'dates.npy'
        dates = np.load(date_path, allow_pickle=False)
        positions = np.flatnonzero(dates == np.datetime64(iso))
        if len(positions) != 1:
            raise RuntimeError('ambiguous date index')
        checks = {}
        for name, new in zip(('field_linear', 'count', 'qa', 'cloud'), (field, count, qa, cloud)):
            old_grid = np.load(root/f'{name}.npy', mmap_mode='r', allow_pickle=False)[int(positions[0])]
            equal = bool(np.array_equal(old_grid, new, equal_nan=True))
            checks[name] = equal
            if not equal:
                raise RuntimeError(f'grid mismatch {region_key}/{iso}/{name}')
        rows.append({'region': region_key, 'date': iso, 'equal': checks})
        print(region_key, iso, 'ALL FOUR GRIDS IDENTICAL', flush=True)
    if verify_manifest() != digest:
        raise RuntimeError('cache manifest changed during verification')
    out = {'pass': True, 'samples': rows, 'cache_manifest_sha256': digest,
           'cache_modified': False, 'new_region_scored': False,
           'scope': 'reader repair equivalence; full model-input/prediction acceptance still pending',
           'builder_sha256': sha(HERE/'build_cache.py')}
    (HERE/'CACHE_REUSE_ACCEPTANCE.json').write_text(json.dumps(out, ensure_ascii=False, indent=2)+'\n')
    print('CACHE REUSE PASS', digest, flush=True)


if __name__ == '__main__':
    main()
