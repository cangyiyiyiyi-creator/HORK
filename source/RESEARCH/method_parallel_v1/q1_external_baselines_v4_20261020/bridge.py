import hashlib
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FORMAL = HERE.parent / 'q1_three_methods_formal_v1_20261019'
sys.path.insert(0, str(FORMAL))
sys.path.insert(0, str(ROOT))
import common as fc
from data import StrongCases, macro
from research_v2.train_multiyear_fusion import sample_patch

ARMS = ('varnet_bilin_no2', 'oi_cams', 'oi_backbone')
OUT = ROOT / 'RESEARCH/runs/q1_external_baselines_v4_20261020'
# Only four unchanged OI runs may be imported; every VarNet seed is new.
IMPORTED_SOURCE_SHA = '8537bf68572237548d11124f3e55f34752d9143d729fbeaf29c940df34bccf20'
VARNET_SEEDS = (0, 1, 2)
DETERMINISTIC = ('oi_cams',)  # one deterministic result shared by all pairings


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(p)


def load(p):
    return json.loads(Path(p).read_text())


def setup(seed, device='cuda'):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(seed)
    np.random.seed(seed)
    return torch.device(device)


def run_dir(arm, seed):
    if arm not in ARMS or seed not in (0, 1, 2):
        raise ValueError((arm, seed))
    if arm == 'oi_cams' and seed != 0:
        raise ValueError('OI-CAMS is deterministic: only one run, not three pseudo-seeds')
    return OUT / f'{arm}_s{seed}'


def records(split):
    if split in ('train', 'dev'):
        rows = [r for r in load(fc.BASE_CACHE / 'manifest.json')['records'] if r['split'] == split]
        fc.assert_no_2025(rows)
        expected = {'train': {'2022', '2023'}, 'dev': {'2024'}}[split]
        if {r['date'][:4] for r in rows} != expected:
            raise RuntimeError('Unexpected training/development years')
        return rows
    if split != '2025':
        raise ValueError(split)
    verify_selected()
    rows = load(FORMAL / 'evaluation_2025/cache_2025/base/manifest.json')['records']
    for r in rows:
        if r['date'][:4] != '2025':
            raise RuntimeError('Unexpected evaluation year')
        fc.locked_dates.assert_not_protected([r['date'], r['donor']], context='external baseline 2025')
    return rows


class Cases:
    """Exactly the existing strong-U-Net adapter, bounded memory, hash checked."""
    def __init__(self, split, seed=0, need_backbone=False):
        self.records = records(split)
        self.split, self.seed, self.need_backbone = split, seed, need_backbone
        if split != '2025':
            self.inner = StrongCases(self.records)
            self.seed_root = fc.seed_cache(seed)
        else:
            sys.path.insert(0, str(FORMAL / 'evaluation_2025'))
            from common_2025 import Strong2025Cases
            self.inner = Strong2025Cases(self.records)
            self.seed_root = FORMAL / f'evaluation_2025/cache_2025/s{seed}'
        self.seed_rows = {r['file']: r for r in load(self.seed_root / 'manifest.json')['records']} if need_backbone else {}
        self.coords = {}
        for region in fc.REGIONS:
            lat = np.load(fc.DATA / region / 'lat.npy', allow_pickle=False)
            lon = np.load(fc.DATA / region / 'lon.npy', allow_pickle=False)
            yy, xx = np.meshgrid(lat, lon, indexing='ij')
            self.coords[region] = np.stack(((yy - lat.mean()) * 111.195,
                (xx - lon.mean()) * 111.195 * np.cos(np.deg2rad(lat.mean()))), -1)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        value = self.inner[i]
        if self.need_backbone and 'raw_backbone' not in value:
            p = self.seed_root / value['file']
            if sha(p) != self.seed_rows[value['file']]['sha256']:
                raise RuntimeError('Backbone cache changed')
            with np.load(p, allow_pickle=False) as z:
                # p0 was observation-copied. features[4] stores obs - RAW network.
                # Without this recovery every visible innovation would be zero.
                p0 = z['p0'].reshape(value['y'].shape[-2:]).astype(float)
                keep = value['xs'][1].numpy() > .5
                value['raw_backbone'] = np.where(keep, p0 - z['features'][4], p0)
        value['coordinates_km'] = self.coords[value['region']]
        while len(self.inner.cache) > 16:
            self.inner.cache.popitem(last=False)
        return value


def input_batch(cases, crops, device):
    return [torch.stack([c[k][:, i:i+40, j:j+40] for c, (i, j) in zip(cases, crops)]).to(device)
            for k in ('xs', 'xt', 'xc', 'extra')]


def score_row(case, prediction, query=None):
    mask = case['miss'][0].numpy().astype(bool)
    y = case['y'][0].numpy()
    if query is None:
        error = np.abs(prediction[mask] - y[mask])
    else:
        if not mask.ravel()[query].all():
            raise RuntimeError('Scoring non-hidden pixels')
        error = np.abs(prediction - y.ravel()[query])
    if not len(error) or not np.isfinite(error).all():
        raise FloatingPointError('Invalid scoring mask or prediction')
    return dict(region=case['region'], date=case['date'], donor=case['donor'],
                mae=float(error.mean()), n_hidden=len(error))


def snapshot_paths():
    paths = list(HERE.glob('*.py')) + list(HERE.glob('*.md')) + list(HERE.glob('*.sh'))
    paths += [FORMAL / 'FREEZE.json', FORMAL / 'FREEZE_SELECTED.json', fc.BASE_CACHE / 'manifest.json',
              fc.KERNEL / 'KERNEL_FREEZE.json']
    paths += [FORMAL / 'evaluation_2025' / n for n in ('ROWS_2025.json', 'FREEZE_2025_CASES.json',
              'FREEZE_2025_SOURCE.json', 'cache_2025/base/manifest.json',
              'cache_2025/kernel/KERNEL_FREEZE_2025.json')]
    for seed in (0, 1, 2):
        paths += [fc.seed_cache(seed) / 'manifest.json',
                  FORMAL / f'evaluation_2025/cache_2025/s{seed}/manifest.json']
        for arm in ('unet_coords', 'cams_hidden'):
            paths += [ROOT / f'RESEARCH/runs/q1_formal_{arm}_s{seed}_v1' / n
                      for n in ('selected.pt', 'selected_dev.json', 'manifest.json')]
    paths += [fc.DATA / r / n for r in fc.REGIONS for n in ('lat.npy', 'lon.npy')]
    paths += list((HERE / 'references').glob('*'))
    paths += [HERE / 'ACCEPTANCE.json']
    paths += list((HERE / 'diagnostics').glob('*.py'))
    paths += [HERE.parent / 'q1_external_baselines_v3_20261020' / n
              for n in ('FREEZE.json', 'SELECTED_FREEZE.json')]
    paths += [HERE / 'OI_IMPORT.json']
    return sorted(set(paths))


def verify():
    frozen = load(HERE / 'FREEZE.json')
    for rel, digest in frozen.items():
        if sha(ROOT / rel) != digest:
            raise RuntimeError('External freeze mismatch: ' + rel)
    fc.verify_freeze()
    return sha(HERE / 'FREEZE.json')


def expected_runs():
    return [(a, s) for a in ARMS
            for s in ((0,) if a == 'oi_cams' else (VARNET_SEEDS if a == 'varnet_bilin_no2' else (0, 1, 2)))]


def verify_selected():
    digest = verify()
    selected = load(HERE / 'SELECTED_FREEZE.json')
    if selected['source_sha256'] != digest:
        raise RuntimeError('Selected/source mismatch')
    for rel, h in selected['files'].items():
        if sha(ROOT / rel) != h:
            raise RuntimeError('Selected artifact changed: ' + rel)
    return selected
