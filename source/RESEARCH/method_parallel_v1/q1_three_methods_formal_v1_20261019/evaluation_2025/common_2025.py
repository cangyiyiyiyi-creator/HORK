import hashlib
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FORMAL = HERE.parent
ROOT = FORMAL.parents[2]
sys.path.insert(0, str(FORMAL))
sys.path.insert(0, str(ROOT))

import common as fc
from data import features, kernel_features, teacher_extract  # formal frozen implementation
from models import Reconstruction, StrongReconstruction, build_corrector

SEEDS = fc.SEEDS
REGIONS = fc.REGIONS
CORRECTOR_ARMS = fc.CORRECTOR_ARMS
CORRECTOR_STEPS = fc.CORRECTOR_STEPS
BASE_2025 = HERE / 'cache_2025/base'
SEED_2025 = {seed: HERE / f'cache_2025/s{seed}' for seed in SEEDS}
KERNEL_2025 = HERE / 'cache_2025/kernel'
BASE_CACHE_2025 = BASE_2025 / 'manifest.json'
KERNEL_FREEZE_2025 = KERNEL_2025 / 'KERNEL_FREEZE_2025.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def freeze_sources_2025():
    paths = list(HERE.glob('*.py')) + [HERE / 'README.md']
    paths += [FORMAL / 'FREEZE.json', FORMAL / 'FREEZE_SELECTED.json']
    payload = {str(p.relative_to(FORMAL)): sha(p) for p in paths if p.is_file()}
    destination = HERE / 'FREEZE_2025_SOURCE.json'
    if destination.exists():
        if json.loads(destination.read_text()) != payload:
            raise RuntimeError('2025 source freeze changed; use a new evaluation version')
    else:
        write(destination, payload)
    return payload


def verify_sources_2025():
    f = json.loads((HERE / 'FREEZE_2025_SOURCE.json').read_text())
    for p, digest in f.items():
        if sha(FORMAL / p) != digest:
            raise RuntimeError('2025 source freeze mismatch: ' + p)
    return sha(HERE / 'FREEZE_2025_SOURCE.json')


def verify_selected():
    if not (FORMAL / 'FREEZE_SELECTED.json').exists():
        raise RuntimeError('FREEZE_SELECTED.json is missing; 2025 is not authorized')
    fc.verify_freeze()
    selected = json.loads((FORMAL / 'FREEZE_SELECTED.json').read_text())
    if not selected.get('2025_allowed'):
        raise RuntimeError('FREEZE_SELECTED does not allow 2025')
    if selected['source_freeze_sha256'] != sha(FORMAL / 'FREEZE.json'):
        raise RuntimeError('selected freeze does not match the formal source freeze')
    if selected['prereg_sha256'] != sha(FORMAL / 'PREREG.md'):
        raise RuntimeError('pre-registration changed after selected freeze')
    for key, row in selected['runs'].items():
        if key.startswith('backbone_s'):
            seed = int(key.rsplit('s', 1)[1])
            path = fc.run_dir('backbone', seed)
        elif key.startswith('strong_s'):
            seed = int(key.rsplit('s', 1)[1])
            path = fc.run_dir('strong', seed)
        elif key.startswith('continue_s'):
            seed = int(key.rsplit('s', 1)[1])
            path = fc.run_dir('continue', seed)
        else:
            arm, seed_text = key.rsplit('_s', 1)
            seed = int(seed_text)
            path = fc.run_dir('corrector', seed, arm)
        checks = {
            'manifest.json': row['manifest_sha256'],
            'selected_dev.json': row['selected_dev_sha256'],
            'selected.pt': row['checkpoint_sha256'],
        }
        for name, digest in checks.items():
            if sha(path / name) != digest:
                raise RuntimeError('frozen run changed: ' + str(path / name))
    for seed in SEEDS:
        row = selected['seed_caches'][str(seed)]
        cache = fc.seed_cache(seed)
        if sha(cache / 'manifest.json') != row['manifest_sha256']:
            raise RuntimeError('seed cache manifest changed')
        if sha(cache / 'INPUT_FREEZE.json') != row['input_freeze_sha256']:
            raise RuntimeError('seed cache input freeze changed')
        m = json.loads((cache / 'manifest.json').read_text())
        if m['teacher_sha256'] != row['teacher_sha256']:
            raise RuntimeError('seed cache teacher binding changed')
    return selected


def assert_2025(records):
    for r in records:
        if r['date'][:4] != '2025':
            raise RuntimeError('non-2025 target date in 2025 evaluation')
        fc.locked_dates.assert_not_protected([r['date'], r['donor']],
                                            context='2025 evaluation case')


class Base2025Cases:
    def __init__(self, records):
        self.records = records
        self.cache = OrderedDict()
        self.frozen = json.loads(BASE_CACHE_2025.read_text())['records']
        self.hashes = {r['file']: r['sha256'] for r in self.frozen}
        assert_2025(records)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if index not in self.cache:
            row = self.records[index]
            p = BASE_2025 / row['file']
            if sha(p) != self.hashes[row['file']]:
                raise RuntimeError('2025 base case hash mismatch')
            with np.load(p, allow_pickle=False) as z:
                value = {k: torch.from_numpy(z[k].copy()) for k in
                         ('xs', 'xt', 'xc', 'extra', 'extra_climate', 'y', 'miss')}
            value['base'] = value['xs'][0].numpy()
            value.update(row)
            self.cache[index] = value
        return self.cache[index]


class Strong2025Cases(Base2025Cases):
    def __init__(self, records):
        super().__init__(records)
        self.kernel = json.loads(KERNEL_FREEZE_2025.read_text())['files']

    def __getitem__(self, index):
        if index not in self.cache:
            row = self.records[index]
            p = BASE_2025 / row['file']
            q = KERNEL_2025 / row['file']
            if sha(p) != self.hashes[row['file']]:
                raise RuntimeError('2025 base case hash mismatch')
            if sha(q) != self.kernel[row['file']]:
                raise RuntimeError('2025 kernel input hash mismatch')
            with np.load(p, allow_pickle=False) as z:
                value = {k: torch.from_numpy(z[k].copy()) for k in
                         ('xs', 'xt', 'xc', 'extra', 'extra_climate', 'y', 'miss')}
            with np.load(q, allow_pickle=False) as z:
                coords = torch.from_numpy(z['kernel_base'][5:7].copy())
            value['xs'] = torch.cat((value['xs'], coords), 0)
            value['base'] = value['xs'][0].numpy()
            value.update(row)
            self.cache[index] = value
        return self.cache[index]


class Seed2025Cases:
    def __init__(self, seed, records, with_kernel):
        self.seed = seed
        self.records = records
        self.cache = OrderedDict()
        self.with_kernel = with_kernel
        self.frozen = json.loads((SEED_2025[seed] / 'manifest.json').read_text())['records']
        self.hashes = {r['file']: r['sha256'] for r in self.frozen}
        self.kernel = json.loads(KERNEL_FREEZE_2025.read_text())['files'] if with_kernel else None
        assert_2025(records)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if index not in self.cache:
            row = self.records[index]
            p = SEED_2025[self.seed] / row['file']
            if sha(p) != self.hashes[row['file']]:
                raise RuntimeError('2025 seed cache hash mismatch')
            with np.load(p, allow_pickle=False) as z:
                value = {k: torch.from_numpy(z[k].copy()) for k in z.files}
            if self.with_kernel:
                q = KERNEL_2025 / row['file']
                if sha(q) != self.kernel[row['file']]:
                    raise RuntimeError('2025 kernel input hash mismatch')
                with np.load(q, allow_pickle=False) as z:
                    value.update({k: torch.from_numpy(z[k].copy()) for k in z.files})
            value.update(row)
            self.cache[index] = value
        return self.cache[index]


def starts(size, patch=40):
    return sorted(set(list(range(0, size - patch + 1, patch // 2)) + [size - patch]))


def macro_available(rows):
    cells = {}
    for r in rows:
        cells.setdefault((r['region'], r['date'][5:7]), []).append(r['mae'])
    if not cells:
        return float('nan'), 0
    return float(np.mean([np.mean(v) for v in cells.values()])), len(cells)


def region_available(rows, region):
    vals = []
    for month in range(1, 13):
        x = [r['mae'] for r in rows if r['region'] == region and r['date'][5:7] == f'{month:02d}']
        if x:
            vals.append(float(np.mean(x)))
    return float(np.mean(vals)), len(vals)


def month_available(rows, month):
    vals = []
    for region in REGIONS:
        x = [r['mae'] for r in rows if r['region'] == region and r['date'][5:7] == f'{month:02d}']
        if x:
            vals.append(float(np.mean(x)))
    return (float(np.mean(vals)), len(vals)) if vals else (float('nan'), 0)


@torch.no_grad()
def evaluate_unet(model, cases, device):
    rows = []
    model.eval()
    for idx in range(len(cases)):
        case = cases[idx]
        h, w = case['y'].shape[-2:]
        p = 40
        total = np.zeros((h, w))
        den = np.zeros_like(total)
        edge = np.maximum(.1, 1 - np.abs(np.linspace(-1, 1, p)))
        weight = edge[:, None] * edge[None, :]
        positions = [(i, j) for i in starts(h, p) for j in starts(w, p)]
        for start in range(0, len(positions), 12):
            crops = positions[start:start + 12]
            inputs = [torch.stack([case[k][:, i:i + p, j:j + p] for i, j in crops]).to(device)
                      for k in ('xs', 'xt', 'xc', 'extra')]
            pred = model(*inputs)[:, 0].cpu().numpy()
            if not np.isfinite(pred).all():
                raise FloatingPointError('2025 prediction')
            for (i, j), a in zip(crops, pred):
                total[i:i + p, j:j + p] += a * weight
                den[i:i + p, j:j + p] += weight
        pred = total / den
        mask = case['miss'][0].numpy().astype(bool)
        y = case['y'][0].numpy()
        rows.append({'region': case['region'], 'date': case['date'], 'donor': case['donor'],
                     'mae': float(np.abs(pred[mask] - y[mask]).mean()),
                     'n_hidden': int(mask.sum())})
    return rows


def stack(cases, keys, device):
    return [torch.stack([c[k] for c in cases]).to(device) for k in keys]


@torch.no_grad()
def evaluate_corrector(model, cases, device, keys):
    rows = {}
    model.eval()
    for region in REGIONS:
        ids = [i for i, r in enumerate(cases.records) if r['region'] == region]
        for start in range(0, len(ids), 8):
            batch = [cases[i] for i in ids[start:start + 8]]
            prediction = model(*stack(batch, keys, device)).cpu().numpy()
            for c, p in zip(batch, prediction):
                mask = c['miss'][0].numpy().astype(bool)
                y = c['y'][0].numpy()
                if not np.isfinite(p).all():
                    raise FloatingPointError('2025 prediction')
                rows[c['file']] = {
                    'region': c['region'], 'date': c['date'], 'donor': c['donor'],
                    'mae': float(np.abs(p[0][mask] - y[mask]).mean()),
                    'n_hidden': int(mask.sum())}
    return [rows[c['file']] for c in cases.records]


CORRECTOR_KEYS = {
    'oslr': ('features', 'climate_pair', 'p0', 'keep', 'observed'),
    'meta': ('features', 'climate_pair', 'p0', 'keep', 'observed', 'latent',
             'kernel_base', 'prior_cams', 'prior_climate'),
}
