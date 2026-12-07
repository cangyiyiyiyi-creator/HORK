import json
from collections import OrderedDict
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from common import (
    BASE_CACHE, FICA, HERE, KERNEL, KERNEL_CACHE, REGIONS, ROOT, RUNS,
    assert_no_2025, run_dir, seed_cache, sha, write,
)
from models import Reconstruction

ARCHIVE_OSLR = HERE.parent / 'q1_cams_coarse_adapter_s0_v1_20261019'


def macro(rows):
    return float(np.mean([
        np.mean([
            np.mean([x['mae'] for x in rows if x['region'] == r and x['date'][5:7] == f'{m:02d}'])
            for m in range(1, 13)
        ]) for r in REGIONS
    ]))


def starts(size):
    return sorted(set(list(range(0, size - 40 + 1, 20)) + [size - 40]))


class BaseCases:
    def __init__(self, records, climate_only=False):
        self.records = records
        self.cache = OrderedDict()
        self.climate_only = climate_only
        assert_no_2025(records)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if index not in self.cache:
            row = self.records[index]
            p = BASE_CACHE / row['file']
            if sha(p) != row['sha256']:
                raise RuntimeError('base case hash mismatch')
            with np.load(p, allow_pickle=False) as z:
                value = {k: torch.from_numpy(z[k].copy()) for k in
                         ('xs', 'xt', 'xc', 'extra', 'extra_climate', 'y', 'miss')}
            if self.climate_only:
                value['extra'] = value['extra_climate']
            value['base'] = value['xs'][0].numpy()
            value.update(row)
            self.cache[index] = value
            if len(self.cache) > 4096:
                self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        return self.cache[index]


class StrongCases:
    """Base cases plus the two explicit coordinate channels used by unet_coords."""

    def __init__(self, records):
        self.records = records
        self.cache = OrderedDict()
        self.kernel = json.loads((KERNEL / 'KERNEL_FREEZE.json').read_text())['files']
        assert_no_2025(records)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if index not in self.cache:
            row = self.records[index]
            p = BASE_CACHE / row['file']
            q = KERNEL_CACHE / row['file']
            if sha(p) != row['sha256']:
                raise RuntimeError('base case hash mismatch')
            if sha(q) != self.kernel[row['file']]:
                raise RuntimeError('kernel input hash mismatch')
            with np.load(p, allow_pickle=False) as z:
                value = {k: torch.from_numpy(z[k].copy()) for k in
                         ('xs', 'xt', 'xc', 'extra', 'extra_climate', 'y', 'miss')}
            with np.load(q, allow_pickle=False) as z:
                coords = torch.from_numpy(z['kernel_base'][5:7].copy())
            value['xs'] = torch.cat((value['xs'], coords), 0)
            value['base'] = value['xs'][0].numpy()
            value.update(row)
            self.cache[index] = value
            if len(self.cache) > 4096:
                self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        return self.cache[index]


class SeedCases:
    """Cases derived from one seed-specific backbone; kernel inputs are seed independent."""

    def __init__(self, records, with_kernel):
        self.records = records
        self.cache = OrderedDict()
        self.with_kernel = with_kernel
        self.root = None
        self.kernel = json.loads((KERNEL / 'KERNEL_FREEZE.json').read_text())['files'] if with_kernel else None
        assert_no_2025(records)

    def bind(self, root):
        self.root = root

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if index not in self.cache:
            row = self.records[index]
            p = self.root / row['file']
            if sha(p) != row['sha256']:
                raise RuntimeError('seed cache case hash mismatch')
            with np.load(p, allow_pickle=False) as z:
                value = {k: torch.from_numpy(z[k].copy()) for k in z.files}
            if self.with_kernel:
                q = KERNEL_CACHE / row['file']
                if sha(q) != self.kernel[row['file']]:
                    raise RuntimeError('kernel input hash mismatch')
                with np.load(q, allow_pickle=False) as z:
                    value.update({k: torch.from_numpy(z[k].copy()) for k in z.files})
            value.update(row)
            self.cache[index] = value
            if len(self.cache) > 4096:
                self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        return self.cache[index]


def features(xs, xt, xc, extra, extra_climate, p0, raw):
    # No label/miss argument; raw pre-copy neural values avoid zero innovation.
    keep = xs[1] > .5
    residual = np.where(keep, xs[0] - raw, 0.)
    support = gaussian_filter(keep.astype(float), 4, mode='constant', cval=0)
    propagated = gaussian_filter(residual, 4, mode='constant', cval=0) / (support + .02)
    f = np.stack((extra[0] - p0, extra[1] - p0, keep.astype(float), support, residual,
                  propagated, xc[0] - p0, xt[0] - p0, xs[2], xs[4])).astype('float32')
    cp = np.stack((extra_climate[0] - p0, extra_climate[1] - p0)).astype('float32')
    if not np.isfinite(f).all() or not np.isfinite(cp).all():
        raise FloatingPointError('features')
    return f, cp


@torch.no_grad()
def teacher_extract(model, z, device):
    """Sliding-window extraction of teacher prediction, pre-copy value and 24-channel latent.

    One frozen forward pass per crop.  Hooks read the InputUNet feature f and the
    residual output, so p0/raw are bit-identical to Reconstruction.forward while
    the latent is the same 24-channel representation used by FICA.
    """
    model.eval()
    h, w = z['y'].shape[-2:]
    positions = [(i, j) for i in starts(h) for j in starts(w)]
    final = np.zeros((h, w), dtype=np.float64)
    raw = np.zeros_like(final)
    latent = np.zeros((24, h, w), dtype=np.float64)
    den = np.zeros_like(final)
    edge = np.maximum(.1, 1 - np.abs(np.linspace(-1, 1, 40)))
    weight = edge[:, None] * edge[None, :]
    features_seen = []
    residuals_seen = []
    h_feature = model.backbone.register_forward_hook(
        lambda _m, _i, out: features_seen.append(out))
    h_residual = model.residual.register_forward_hook(
        lambda _m, _i, out: residuals_seen.append(out))
    try:
        for begin in range(0, len(positions), 12):
            crops = positions[begin:begin + 12]
            inputs = [torch.stack([
                torch.from_numpy(z[k][:, i:i + 40, j:j + 40].copy()) for i, j in crops
            ]).to(device) for k in ('xs', 'xt', 'xc', 'extra')]
            features_seen.clear()
            residuals_seen.clear()
            pred = model(*inputs)
            if len(features_seen) != 1 or len(residuals_seen) != 1:
                raise RuntimeError('unexpected teacher hook count')
            xs = inputs[0]
            raw_batch = xs[:, :1] + residuals_seen[-1]
            expected = torch.where(xs[:, 1:2] > .5, xs[:, :1], raw_batch)
            if not torch.equal(pred, expected):
                raise RuntimeError('teacher extraction disagrees with frozen forward')
            f = features_seen[-1]
            for (i, j), a, b, c in zip(
                    crops, pred[:, 0].cpu().numpy(), raw_batch[:, 0].cpu().numpy(),
                    f.cpu().numpy()):
                final[i:i + 40, j:j + 40] += a * weight
                raw[i:i + 40, j:j + 40] += b * weight
                latent[:, i:i + 40, j:j + 40] += c * weight[None]
                den[i:i + 40, j:j + 40] += weight
    finally:
        h_feature.remove()
        h_residual.remove()
    return (final / den).astype('float32'), (raw / den).astype('float32'), \
        (latent / den[None]).astype('float32')


def build_seed_cache_zero():
    """Byte-exact seed-0 replay: combine the frozen OSLR cache with the FICA latent.

    The archived seed-0 OSLR cache is already bound to the archived seed-0 backbone.
    Reusing it avoids a one-ULP re-extraction difference and makes the seed-0
    corrector replay exactly testable.  Seeds 1/2 are rebuilt from their own
    backbones and never touch this cache.
    """
    out = seed_cache(0)
    backbone = run_dir('backbone', 0)
    if not (backbone / 'manifest.json').exists():
        raise RuntimeError('seed-0 backbone wrapper missing')
    backbone_manifest = json.loads((backbone / 'manifest.json').read_text())
    teacher_sha = sha(backbone / 'selected.pt')
    if backbone_manifest['checkpoint_sha256'] != teacher_sha:
        raise RuntimeError('seed-0 backbone wrapper hash mismatch')
    archive_manifest_path = ARCHIVE_OSLR / 'cache/manifest.json'
    archive = json.loads(archive_manifest_path.read_text())
    if archive['teacher_sha256'] != teacher_sha:
        raise RuntimeError('archived seed-0 cache is not bound to the archived backbone')
    if (out / 'manifest.json').exists():
        old = json.loads((out / 'manifest.json').read_text())
        if old['teacher_sha256'] != teacher_sha:
            raise RuntimeError('existing seed-0 cache belongs to another backbone')
        return old
    out.mkdir(exist_ok=True)
    if list(out.glob('*.npz')):
        raise RuntimeError('partial seed-0 cache; preserve and diagnose')

    fica = json.loads((FICA / 'LATENT_FREEZE.json').read_text())
    records = []
    for index, row in enumerate(archive['records']):
        source = ARCHIVE_OSLR / 'cache' / row['file']
        if sha(source) != row['sha256']:
            raise RuntimeError('archived seed-0 case changed')
        latent_path = FICA / 'latent' / (row['file'] + '.npy')
        if sha(latent_path) != fica['files'][latent_path.name]:
            raise RuntimeError('archived latent changed')
        with np.load(source, allow_pickle=False) as z:
            data = {k: z[k].copy() for k in z.files}
        data['latent'] = np.load(latent_path, allow_pickle=False).copy()
        p = out / row['file']
        np.savez(p, **data)
        records.append({
            'region': row['region'], 'date': row['date'], 'donor': row['donor'],
            'split': row['split'], 'file': row['file'], 'sha256': sha(p)})
        if (index + 1) % 200 == 0:
            print(json.dumps({'seed_cache': 0, 'cases': index + 1,
                              'total': len(archive['records'])}), flush=True)

    teacher_dev = json.loads((ARCHIVE_OSLR / 'teacher_dev.json').read_text())
    write(out / 'teacher_dev.json', teacher_dev)
    m = {
        'records': records,
        'statistics': archive['statistics'],
        'latent_statistics': fica['statistics'],
        'normalization_split': '2022/2023 train only (archived exact replay)',
        'teacher_sha256': teacher_sha,
        'teacher_replay': archive.get('teacher_replay', {'pass': True, 'cases': len(teacher_dev)}),
        'seed': 0,
        'no_2025': True,
        'base_cache_sha256': sha(BASE_CACHE / 'manifest.json'),
        'reused_from': str(ARCHIVE_OSLR.relative_to(ROOT)),
        'latent_reused_from': str(FICA.relative_to(ROOT)),
    }
    write(out / 'manifest.json', m)
    value = {str((out / 'manifest.json').relative_to(ROOT)): sha(out / 'manifest.json')}
    value.update({str((out / r['file']).relative_to(ROOT)): r['sha256'] for r in records})
    value[str((out / 'teacher_dev.json').relative_to(ROOT))] = sha(out / 'teacher_dev.json')
    write(out / 'INPUT_FREEZE.json', value)
    print(json.dumps({'seed_cache': 0, 'exact_replay': True,
                      'cases': len(records)}), flush=True)
    return m


def build_seed_cache(seed):
    if seed == 0:
        return build_seed_cache_zero()
    manifest_path = BASE_CACHE / 'manifest.json'
    original = json.loads(manifest_path.read_text())
    backbone = run_dir('backbone', seed)
    if not (backbone / 'manifest.json').exists():
        raise RuntimeError('backbone run missing: ' + str(backbone))
    backbone_manifest = json.loads((backbone / 'manifest.json').read_text())
    teacher_path = backbone / 'selected.pt'
    teacher_sha = sha(teacher_path)
    if backbone_manifest['checkpoint_sha256'] != teacher_sha:
        raise RuntimeError('backbone checkpoint hash/manifest mismatch')

    out = seed_cache(seed)
    if (out / 'manifest.json').exists():
        old = json.loads((out / 'manifest.json').read_text())
        if old['teacher_sha256'] != teacher_sha:
            raise RuntimeError('existing seed cache belongs to another backbone')
        return old
    out.mkdir(exist_ok=True)
    if list(out.glob('*.npz')):
        raise RuntimeError('partial seed cache; preserve and diagnose')

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    device = torch.device('cuda')
    model = Reconstruction('unet')
    model.load_state_dict(torch.load(teacher_path, map_location='cpu', weights_only=True))
    model = model.to(device).eval()

    reference = json.loads((backbone / 'selected_dev.json').read_text())
    key = lambda r: (r['region'], r['date'], r['donor'])
    ref = {key(r): r for r in reference}
    max_diff = 0.
    dev_replayed = 0
    records = []
    teacher_rows = []
    sums = np.zeros(10)
    squares = np.zeros(10)
    cs = np.zeros(2)
    cq = np.zeros(2)
    lsums = np.zeros(24)
    lsquares = np.zeros(24)
    latent_n = 0
    n = 0

    for index, row in enumerate(original['records']):
        if (row['split'] == 'train' and row['date'][:4] not in ('2022', '2023')) or \
                (row['split'] == 'dev' and row['date'][:4] != '2024'):
            raise RuntimeError('unexpected train/dev year')
        source = BASE_CACHE / row['file']
        if sha(source) != row['sha256']:
            raise RuntimeError('upstream base case changed')
        with np.load(source, allow_pickle=False) as archive:
            z = {k: archive[k].copy() for k in
                 ('xs', 'xt', 'xc', 'extra', 'extra_climate', 'y', 'miss')}
        p0, raw, latent = teacher_extract(model, z, device)
        f, cp = features(z['xs'], z['xt'], z['xc'], z['extra'], z['extra_climate'], p0, raw)
        if row['split'] == 'dev':
            mask = z['miss'][0].astype(bool)
            value = float(np.abs(p0[mask] - z['y'][0][mask]).mean())
            d = abs(value - ref[key(row)]['mae'])
            max_diff = max(max_diff, d)
            dev_replayed += 1
            # Seeds 1/2 re-extract p0 through hooks; float32 accumulation can differ
            # by float32 accumulation (observed 1e-9..1e-8).  Seed 0 uses the archived
            # exact cache and its replay is checked at 0 difference by selftest.  This
            # tolerance only binds a cache to its backbone; a wrong checkpoint gives
            # differences >1e-3, far above 1e-6.  It is not a scoring rule.
            if d > 1e-6:
                raise RuntimeError('teacher score replay mismatch: ' + str(d))
            teacher_rows.append({
                'region': row['region'], 'date': row['date'], 'donor': row['donor'],
                'mae': value, 'n_hidden': int(mask.sum())})
        else:
            a = f.reshape(10, -1).astype(float)
            c = cp.reshape(2, -1).astype(float)
            l = latent.reshape(24, -1).astype(float)
            sums += a.sum(1)
            squares += (a * a).sum(1)
            cs += c.sum(1)
            cq += (c * c).sum(1)
            lsums += l.sum(1)
            lsquares += (l * l).sum(1)
            latent_n += l.shape[1]
            n += a.shape[1]
        p = out / row['file']
        np.savez(p, features=f, climate_pair=cp, p0=p0[None], latent=latent,
                 y=z['y'], miss=z['miss'], keep=(z['xs'][1:2] > .5),
                 observed=z['xs'][0:1])
        records.append({
            'region': row['region'], 'date': row['date'], 'donor': row['donor'],
            'split': row['split'], 'file': row['file'], 'sha256': sha(p)})
        if (index + 1) % 100 == 0:
            print(json.dumps({'seed_cache': seed, 'cases': index + 1,
                              'total': len(original['records'])}), flush=True)

    if dev_replayed != len(reference):
        raise RuntimeError('incomplete teacher replay')
    mean = sums / n
    std = np.maximum(np.sqrt(np.maximum(squares / n - mean * mean, 0)), .01)
    cm = cs / n
    cst = np.maximum(np.sqrt(np.maximum(cq / n - cm * cm, 0)), .01)
    lm = lsums / latent_n
    lst = np.maximum(np.sqrt(np.maximum(lsquares / latent_n - lm * lm, 0)), .01)
    m = {
        'records': records,
        'statistics': {'mean': mean.tolist(), 'std': std.tolist(),
                       'climate_mean': cm.tolist(), 'climate_std': cst.tolist()},
        'latent_statistics': {'mean': lm.tolist(), 'std': lst.tolist()},
        'normalization_split': '2022/2023 train only',
        'teacher_sha256': teacher_sha,
        'teacher_replay': {'cases': dev_replayed,
                           'max_case_mae_difference': max_diff, 'pass': True},
        'seed': seed,
        'no_2025': True,
        'base_cache_sha256': sha(manifest_path),
    }
    write(out / 'manifest.json', m)
    write(out / 'teacher_dev.json', teacher_rows)
    value = {str((out / 'manifest.json').relative_to(ROOT)): sha(out / 'manifest.json')}
    value.update({str((out / r['file']).relative_to(ROOT)): r['sha256'] for r in records})
    value[str((out / 'teacher_dev.json').relative_to(ROOT))] = sha(out / 'teacher_dev.json')
    write(out / 'INPUT_FREEZE.json', value)
    print(json.dumps({'seed_cache': seed, 'teacher_replay': m['teacher_replay']}), flush=True)
    return m


def kernel_features(xt, rawclimate, annual, lat, lon):
    """Current-observation-free kernel features; kept identical to the frozen C3K builder."""
    hist = xt[12:19][::-1]
    mask = xt[19:26][::-1] > .5
    means = []
    availability = []
    for days in (3, 7):
        count = mask[:days].sum(0)
        value = np.where(mask[:days], hist[:days], 0).sum(0)
        mean = np.divide(value, count, out=rawclimate.copy(), where=count > 0)
        means.append((mean - rawclimate) / .1)
        availability.append(count / days)
    yy, xx = np.meshgrid(
        (np.asarray(lat, float) - 34) / 7,
        (np.asarray(lon, float) - 112) / 11, indexing='ij')
    result = np.stack((*means, *availability, rawclimate / .3, yy, xx,
                       annual[0], annual[1])).astype('float32')
    if result.shape[0] != 9 or not np.isfinite(result).all():
        raise RuntimeError('kernel features')
    return result
