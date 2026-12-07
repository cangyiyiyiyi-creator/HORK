"""v5 adapter: run the three frozen arms on archived development cases.

Reuses the frozen formal helpers (`teacher_extract`, `features`, `kernel_features`,
`Reconstruction`, `StrongReconstruction`, `build_corrector`) and the canonical case
builder, so nothing about the models is re-implemented.

Purpose of this file is acceptance, not scoring:
  * reproduce archived development MAE per case (prediction reproduction);
  * prove that changing hidden labels cannot change inputs, kernel features or
    predictions (label perturbation).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/home/hfuu/桌面/大气')
CAMS_PKG = ROOT / 'RESEARCH/method_parallel_v1/q1_cams_innovation_full_s0_v1_20261019'
FORMAL = ROOT / 'RESEARCH/method_parallel_v1/q1_three_methods_formal_v1_20261019'
for p in (str(FORMAL), str(ROOT), str(CAMS_PKG)):
    if p not in sys.path:
        sys.path.insert(0, p)

import importlib.util  # noqa: E402


def _load(name, path, first):
    """Load a module whose `from common import ...` must resolve inside its own package."""
    sys.path.insert(0, str(first))
    for stale in ('common', 'data'):
        sys.modules.pop(stale, None)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    sys.path.remove(str(first))
    return module


cams_data = _load('cams_data', CAMS_PKG / 'data.py', CAMS_PKG)
D = _load('formal_data', FORMAL / 'data.py', FORMAL)
import common as fc  # noqa: E402  (formal package, loaded after the swap)
import models as M  # noqa: E402
import locked_dates  # noqa: E402
from research_v2.multiyear_method import fit_harmonic_climatology, make_multiyear_case  # noqa: E402

innovation_features = cams_data.innovation_features
read_cams = cams_data.read_cams

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
ARRAYS = ('field_linear', 'count', 'qa', 'cloud')
DATA = ROOT / 'RESEARCH/data/q1_multiregion_point_v1'
CAMS_CACHE = CAMS_PKG / 'cache'

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


class Region:
    def __init__(self, name, data_root=DATA, beta=None, climate_beta=None, max_year=None):
        self.name = name
        folder = Path(data_root) / name
        self.dates = np.load(Path(data_root) / 'dates.npy', allow_pickle=False).astype('datetime64[D]')
        self.arrays = {k: np.array(np.load(folder / f'{k}.npy', mmap_mode='r'), copy=True)
                       for k in ARRAYS}
        if max_year is not None:
            keep_rows = self.dates < np.datetime64(f'{max_year + 1}-01-01')
            self.dates = self.dates[keep_rows]
            self.arrays = {k: v[keep_rows] for k, v in self.arrays.items()}
        protected = locked_dates.protected_dates()
        self.is_protected = np.array([locked_dates.normalize_date(str(d)) in protected
                                      for d in self.dates])
        for k, a in self.arrays.items():
            a[self.is_protected] = 0 if k == 'count' else np.nan
        years = self.dates.astype('datetime64[Y]').astype(int) + 1970
        self.train = np.isin(years, [2022, 2023]) & ~self.is_protected
        self.climate = fit_harmonic_climatology(self.arrays['field_linear'], self.dates,
                                                self.train, self.arrays['count']).predict(self.dates)
        self.lat = np.load(folder / 'lat.npy')
        self.lon = np.load(folder / 'lon.npy')
        self.index = {str(d): i for i, d in enumerate(self.dates)}
        self.beta = None if beta is None else np.asarray(beta, float)
        self.climate_beta = None if climate_beta is None else np.asarray(climate_beta, float)

    def case(self, date, donor, keep=None):
        day, don = self.index[str(date)], self.index[str(donor)]
        case = make_multiyear_case(*(self.arrays[k] for k in ARRAYS), self.dates, self.lat,
                                   self.lon, self.climate, day, don, 'dev')
        if case is None:
            return None
        if keep is not None:
            case['keep'] = keep
        cams, edge, cams_sha = read_cams(self.dates[day], self.lat, self.lon)
        prior = (self.beta[0] + self.beta[1] * (cams + 5) + self.beta[2] * self.climate[day]).astype('float32')
        climate_prior = (self.climate_beta[0] + self.climate_beta[1] * self.climate[day]).astype('float32')
        case['extra'] = torch.from_numpy(innovation_features(prior, case['xs'].numpy()))
        case['extra_climate'] = torch.from_numpy(innovation_features(climate_prior, case['xs'].numpy()))
        case['prior_cams'] = torch.from_numpy(prior[None])
        case['prior_climate'] = torch.from_numpy(climate_prior[None])
        xc, xt = case['xc'].numpy(), case['xt'].numpy()
        case['kernel_base'] = torch.from_numpy(
            D.kernel_features(xt, xc[0], xc[3:5], self.lat, self.lon))
        case['cams_sha256'] = cams_sha
        case['edge_pixels'] = int(edge)
        return case


def load_backbone(seed):
    model = M.Reconstruction('unet')
    model.load_state_dict(torch.load(fc.run_dir('backbone', seed) / 'selected.pt',
                                     map_location='cpu', weights_only=True))
    return model.to(DEVICE).eval()


def load_strong(seed):
    model = M.StrongReconstruction('unet_coords')
    model.load_state_dict(torch.load(fc.run_dir('strong', seed) / 'selected.pt',
                                     map_location='cpu', weights_only=True))
    return model.to(DEVICE).eval()


def load_corrector(seed, arm, stats, latent_stats):
    model = M.build_corrector(arm, stats, latent_stats)
    model.load_state_dict(torch.load(fc.run_dir('corrector', seed, arm) / 'selected.pt',
                                     map_location='cpu', weights_only=True))
    return model.to(DEVICE).eval()


def seed_stats(seed):
    manifest = json.loads((fc.seed_cache(seed) / 'manifest.json').read_text())
    return manifest['statistics'], manifest['latent_statistics']


def seed_quantities(case, backbone):
    z = {k: case[k].numpy() for k in ('xs', 'xt', 'xc', 'extra', 'extra_climate', 'y', 'miss')}
    p0, raw, latent = D.teacher_extract(backbone, z, DEVICE)
    f, cp = D.features(z['xs'], z['xt'], z['xc'], z['extra'], z['extra_climate'], p0, raw)
    return {'features': f, 'climate_pair': cp, 'p0': p0, 'raw': raw, 'latent': latent}


@torch.no_grad()
def predict_corrector(model, case, q):
    args = [q['features'], q['climate_pair'], q['p0'], case['keep'], case['xs'][0:1]]
    if not isinstance(model, M.OSLRCorrection):
        args += [q['latent'], case['kernel_base'], case['prior_cams'], case['prior_climate']]
    tensors = [(x[None] if isinstance(x, torch.Tensor) else torch.from_numpy(np.asarray(x))[None]).to(DEVICE)
               for x in args]
    tensors[3] = tensors[3].bool()
    out = model(*tensors)
    prediction = out[0] if isinstance(out, tuple) else out
    return prediction.detach().cpu().numpy()[0, 0]


def unet_starts(size, patch):
    """Identical to train.unet_starts; asserted against it in the acceptance run."""
    if size < patch:
        raise ValueError('field smaller than patch')
    return sorted(set(list(range(0, size - patch + 1, patch // 2)) + [size - patch]))


def strong_case(case):
    """The formal StrongCases view: xs with the two coordinate channels appended."""
    return {'xs': torch.cat((case['xs'], case['kernel_base'][5:7]), 0),
            'xt': case['xt'], 'xc': case['xc'], 'extra': case['extra'],
            'y': case['y'], 'miss': case['miss'],
            'region': case.get('region', ''), 'date': case.get('date', ''),
            'donor': case.get('donor', '')}


@torch.no_grad()
def predict_strong(model, case):
    """Exactly the formal 40/20 tiled evaluation (train.evaluate_unet)."""
    view = strong_case(case)
    h, w = view['y'].shape[-2:]
    total = np.zeros((h, w))
    den = np.zeros_like(total)
    p = 40
    edge = np.maximum(.1, 1 - np.abs(np.linspace(-1, 1, p)))
    weight = edge[:, None] * edge[None, :]
    positions = [(i, j) for i in unet_starts(h, p) for j in unet_starts(w, p)]
    model.eval()
    for start in range(0, len(positions), 12):
        crops = positions[start:start + 12]
        inputs = [torch.stack([view[k][:, i:i + p, j:j + p] for i, j in crops]).to(DEVICE)
                  for k in ('xs', 'xt', 'xc', 'extra')]
        pred = model(*inputs)[:, 0].cpu().numpy()
        if not np.isfinite(pred).all():
            raise FloatingPointError('prediction')   # same guard as train.evaluate_unet
        for (i, j), a in zip(crops, pred):
            total[i:i + p, j:j + p] += a * weight
            den[i:i + p, j:j + p] += weight
    if not (den > 0).all():
        raise RuntimeError('tiling denominator has zero weights')
    return total / den


def case_mae(prediction, case):
    miss = case['miss'][0].numpy().astype(bool)
    y = case['y'][0].numpy()
    return float(np.abs(prediction[miss] - y[miss]).mean())
