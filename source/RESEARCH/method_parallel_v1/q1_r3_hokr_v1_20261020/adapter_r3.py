"""R3 adapter: rebuild v1 inputs for an arbitrary visible set (Path A).

Rules are aligned with the frozen pipelines:
  * protected dates cleared (count -> 0, others -> NaN) before anything else;
  * harmonic climatology fitted on 2022-2023 unprotected rows only;
  * formal bridge coefficients reused (no refit);
  * case arrays from `case_builder.build_case` (copied from the frozen builder,
    with `keep` lifted to a parameter);
  * extras / kernel inputs / teacher extraction / features use the frozen v1 code.

No frozen file is modified.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RESEARCH = HERE.parents[1]
FORMAL = RESEARCH / 'method_parallel_v1/q1_three_methods_formal_v1_20261019'
DATA = RESEARCH / 'data/q1_multiregion_point_v1'
for p in (str(FORMAL), str(REPO), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import common as fc            # noqa: E402
import data as D               # noqa: E402
import models as M             # noqa: E402
from case_builder import build_case  # noqa: E402
from research_v2.multiyear_method import fit_harmonic_climatology  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

LAT = np.round(np.arange(40.8, 27.1, -.4), 1)
LON = np.round(np.arange(101.2, 122.9, .4), 1)
CAMS = fc.CAMS


def read_cams(date, lat, lon):
    """Copied from the frozen base builder; asserts CAMS time/hash/geometry."""
    date = str(date)
    p = CAMS / 'daily' / date[:4] / date[5:7] / (date + '.npy')
    meta = json.loads(p.with_suffix('.json').read_text())
    expected = str(np.datetime64(date) - np.timedelta64(1, 'D')) + 'T12:00:00Z'
    if (meta['init_utc'] != expected or meta['valid_utc'] != date + 'T06:00:00Z'
            or meta['lead_hours'] != 18):
        raise RuntimeError('CAMS time mismatch')
    if fc.sha(p) != meta['sha256']:
        raise RuntimeError('CAMS hash mismatch')
    a = np.load(p, allow_pickle=False)
    if a.dtype.names:
        a = a[a.dtype.names[0]]
    yy, xx = np.meshgrid(np.asarray(lat, dtype=np.float64),
                         np.asarray(lon, dtype=np.float64), indexing='ij')
    edge = (yy < LAT.min()) | (yy > LAT.max()) | (xx < LON.min()) | (xx > LON.max())
    points = np.stack((np.clip(yy, LAT.min(), LAT.max()),
                       np.clip(xx, LON.min(), LON.max())), -1)
    grid = RegularGridInterpolator((LAT[::-1], LON), np.log10(np.asarray(a, float))[::-1],
                                   bounds_error=True)(points)
    return grid.astype('float32'), int(edge.sum()), meta['sha256']


def innovation_features(prior, xs):
    """Copied from the frozen base builder (no access to labels / hidden values)."""
    keep = np.asarray(xs[1] > .5)
    observed = np.asarray(xs[0], dtype=np.float64)
    support = gaussian_filter(keep.astype(float), 4, mode='constant', cval=0)
    innovation = np.where(keep, observed - prior, 0.)
    correction = gaussian_filter(innovation, 4, mode='constant', cval=0) / (support + .02)
    return np.stack((prior, prior + correction, support)).astype('float32')

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
ARRAYS = ('field_linear', 'count', 'qa', 'cloud')

# Match the frozen pipelines' numeric mode exactly (otherwise TF32 alone gives ~1e-3).
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


class Region:
    def __init__(self, region, base_manifest=None):
        self.region = region
        folder = DATA / region
        self.dates = np.load(DATA / 'dates.npy', allow_pickle=False).astype('datetime64[D]')
        self.arrays = {k: np.array(np.load(folder / (k + '.npy'), mmap_mode='r'), copy=True)
                       for k in ARRAYS}
        protected = fc.locked_dates.protected_dates()
        self.is_protected = np.array(
            [fc.locked_dates.normalize_date(str(d)) in protected for d in self.dates])
        for k, a in self.arrays.items():
            a[self.is_protected] = 0 if k == 'count' else np.nan
        years = self.dates.astype('datetime64[Y]').astype(int) + 1970
        self.train = np.isin(years, [2022, 2023]) & ~self.is_protected
        self.climate = fit_harmonic_climatology(
            self.arrays['field_linear'], self.dates, self.train,
            self.arrays['count']).predict(self.dates)
        self.lat = np.load(folder / 'lat.npy')
        self.lon = np.load(folder / 'lon.npy')
        self.index = {str(d): i for i, d in enumerate(self.dates)}
        base = base_manifest or json.loads((D.BASE_CACHE / 'manifest.json').read_text())
        self.beta = np.asarray(base['regions'][region]['bridge_beta'], float)
        self.climate_beta = np.asarray(base['regions'][region]['climate_bridge_beta'], float)

    def case(self, date, donor, keep=None):
        day, don = self.index[str(date)], self.index[str(donor)]
        case = build_case(*(self.arrays[k] for k in ARRAYS), self.dates, self.lat,
                          self.lon, self.climate, day, don, keep=keep)
        if case is None:
            return None
        cams, edge, cams_sha = read_cams(self.dates[day], self.lat, self.lon)
        prior = (self.beta[0] + self.beta[1] * (cams + 5)
                 + self.beta[2] * self.climate[day]).astype('float32')
        climate_prior = (self.climate_beta[0] + self.climate_beta[1]
                         * self.climate[day]).astype('float32')
        case['extra'] = torch.from_numpy(innovation_features(prior, case['xs'].numpy()))
        case['extra_climate'] = torch.from_numpy(
            innovation_features(climate_prior, case['xs'].numpy()))
        case['prior_cams'] = torch.from_numpy(prior[None])
        case['prior_climate'] = torch.from_numpy(climate_prior[None])
        xc, xt = case['xc'].numpy(), case['xt'].numpy()
        case['kernel_base'] = torch.from_numpy(
            D.kernel_features(xt, xc[0], xc[3:5], self.lat, self.lon))
        case['cams_sha256'] = cams_sha
        case['edge_pixels'] = edge
        return case


def load_backbone(seed):
    model = M.Reconstruction('unet')
    path = fc.run_dir('backbone', seed) / 'selected.pt'
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.to(DEVICE).eval()


def load_strong(seed):
    model = M.StrongReconstruction('unet_coords')
    path = fc.run_dir('strong', seed) / 'selected.pt'
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.to(DEVICE).eval()


def seed_quantities(case, backbone):
    z = {k: case[k].numpy() for k in ('xs', 'xt', 'xc', 'extra', 'extra_climate', 'y', 'miss')}
    p0, raw, latent = D.teacher_extract(backbone, z, DEVICE)
    f, cp = D.features(z['xs'], z['xt'], z['xc'], z['extra'], z['extra_climate'], p0, raw)
    return {'features': f, 'climate_pair': cp, 'p0': p0, 'raw': raw, 'latent': latent}


def load_corrector(seed, arm, stats, latent_stats):
    model = M.build_corrector(arm, stats, latent_stats)
    path = fc.run_dir('corrector', seed, arm) / 'selected.pt'
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.to(DEVICE).eval()


@torch.no_grad()
def predict_corrector(model, case, q):
    args = [q['features'], q['climate_pair'], q['p0'], case['keep'], case['xs'][0:1]]
    if not isinstance(model, M.OSLRCorrection):
        args += [q['latent'], case['kernel_base'], case['prior_cams'], case['prior_climate']]
    tensors = [(x[None] if isinstance(x, torch.Tensor) else torch.from_numpy(np.asarray(x))[None])
               .to(DEVICE) for x in args]
    tensors[3] = tensors[3].bool()
    out = model(*tensors)
    return out[0, 0].cpu().numpy()


@torch.no_grad()
def predict_strong(model, case):
    """Same tiling as train.evaluate_unet, returned as a map instead of a row."""
    import train as T
    xs = torch.cat((case['xs'], case['kernel_base'][5:7]), 0)
    h, w = case['y'].shape[-2:]
    p = 40
    total = np.zeros((h, w))
    den = np.zeros_like(total)
    edge = np.maximum(.1, 1 - np.abs(np.linspace(-1, 1, p)))
    weight = edge[:, None] * edge[None, :]
    positions = [(i, j) for i in T.unet_starts(h, p) for j in T.unet_starts(w, p)]
    for start in range(0, len(positions), 12):
        crops = positions[start:start + 12]
        inputs = [torch.stack([(xs if k == 'xs' else case[k])[:, i:i + p, j:j + p]
                               for i, j in crops]).to(DEVICE)
                  for k in ('xs', 'xt', 'xc', 'extra')]
        pred = model(*inputs)[:, 0].cpu().numpy()
        for (i, j), a in zip(crops, pred):
            total[i:i + p, j:j + p] += a * weight
            den[i:i + p, j:j + p] += weight
    return total / den
