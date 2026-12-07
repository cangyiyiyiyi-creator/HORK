import math
import torch
from torch import nn
import torch.nn.functional as F
import common  # ensures ROOT and the locked-date guard are on sys.path
from research_v3.q1_method import InputUNet, SPATIAL_CHANNELS, TEMPORAL_CHANNELS, SEASON_CHANNELS

OSLR_ARMS = ('satellite_coarse', 'satellite_fine')
HOKR_BASE_ARMS = ('cams_hidden', 'climate_hidden')


class Reconstruction(nn.Module):
    """Full U-Net used for the satellite-information backbone (no CAMS)."""

    ARMS = ('unet',)

    def __init__(self, arm='unet'):
        super().__init__()
        if arm not in self.ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.backbone = InputUNet(
            SPATIAL_CHANNELS + TEMPORAL_CHANNELS + SEASON_CHANNELS + 3,
            24, base=24, depth=3)
        self.residual = nn.Conv2d(24, 1, 1)
        self.gate = nn.Conv2d(24, 1, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2)

    def forward(self, xs, xt, xc, extra):
        if self.arm == 'unet':
            extra = torch.zeros_like(extra)
        f = self.backbone(torch.cat((xs, xt, xc, extra), 1))
        base = xs[:, :1]
        anchor = base
        prediction = anchor + self.residual(f)
        return torch.where(xs[:, 1:2] > .5, base, prediction)


class StrongReconstruction(nn.Module):
    """Same-information strong U-Net: CAMS + explicit coordinates."""

    ARMS = ('unet_coords',)

    def __init__(self, arm='unet_coords'):
        super().__init__()
        if arm not in self.ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.backbone = InputUNet(
            SPATIAL_CHANNELS + TEMPORAL_CHANNELS + SEASON_CHANNELS + 5,
            24, base=24, depth=3)
        self.residual = nn.Conv2d(24, 1, 1)
        self.gate = nn.Conv2d(24, 1, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2)

    def forward(self, xs, xt, xc, extra):
        if self.arm == 'unet':
            extra = torch.zeros_like(extra)
        f = self.backbone(torch.cat((xs, xt, xc, extra), 1))
        base = xs[:, :1]
        prediction = base + self.residual(f)
        return torch.where(xs[:, 1:2] > .5, base, prediction)


def basis(n, k, device):
    i = torch.arange(n, dtype=torch.float64)[:, None]
    j = torch.arange(k, dtype=torch.float64)[None, :]
    b = torch.cos(math.pi * (i + .5) * j / n) * math.sqrt(2 / n)
    b[:, 0] /= math.sqrt(2)
    return b.float().to(device)


def low_project(x):
    h, w = x.shape[-2:]
    ky = min(h, math.ceil(h / 8))
    kx = min(w, math.ceil(w / 8))
    by = basis(h, ky, x.device)
    bx = basis(w, kx, x.device)
    raw = x[:, 0]
    return (by @ (by.T @ raw @ bx) @ bx.T)[:, None]


def lift_coarse(x, h, w):
    ky, kx = x.shape[-2:]
    by = basis(ky, ky, x.device)
    bx = basis(kx, kx, x.device)
    coefficient = (by.T @ x[:, 0] @ bx) * math.sqrt(h * w / (ky * kx))
    return (basis(h, ky, x.device) @ coefficient @ basis(w, kx, x.device).T)[:, None]


def lift(x, h, w):
    """Multi-channel DCT lift used by the COKR/HOKR coefficient heads."""
    ky, kx = x.shape[-2:]
    by = basis(ky, ky, x.device)
    bx = basis(kx, kx, x.device)
    coefficient = (by.T @ x @ bx) * math.sqrt(h * w / (ky * kx))
    return basis(h, ky, x.device) @ coefficient @ basis(w, kx, x.device).T


def pool_matrix(n, k, device):
    a = torch.zeros(k, n, dtype=torch.float32)
    for i in range(k):
        start = i * n // k
        stop = math.ceil((i + 1) * n / k)
        a[i, start:stop] = 1 / (stop - start)
    return a.to(device)


def deterministic_pool(x, shape):
    """Exact adaptive-average windows as matrix products, matching the COKR/HOKR archive."""
    return pool_matrix(x.shape[-2], shape[0], x.device) @ x @ \
        pool_matrix(x.shape[-1], shape[1], x.device).T


class OSLRCorrection(nn.Module):
    """OSLR corrector; satellite_fine is the same-parameter full-resolution no-CAMS control."""

    ARMS = ('satellite_coarse', 'satellite_fine', 'climate_coarse', 'cams_coarse', 'cams_fine')

    def __init__(self, arm, statistics):
        super().__init__()
        if arm not in self.ARMS:
            raise ValueError(arm)
        self.arm = arm
        mean = list(statistics['mean'])
        std = list(statistics['std'])
        if arm == 'climate_coarse':
            mean[:2] = statistics['climate_mean']
            std[:2] = statistics['climate_std']
        self.register_buffer('mean', torch.tensor(mean)[None, :, None, None].float())
        self.register_buffer('std', torch.tensor(std)[None, :, None, None].float())
        self.body = nn.Sequential(
            nn.Conv2d(10, 16, 3, padding=1), nn.GroupNorm(1, 16), nn.GELU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.GroupNorm(1, 16), nn.GELU())
        self.head = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def delta(self, features, climate_pair):
        if self.arm == 'climate_coarse':
            features = torch.cat((climate_pair, features[:, 2:]), 1)
        f = (features - self.mean) / self.std
        if self.arm in ('satellite_coarse', 'satellite_fine'):
            f = torch.cat((torch.zeros_like(f[:, :2]), f[:, 2:]), 1)
        h, w = f.shape[-2:]
        if self.arm not in ('cams_fine', 'satellite_fine'):
            # Exact adaptive-average windows as linear operators; the CUDA
            # adaptive_avg_pool2d backward is not deterministic on this stack.
            f = deterministic_pool(f, (math.ceil(h / 8), math.ceil(w / 8)))
        d = self.head(self.body(f))
        if self.arm not in ('cams_fine', 'satellite_fine'):
            d = lift_coarse(d, h, w)
        return d

    def forward(self, features, climate_pair, p0, keep, observed):
        latent = p0 + self.delta(features, climate_pair).to(p0.dtype)
        return torch.where(keep, observed.to(p0.dtype), latent)


def block_masks(h, w, device):
    yy = torch.arange(h, device=device) * 4 // h
    xx = torch.arange(w, device=device) * 4 // w
    index = (yy[:, None] * 4 + xx[None, :]).reshape(-1)
    return (torch.arange(16, device=device)[:, None] == index[None, :]).float()


class COKRCorrection(nn.Module):
    """Observed-conditioned kernel calibration corrector, including registered controls."""

    ARMS = ('cams_fit', 'climate_fit', 'cams_unconditioned', 'cams_no_cv', 'cams_no_aux')

    def __init__(self, arm, stats, latent_stats):
        super().__init__()
        if arm not in self.ARMS:
            raise ValueError(arm)
        self.variant = arm
        self.climate_mode = arm == 'climate_fit'
        mean = list(stats['mean'])
        std = list(stats['std'])
        if self.climate_mode:
            mean[:2] = stats['climate_mean']
            std[:2] = stats['climate_std']
        for name, values in (
                ('mean', mean), ('std', std),
                ('latent_mean', latent_stats['mean']), ('latent_std', latent_stats['std'])):
            self.register_buffer(name, torch.tensor(values)[None, :, None, None].float())
        self.kernel = nn.Sequential(nn.Conv2d(10, 16, 1), nn.GELU(), nn.Conv2d(16, 8, 1))
        self.log_ridge = nn.Parameter(torch.zeros(9))
        self.body = nn.Sequential(
            nn.Conv2d(12, 16, 3, padding=1), nn.GroupNorm(1, 16), nn.GELU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.GroupNorm(1, 16), nn.GELU())
        self.head = nn.Conv2d(16, 25, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def analyse(self, kernel_base, prior, observed, keep):
        n, _, h, w = kernel_base.shape
        rawclimate = kernel_base[:, 4:5] * .3
        x = torch.cat((kernel_base, (prior - rawclimate) / .1), 1)
        phi = self.kernel(x).flatten(2).transpose(1, 2)
        phi = torch.cat((torch.ones_like(phi[:, :, :1]), phi), 2)
        r = (observed - prior).flatten(1)
        k = keep.flatten(1).float()
        den = k.sum(1).clamp_min(1)
        block = block_masks(h, w, x.device)
        weight = block[None] * k[:, None] / den[:, None, None]
        gb = phi[:, None].transpose(-2, -1) @ (weight[:, :, :, None] * phi[:, None])
        bb = ((weight * r[:, None])[:, :, :, None] * phi[:, None]).sum(2)
        g = gb.sum(1)
        b = bb.sum(1)
        ridge = torch.diag_embed((F.softplus(self.log_ridge) + .01).expand(n, -1))
        a = torch.linalg.solve((g + ridge).double(), b.double().unsqueeze(-1)).squeeze(-1).float()
        pred = prior + (phi @ a[:, :, None]).transpose(1, 2).reshape(n, 1, h, w)
        leave = torch.linalg.solve(
            (g[:, None] - gb + ridge[:, None]).double(),
            (b[:, None] - bb).double().unsqueeze(-1)).squeeze(-1).float()
        held = (phi[:, None] * leave[:, :, None]).sum(-1)
        score = ((held - r[:, None]).abs() * weight).sum((1, 2))
        return pred, score, leave

    def forward(self, features, climate_pair, p0, keep, observed, latent,
                kernel_base, prior_cams, prior_climate, return_aux=False):
        prior = prior_climate if self.climate_mode else prior_cams
        if self.variant == 'cams_unconditioned':
            posterior = prior
            score = torch.zeros(features.shape[0], device=features.device)
        else:
            posterior, score, _ = self.analyse(kernel_base, prior, observed, keep)
            if self.variant == 'cams_no_cv':
                score = torch.zeros_like(score)
        if self.climate_mode:
            features = torch.cat((climate_pair, features[:, 2:]), 1)
        context = (features - self.mean) / self.std
        state = (posterior - p0.to(posterior.dtype)) / .1
        reliability = (score[:, None, None, None] / .1).expand_as(state)
        h, w = context.shape[-2:]
        f = torch.cat((context, state, reliability), 1)
        f = deterministic_pool(f, (math.ceil(h / 8), math.ceil(w / 8)))
        coefficient = lift(self.head(self.body(f)), h, w)
        latent = (latent - self.latent_mean) / self.latent_std
        delta = coefficient[:, 24:25] + (coefficient[:, :24] * latent).sum(1, keepdim=True) / math.sqrt(24)
        prediction = torch.where(keep, observed.to(p0.dtype), p0 + delta.to(p0.dtype))
        if return_aux:
            weights = keep.float()
            den = weights.sum((1, 2, 3)).clamp_min(1)
            insample = ((posterior - observed).abs() * weights).sum((1, 2, 3)) / den
            return prediction, score.mean(), insample.mean()
        return prediction


class HOKRGlobal(nn.Module):
    """HOKR without local windows; same global calibration and hidden-only objective."""

    ARMS = ('cams_hidden', 'climate_hidden')

    def __init__(self, arm, stats, latent_stats):
        super().__init__()
        if arm not in self.ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.climate_mode = arm == 'climate_hidden'
        mean = list(stats['mean'])
        std = list(stats['std'])
        if self.climate_mode:
            mean[:2] = stats['climate_mean']
            std[:2] = stats['climate_std']
        for name, values in (
                ('mean', mean), ('std', std),
                ('latent_mean', latent_stats['mean']), ('latent_std', latent_stats['std'])):
            self.register_buffer(name, torch.tensor(values)[None, :, None, None].float())
        self.kernel = nn.Sequential(nn.Conv2d(10, 16, 1), nn.GELU(), nn.Conv2d(16, 8, 1))
        self.log_ridge = nn.Parameter(torch.zeros(9))
        self.body = nn.Sequential(
            nn.Conv2d(12, 16, 3, padding=1), nn.GroupNorm(1, 16), nn.GELU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.GroupNorm(1, 16), nn.GELU())
        self.head = nn.Conv2d(16, 25, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def analyse(self, kernel_base, prior, observed, keep):
        n, _, h, w = kernel_base.shape
        rawclimate = kernel_base[:, 4:5] * .3
        x = torch.cat((kernel_base, (prior - rawclimate) / .1), 1)
        phi = self.kernel(x).flatten(2).transpose(1, 2)
        phi = torch.cat((torch.ones_like(phi[:, :, :1]), phi), 2)
        r = (observed - prior).flatten(1)
        k = keep.flatten(1).float()
        den = k.sum(1).clamp_min(1)
        block = block_masks(h, w, x.device)
        weight = block[None] * k[:, None] / den[:, None, None]
        gb = phi[:, None].transpose(-2, -1) @ (weight[:, :, :, None] * phi[:, None])
        bb = ((weight * r[:, None])[:, :, :, None] * phi[:, None]).sum(2)
        g = gb.sum(1)
        b = bb.sum(1)
        ridge = torch.diag_embed((F.softplus(self.log_ridge) + .01).expand(n, -1))
        a = torch.linalg.solve((g + ridge).double(), b.double().unsqueeze(-1)).squeeze(-1).float()
        pred = prior + (phi @ a[:, :, None]).transpose(1, 2).reshape(n, 1, h, w)
        leave = torch.linalg.solve(
            (g[:, None] - gb + ridge[:, None]).double(),
            (b[:, None] - bb).double().unsqueeze(-1)).squeeze(-1).float()
        held = (phi[:, None] * leave[:, :, None]).sum(-1)
        score = ((held - r[:, None]).abs() * weight).sum((1, 2))
        return pred, score, leave

    def forward(self, features, climate_pair, p0, keep, observed, latent,
                kernel_base, prior_cams, prior_climate, return_aux=False):
        prior = prior_climate if self.climate_mode else prior_cams
        posterior, score, _ = self.analyse(kernel_base, prior, observed, keep)
        if self.climate_mode:
            features = torch.cat((climate_pair, features[:, 2:]), 1)
        context = (features - self.mean) / self.std
        state = (posterior - p0.to(posterior.dtype)) / .1
        reliability = (score[:, None, None, None] / .1).expand_as(state)
        h, w = context.shape[-2:]
        f = torch.cat((context, state, reliability), 1)
        f = deterministic_pool(f, (math.ceil(h / 8), math.ceil(w / 8)))
        coefficient = lift(self.head(self.body(f)), h, w)
        latent = (latent - self.latent_mean) / self.latent_std
        delta = coefficient[:, 24:25] + (coefficient[:, :24] * latent).sum(1, keepdim=True) / math.sqrt(24)
        prediction = torch.where(keep, observed.to(p0.dtype), p0 + delta.to(p0.dtype))
        if return_aux:
            weights = keep.float()
            den = weights.sum((1, 2, 3)).clamp_min(1)
            insample = ((posterior - observed).abs() * weights).sum((1, 2, 3)) / den
            return prediction, score.mean(), insample.mean()
        return prediction


class HOKRHier(HOKRGlobal):
    """HOKR with 16 local calibration windows; same hidden-only objective."""

    def __init__(self, arm, stats, latent_stats):
        super().__init__(arm, stats, latent_stats)
        self.local_log_ridge = nn.Parameter(torch.zeros(9))
        self.local_gain = nn.Parameter(torch.ones(()))

    def analyse(self, kernel_base, prior, observed, keep):
        pred, score, leave = super().analyse(kernel_base, prior, observed, keep)
        n, _, h, w = prior.shape
        x = torch.cat((kernel_base, (prior - kernel_base[:, 4:5] * .3) / .1), 1)
        phi = self.kernel(x).flatten(2).transpose(1, 2)
        phi = torch.cat((torch.ones_like(phi[:, :, :1]), phi), 2)
        yy = (torch.arange(h, device=x.device, dtype=x.dtype) + .5) / h
        xx = (torch.arange(w, device=x.device, dtype=x.dtype) + .5) / w
        centres = torch.tensor([.125, .375, .625, .875], device=x.device, dtype=x.dtype)
        wy = torch.exp(-.5 * ((yy[None] - centres[:, None]) / .2) ** 2)
        wx = torch.exp(-.5 * ((xx[None] - centres[:, None]) / .2) ** 2)
        window = (wy[:, None, :, None] * wx[None, :, None, :]).reshape(16, h * w)
        window = window / window.sum(0, keepdim=True)
        local_weight = window[None] * keep.flatten(1)[:, None].float()
        mass = local_weight.sum(2)
        local_weight = local_weight / mass.clamp_min(1)[:, :, None]
        gram = phi[:, None].transpose(-2, -1) @ (local_weight[:, :, :, None] * phi[:, None])
        residual = (observed - pred).flatten(1)
        rhs = (phi[:, None] * (local_weight * residual[:, None])[:, :, :, None]).sum(2)
        precision = (F.softplus(self.local_log_ridge) + .01)[None, None] * (
            1 + 20 / mass.clamp_min(1))[:, :, None]
        coeff = torch.linalg.solve(
            (gram + torch.diag_embed(precision)).double(),
            rhs.double().unsqueeze(-1)).squeeze(-1).float()
        blended = (window[None, :, :, None] * coeff[:, :, None, :]).sum(1)
        delta = (phi * blended).sum(2).reshape(n, 1, h, w)
        return pred + self.local_gain * delta, score, leave


def build_corrector(arm, stats, latent_stats):
    if arm in OSLR_ARMS:
        return OSLRCorrection(arm, stats)
    if arm in ('cams_fit', 'climate_fit', 'cams_unconditioned', 'cams_no_cv', 'cams_no_aux'):
        # cams_no_aux keeps the full COKR model; only the training loss omits the
        # visible-point auxiliary term, so all parameters remain present.
        model_arm = 'cams_fit' if arm in ('cams_no_aux',) else arm
        return COKRCorrection(model_arm, stats, latent_stats)
    if arm in ('cams_hidden', 'climate_hidden'):
        return HOKRHier(arm, stats, latent_stats)
    if arm == 'cams_hidden_global':
        return HOKRGlobal('cams_hidden', stats, latent_stats)
    if arm == 'climate_hidden_global':
        return HOKRGlobal('climate_hidden', stats, latent_stats)
    raise ValueError(arm)
