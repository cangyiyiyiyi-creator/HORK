"""Shared masking and linear-column aggregation. No model/target dependencies."""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F


def random_block_mask(h, w, frac, rng, block=12):
    """Visible=True; complete square blocks, at most one block of overshoot.

    The reported realized fraction, not just the requested fraction, is part of
    the protocol. Block origins include the final row/column. At frac=0/1 the
    answer is exact. Keeping the last block intact avoids scattered pixel cuts.
    """
    if h < 1 or w < 1 or block < 1 or not 0 <= frac <= 1:
        raise ValueError("Invalid mask dimensions/fraction")
    vis = np.ones((h, w), dtype=bool)
    target = int(round(frac * h * w))
    if target == h * w:
        return ~vis
    bh, bw = min(block, h), min(block, w)
    missing = 0
    for _ in range(max(10000, h * w * 10)):
        if missing >= target:
            return vis
        i = int(rng.integers(h - bh + 1))
        j = int(rng.integers(w - bw + 1))
        tile = vis[i:i + bh, j:j + bw]
        missing += int(tile.sum())
        tile[:] = False
    raise RuntimeError("Mask did not reach requested coverage")


def row_weights(x, lat=None):
    if lat is None:
        return torch.ones_like(x)
    lat = torch.as_tensor(lat, dtype=x.dtype, device=x.device)
    if lat.ndim == 1:
        lat = lat[None]
    if lat.shape[-1] != x.shape[-2] or lat.shape[0] not in (1, x.shape[0]):
        raise ValueError("Latitude does not match field")
    return torch.cos(torch.deg2rad(lat)).clamp_min(1e-6)[:, None, :, None].expand_as(x)


def linear_area_mean(x, scale, lat=None):
    """NaN-aware area mean in *linear* units on a regular lat/lon grid."""
    if x.ndim != 4 or scale < 1 or any(n % scale for n in x.shape[-2:]):
        raise ValueError("Expected BCHW with dimensions divisible by scale")
    valid = torch.isfinite(x)
    weights = row_weights(x, lat) * valid
    numerator = F.avg_pool2d(torch.where(valid, x, 0.0) * weights, scale)
    denominator = F.avg_pool2d(weights, scale)
    result = numerator / denominator.clamp_min(1e-12)
    return torch.where(denominator > 0, result, torch.full_like(result, float("nan")))


def project_log_to_linear_mean(log_field, coarse_linear, scale, lat=None):
    """Positive multiplicative projection to a known linear area mean.

    This is an observation-consistency operation, not a cross-sensor physical
    identity. Invalid/nonpositive coarse observations impose no constraint.
    Stable weighted log-sum-exp avoids exponent overflow during projection.
    """
    b, c, h, w = log_field.shape
    if h % scale or w % scale or coarse_linear.shape != (b, c, h // scale, w // scale):
        raise ValueError("Coarse/fine grid mismatch")
    weights = row_weights(log_field, lat)
    def blocks(z):
        return z.reshape(b, c, h // scale, scale, w // scale, scale).permute(0, 1, 2, 4, 3, 5).flatten(-2)
    lnw = blocks(weights).log()
    log_mean = (torch.logsumexp(blocks(log_field) * math.log(10) + lnw, -1)
                - torch.logsumexp(lnw, -1)) / math.log(10)
    good = torch.isfinite(coarse_linear) & (coarse_linear > 0)
    safe_target = torch.where(good, coarse_linear, torch.ones_like(coarse_linear))
    shift = torch.where(good, safe_target.log10() - log_mean, torch.zeros_like(log_mean))
    return log_field + F.interpolate(shift, size=(h, w), mode="nearest")


def aligned_origin(length, patch, scale, rng):
    if patch > length or patch % scale:
        raise ValueError("Patch must fit and be divisible by scale")
    return int(rng.integers((length - patch) // scale + 1)) * scale


def blend_linear_observations(coarse, fine, weight):
    """Blend available positive observations; no hidden-target fallback."""
    if not 0 <= weight <= 1:
        raise ValueError("Blend weight must be in [0,1]")
    if weight == 0:
        return coarse
    vc = torch.isfinite(coarse) & (coarse > 0)
    vf = torch.isfinite(fine) & (fine > 0)
    c = torch.where(vc, coarse, torch.zeros_like(coarse))
    f = torch.where(vf, fine, torch.zeros_like(fine))
    both = (1-weight)*c + weight*f
    return torch.where(vc & vf, both, torch.where(vf, fine, coarse))
