"""Method components for the Q1-oriented v3 experiments.

This module extends the user's MST-HF idea in four testable directions:

* wind-aligned causal history rather than unaligned temporal stacking;
* counterfactual supervision of the UniformFusion-inspired router;
* group-DRO over observable regimes, adapted from the user's MCB idea;
* heteroscedastic prediction followed by split-conformal calibration.

Target values are used by auxiliary losses only.  They never enter the router
features or any inference-time feature.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np
from scipy.ndimage import map_coordinates
import torch
from torch import nn
import torch.nn.functional as F

from research_v2.daily_temporal_benchmark import InputUNet
from research_v2.multiyear_method import SEASON_CHANNELS, SPATIAL_CHANNELS, TEMPORAL_CHANNELS


WIND_CHANNELS = 12


def wind_warp(
    value: np.ndarray,
    valid: np.ndarray,
    u_ms: np.ndarray,
    v_ms: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    elapsed_seconds: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Advect a previous field to the target grid with backward trajectories.

    ``u_ms`` and ``v_ms`` are interval-mean eastward/northward winds.  At every
    destination pixel the routine samples the earlier field at the upwind
    source location.  Values are normalized by the warped validity field so
    missing source pixels cannot be interpreted as zeros.
    """
    value = np.asarray(value, dtype=np.float64)
    valid = np.asarray(valid, dtype=np.float64)
    u_ms = np.asarray(u_ms, dtype=np.float64)
    v_ms = np.asarray(v_ms, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    if value.shape != (len(lat), len(lon)):
        raise ValueError("value shape must equal (len(lat), len(lon))")
    if valid.shape != value.shape or u_ms.shape != value.shape or v_ms.shape != value.shape:
        raise ValueError("value, valid, u_ms and v_ms must share a shape")
    if len(lat) < 2 or len(lon) < 2:
        raise ValueError("wind warping requires at least a 2x2 grid")

    lat_grid, lon_grid = np.meshgrid(lat, lon, indexing="ij")
    source_lat = lat_grid - v_ms * float(elapsed_seconds) / 111_320.0
    metres_per_lon_degree = 111_320.0 * np.maximum(np.cos(np.deg2rad(lat_grid)), 0.1)
    source_lon = lon_grid - u_ms * float(elapsed_seconds) / metres_per_lon_degree
    row = (source_lat - lat[0]) / float(lat[1] - lat[0])
    col = (source_lon - lon[0]) / float(lon[1] - lon[0])
    coords = np.stack((row, col))
    numerator = map_coordinates(np.where(valid > 0, value, 0.0), coords, order=1,
                                mode="constant", cval=0.0)
    support = map_coordinates(valid, coords, order=1, mode="constant", cval=0.0)
    warped = np.divide(numerator, support, out=np.zeros_like(numerator), where=support > 1e-4)
    return warped.astype(np.float32), np.clip(support, 0.0, 1.0).astype(np.float32)


def make_wind_channels(
    field: np.ndarray,
    u10: np.ndarray,
    v10: np.ndarray,
    day: int,
    lat: np.ndarray,
    lon: np.ndarray,
    fallback_log: np.ndarray,
    lags: Sequence[int] = (1, 3, 7, 14),
) -> np.ndarray:
    """Build causal, wind-aligned value/support pairs plus current wind state.

    Wind fields for each interval are averaged over the source-to-target
    window.  No target-day NO2 value is read.
    """
    if tuple(lags) != (1, 3, 7, 14):
        raise ValueError("v1 uses fixed lags (1, 3, 7, 14) so channel semantics stay frozen")
    channels: list[np.ndarray] = []
    for lag in lags:
        source = day - lag
        if source < 0:
            channels.extend((np.asarray(fallback_log, np.float32), np.zeros_like(fallback_log, np.float32)))
            continue
        prior = np.asarray(field[source])
        good = np.isfinite(prior) & (prior > 0)
        prior_log = np.where(good, np.log10(np.maximum(prior, 1e-12)), 0.0)
        mean_u = np.nanmean(u10[source:day], axis=0)
        mean_v = np.nanmean(v10[source:day], axis=0)
        mean_u = np.nan_to_num(mean_u, nan=0.0)
        mean_v = np.nan_to_num(mean_v, nan=0.0)
        warped, support = wind_warp(prior_log, good, mean_u, mean_v, lat, lon, lag * 86_400.0)
        warped = np.where(support > 1e-4, warped, fallback_log).astype(np.float32)
        channels.extend((warped, support))
    current_u = np.nan_to_num(u10[max(0, day - 1)], nan=0.0)
    current_v = np.nan_to_num(v10[max(0, day - 1)], nan=0.0)
    speed = np.sqrt(current_u ** 2 + current_v ** 2)
    channels.extend((np.clip(current_u / 15.0, -2, 2).astype(np.float32),
                     np.clip(current_v / 15.0, -2, 2).astype(np.float32),
                     np.clip(speed / 15.0, 0, 2).astype(np.float32),
                     np.isfinite(u10[max(0, day - 1)] + v10[max(0, day - 1)]).astype(np.float32)))
    return np.stack(channels).astype(np.float32)


class Q1HeterogeneousFusion(nn.Module):
    """MST-HF with wind context, counterfactual routing and scale output."""

    def __init__(self, wind_channels: int = WIND_CHANNELS, support_channels: int = 0):
        super().__init__()
        width = 12
        self.wind_channels = int(wind_channels)
        self.support_channels = int(support_channels)
        if self.support_channels < 0:
            raise ValueError("support_channels must be non-negative")
        spatial_channels = SPATIAL_CHANNELS + self.support_channels
        self.spatial = InputUNet(spatial_channels + SEASON_CHANNELS, width, base=16, depth=3)
        self.temporal = InputUNet(TEMPORAL_CHANNELS + SEASON_CHANNELS + self.wind_channels,
                                  width, base=16, depth=3)
        self.spatial_head = nn.Conv2d(width, 1, 1)
        self.temporal_head = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.spatial_head.weight); nn.init.zeros_(self.spatial_head.bias)
        nn.init.zeros_(self.temporal_head.weight); nn.init.zeros_(self.temporal_head.bias)
        gate_channels = spatial_channels + TEMPORAL_CHANNELS + SEASON_CHANNELS + self.wind_channels + 6
        self.gate_features = nn.Sequential(
            nn.Conv2d(gate_channels, 24, 3, padding=1), nn.GELU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.GELU())
        self.gate_head = nn.Conv2d(24, 3, 1)
        self.scale_head = nn.Conv2d(24, 1, 1)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.scale_head.weight)
        with torch.no_grad():
            self.gate_head.bias.copy_(torch.log(torch.tensor([0.35, 0.45, 0.20])))
            self.scale_head.bias.fill_(math.log(math.expm1(0.08)))

    def forward(self, xs, xt, xc, xw):
        expected_spatial = SPATIAL_CHANNELS + self.support_channels
        if xs.shape[1] != expected_spatial:
            raise ValueError(f"expected {expected_spatial} spatial channels, got {xs.shape[1]}")
        if xw.shape[1] != self.wind_channels:
            raise ValueError(f"expected {self.wind_channels} wind channels, got {xw.shape[1]}")
        base = xs[:, :1]
        seasonal = xc[:, 2:3]
        spatial_features = self.spatial(torch.cat((xs, xc), 1))
        temporal_features = self.temporal(torch.cat((xt, xc, xw), 1))
        spatial = base + 0.08 * torch.tanh(self.spatial_head(spatial_features))
        temporal = xc[:, 1:2] + 0.15 * torch.tanh(self.temporal_head(temporal_features))
        experts = torch.cat((spatial, temporal, seasonal), 1)
        disagreements = torch.cat(((spatial-temporal).abs(), (spatial-seasonal).abs(),
                                   (temporal-seasonal).abs()), 1)
        gate_input = torch.cat((xs, xt, xc, xw, experts, disagreements), 1)
        features = self.gate_features(gate_input)
        weights = torch.softmax(self.gate_head(features), 1)
        prediction = (weights * experts).sum(1, keepdim=True)
        scale = F.softplus(self.scale_head(features)) + 1e-3
        observed = xs[:, 1:2] > 0.5
        prediction = torch.where(observed, base, prediction)
        scale = torch.where(observed, torch.full_like(scale, 1e-3), scale)
        experts = torch.where(observed, base.expand_as(experts), experts)
        return prediction, scale, weights, experts


def counterfactual_router_loss(weights, experts, target, mask, temperature: float = 0.03):
    """Teach the router which expert would have minimized hidden-pixel error."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    errors = (experts - target).abs()
    oracle = torch.softmax(-errors.detach() / float(temperature), dim=1)
    cross_entropy = -(oracle * torch.log(weights.clamp_min(1e-8))).sum(1, keepdim=True)
    loss = cross_entropy[mask].mean()
    oracle_choice = oracle.argmax(1)
    router_choice = weights.argmax(1)
    accuracy = (oracle_choice[mask[:, 0]] == router_choice[mask[:, 0]]).float().mean()
    return loss, {"router_oracle_agreement": accuracy.detach(), "oracle": oracle.detach()}


def laplace_nll(prediction, scale, target, mask, weights: torch.Tensor | None = None):
    value = (prediction-target).abs() / scale + torch.log(2.0*scale)
    selected = value[mask]
    if weights is not None:
        selected_weight = weights[mask].clamp_min(0.0)
        return (selected*selected_weight).sum() / selected_weight.sum().clamp_min(1e-8)
    return selected.mean()


class GroupDRO:
    """Exponentiated-gradient worst-group objective for MCB-style regimes."""

    def __init__(self, number_of_groups: int, eta: float = 0.05, device: str = "cpu"):
        if number_of_groups < 1:
            raise ValueError("number_of_groups must be positive")
        self.eta = float(eta)
        self.weights = torch.full((number_of_groups,), 1.0/number_of_groups, device=device)

    def __call__(self, error: torch.Tensor, mask: torch.Tensor,
                 group_masks: Iterable[torch.Tensor]):
        losses = []
        present = []
        for index, group in enumerate(group_masks):
            selected = mask & group
            if selected.any():
                losses.append(error[selected].mean())
                present.append(index)
        if not losses:
            raise ValueError("no group contains a selected pixel")
        vector = torch.stack(losses)
        ids = torch.as_tensor(present, dtype=torch.long, device=vector.device)
        with torch.no_grad():
            self.weights[ids] *= torch.exp(self.eta * vector.detach())
            self.weights /= self.weights.sum()
        active = self.weights[ids]
        active = active / active.sum()
        return (active * vector).sum(), {"group_losses": vector.detach(),
                                         "group_weights": self.weights.detach().clone()}


def stabilized_ipw(probability: torch.Tensor, selected: torch.Tensor,
                   marginal: float | None = None, clip: tuple[float, float] = (0.25, 4.0)):
    """Return stabilized inverse-observation weights for selected labels."""
    probability = probability.clamp(0.02, 0.98)
    if marginal is None:
        marginal_tensor = selected.float().mean().detach()
    else:
        marginal_tensor = torch.as_tensor(float(marginal), device=probability.device)
    weights = marginal_tensor / probability
    return torch.where(selected, weights.clamp(*clip), torch.zeros_like(weights))


@dataclass(frozen=True)
class ConformalCalibration:
    quantile: float
    nominal_coverage: float
    sample_count: int
    standardized: bool


def fit_conformal_calibration(target: np.ndarray, prediction: np.ndarray,
                              scale: np.ndarray | None = None,
                              coverage: float = 0.90) -> ConformalCalibration:
    target = np.asarray(target, float)
    prediction = np.asarray(prediction, float)
    score = np.abs(target-prediction)
    standardized = scale is not None
    if standardized:
        score = score / np.maximum(np.asarray(scale, float), 1e-6)
    score = score[np.isfinite(score)]
    if len(score) == 0:
        raise ValueError("calibration set has no finite residual")
    level = min(1.0, math.ceil((len(score)+1)*coverage)/len(score))
    quantile = float(np.quantile(score, level, method="higher"))
    return ConformalCalibration(quantile, float(coverage), int(len(score)), standardized)


def conformal_interval(prediction: np.ndarray, calibration: ConformalCalibration,
                       scale: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    prediction = np.asarray(prediction, float)
    if calibration.standardized:
        if scale is None:
            raise ValueError("standardized calibration requires scale")
        width = calibration.quantile * np.maximum(np.asarray(scale, float), 1e-6)
    else:
        width = calibration.quantile
    return prediction-width, prediction+width
