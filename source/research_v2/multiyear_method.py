"""Multi-year causal NO2 reconstruction components.

This module adapts two ideas from the user's earlier projects without copying
their classification modules:

* UniformFusion -> reliability-constrained fusion of genuinely heterogeneous
  seasonal, spatial and temporal experts.
* MCB-U-Xray -> balanced reconstruction risk across observation, pollution
  anomaly and temporal-change regimes.

All target-day features are built only from the artificially visible pixels.
Temporal features use previous calendar days only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import uniform_filter
from torch import nn
import torch.nn.functional as F

from research_v2.benchmark import prepare_inputs
from research_v2.daily_temporal_benchmark import InputUNet


SEASON_CHANNELS = 9
SPATIAL_CHANNELS = 8
TEMPORAL_CHANNELS = 26


def calendar_design(dates: np.ndarray, reference_year: float = 2023.0,
                    include_trend: bool = True) -> np.ndarray:
    dates = np.asarray(dates).astype("datetime64[D]")
    years = dates.astype("datetime64[Y]")
    year_number = years.astype(int) + 1970
    day = (dates - years).astype(int).astype(np.float64)
    year_length = ((years + np.timedelta64(1, "Y")) - years).astype("timedelta64[D]").astype(float)
    angle = 2.0 * np.pi * day / year_length
    columns = [np.ones(len(dates)), np.sin(angle), np.cos(angle),
               np.sin(2 * angle), np.cos(2 * angle)]
    if include_trend:
        columns.append((year_number - float(reference_year)) / 2.0)
    return np.column_stack(columns).astype(np.float64)


@dataclass
class HarmonicClimatology:
    coefficients: np.ndarray
    include_trend: bool
    reference_year: float

    def predict(self, dates: np.ndarray) -> np.ndarray:
        design = calendar_design(dates, self.reference_year, self.include_trend)
        result = np.einsum("tk,khw->thw", design, self.coefficients, optimize=True)
        return result.astype(np.float32)


def fit_harmonic_climatology(field: np.ndarray, dates: np.ndarray, train: np.ndarray,
                             count: np.ndarray | None = None, include_trend: bool = True,
                             ridge: float = 1.0) -> HarmonicClimatology:
    """Fit annual/semiannual harmonics independently per pixel with ridge.

    Only positive, observed training values enter the fit. Observation counts
    are capped so repeat points improve reliability without allowing dense days
    to dominate the multi-year seasonal signal.
    """
    dates = np.asarray(dates)
    train = np.asarray(train, dtype=bool)
    train_years = dates[train].astype("datetime64[Y]").astype(int) + 1970
    reference = float(np.mean(np.unique(train_years)))
    design = calendar_design(dates[train], reference, include_trend)
    values = np.asarray(field[train], dtype=np.float64)
    good = np.isfinite(values) & (values > 0)
    target = np.where(good, np.log10(np.maximum(values, 1e-12)), 0.0)
    if count is None:
        weights = good.astype(np.float64)
    else:
        weights = good * np.sqrt(np.clip(np.asarray(count[train], dtype=np.float64), 1.0, 9.0))
    # pkl and pk normal equations retain the independent pixel systems.
    normal = np.einsum("tk,tl,tp->pkl", design, design, weights.reshape(len(design), -1), optimize=True)
    rhs = np.einsum("tk,tp->pk", design, (weights * target).reshape(len(design), -1), optimize=True)
    penalty = np.eye(design.shape[1], dtype=np.float64) * float(ridge)
    penalty[0, 0] = 1e-4
    normal += penalty[None]
    coefficients = np.linalg.solve(normal, rhs[..., None])[..., 0]
    coefficients = coefficients.T.reshape(design.shape[1], *field.shape[1:])
    return HarmonicClimatology(coefficients.astype(np.float32), include_trend, reference)


def _weighted_history(field: np.ndarray, day: int, fallback: np.ndarray,
                      scales=(3, 7, 14, 30, 60)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    start = max(0, day - 60)
    history = np.asarray(field[start:day], dtype=np.float64)
    if len(history) < 60:
        history = np.concatenate((np.full((60-len(history), *field.shape[1:]), np.nan), history))
    good = np.isfinite(history) & (history > 0)
    logs = np.where(good, np.log10(np.maximum(history, 1e-12)), 0.0)
    lags = np.arange(60, 0, -1, dtype=np.float64)[:, None, None]
    channels = []
    means = {}
    for scale in scales:
        kernel = np.exp(-lags / float(scale))
        weighted = kernel * good
        denominator = weighted.sum(0)
        mean = np.divide((weighted * logs).sum(0), denominator,
                         out=np.asarray(fallback, dtype=np.float64).copy(), where=denominator > 0)
        availability = denominator / kernel.sum()
        channels.extend((mean.astype(np.float32), availability.astype(np.float32)))
        means[scale] = mean
    recent_lag = np.where(good, lags, np.inf).min(0)
    recency = np.where(np.isfinite(recent_lag), np.exp(-recent_lag / 14.0), 0.0)
    trend = np.clip(means[7] - means[30], -0.3, 0.3) / 0.3
    return np.stack(channels + [recency.astype(np.float32), trend.astype(np.float32)]), logs, good


def _last_seven(logs: np.ndarray, good: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    values = logs[-7:]
    masks = good[-7:]
    values = np.where(masks, values, fallback[None])
    return np.concatenate((values, masks.astype(np.float32)), axis=0).astype(np.float32)


def _local_observed_shift(observed_residual: np.ndarray, keep: np.ndarray, size: int) -> np.ndarray:
    numerator = uniform_filter(np.where(keep, observed_residual, 0.0), size=size, mode="nearest")
    denominator = uniform_filter(keep.astype(np.float64), size=size, mode="nearest")
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-6)


def make_multiyear_case(field, count, qa, cloud, dates, lat, lon, climatology,
                        day: int, donor_day: int | None, split: str):
    target = field[day]
    valid = np.isfinite(target) & (target > 0)
    if donor_day is None:
        if split != "inference":
            raise ValueError("donor_day=None is only valid for true-gap inference")
        keep = valid.copy()
        miss = ~valid
        if keep.sum() < 50:
            return None
    else:
        donor_visible = np.isfinite(field[donor_day]) & (field[donor_day] > 0)
        keep = valid & donor_visible
        miss = valid & ~keep
        if keep.sum() < 50 or miss.sum() < 50:
            return None
    prepared = prepare_inputs(np.where(keep, target, np.nan), lat, lon)
    base = prepared["base"]
    climate = np.asarray(climatology[day], dtype=np.float32)
    observed_log = np.zeros_like(target, dtype=np.float32)
    observed_log[keep] = np.log10(target[keep])
    residual = observed_log - climate
    global_shift = float(np.clip(np.median(residual[keep]), -0.3, 0.3))
    local21 = np.clip(_local_observed_shift(residual, keep, 21), -0.3, 0.3)
    local51 = np.clip(_local_observed_shift(residual, keep, 51), -0.3, 0.3)
    adjusted_climate = climate + global_shift
    regional_climate = climate + 0.65 * local21 + 0.35 * local51

    distance_score = np.exp(-prepared["distance_km"] / 30.0).astype(np.float32)
    mask_tensor = torch.from_numpy(keep.astype(np.float32))[None, None]
    support = F.avg_pool2d(mask_tensor, 9, stride=1, padding=4)[0, 0].numpy()
    quality = np.where(keep & np.isfinite(qa[day]), qa[day], 0.0)
    cloud_value = np.where(keep & np.isfinite(cloud[day]), cloud[day] / 100.0, 0.0)
    point_count = np.where(keep, np.log1p(count[day]) / math.log(10.0), 0.0)
    visible_fraction = float(keep.mean())
    xs = np.stack((base, keep.astype(np.float32), distance_score, support,
                   quality, cloud_value, point_count,
                   np.full_like(base, visible_fraction))).astype(np.float32)

    history_summary, history_logs, history_good = _weighted_history(field, day, adjusted_climate)
    last7 = _last_seven(history_logs, history_good, adjusted_climate)
    xt = np.concatenate((history_summary, last7), axis=0).astype(np.float32)

    date = np.datetime64(dates[day])
    year_start = date.astype("datetime64[Y]")
    year_length = ((year_start + np.timedelta64(1, "Y")) - year_start).astype("timedelta64[D]").astype(float)
    doy = (date - year_start).astype(int)
    annual = 2 * np.pi * float(doy) / float(year_length)
    # 1970-01-01 was Thursday; Monday=0.
    weekday = (int(date.astype(int)) + 3) % 7
    weekly = 2 * np.pi * weekday / 7.0
    xc = np.stack((climate, adjusted_climate, regional_climate,
                   np.full_like(base, np.sin(annual)), np.full_like(base, np.cos(annual)),
                   np.full_like(base, np.sin(weekly)), np.full_like(base, np.cos(weekly)),
                   np.full_like(base, global_shift), np.full_like(base, visible_fraction))).astype(np.float32)

    y = np.zeros_like(target, dtype=np.float32)
    y[valid] = np.log10(target[valid])
    return dict(xs=torch.from_numpy(xs), xt=torch.from_numpy(xt), xc=torch.from_numpy(xc),
                y=torch.from_numpy(y[None]), miss=torch.from_numpy(miss[None]),
                keep=keep, valid=valid, linear=target, base=base,
                climate=regional_climate.astype(np.float32),
                trend=xt[11].astype(np.float32), date=str(dates[day]),
                donor_date=str(dates[donor_day]) if donor_day is not None else None,
                split=split,
                target_coverage=float(valid.mean()), visible_fraction=visible_fraction,
                hidden_fraction=(float(miss.mean()) if donor_day is None
                                 else float(miss.sum()/valid.sum())))


class MultiYearHeterogeneousFusion(nn.Module):
    """Seasonal, spatial and temporal experts with reliability-only routing."""
    def __init__(self):
        super().__init__()
        width = 12
        self.spatial = InputUNet(SPATIAL_CHANNELS + SEASON_CHANNELS, width, base=16, depth=3)
        self.temporal = InputUNet(TEMPORAL_CHANNELS + SEASON_CHANNELS, width, base=16, depth=3)
        self.spatial_head = nn.Conv2d(width, 1, 1)
        self.temporal_head = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.spatial_head.weight); nn.init.zeros_(self.spatial_head.bias)
        nn.init.zeros_(self.temporal_head.weight); nn.init.zeros_(self.temporal_head.bias)
        # Gate inputs contain observable evidence, calendar/climatology fields,
        # candidates and their disagreements. Hidden target values never enter.
        gate_channels = SPATIAL_CHANNELS + TEMPORAL_CHANNELS + SEASON_CHANNELS + 6
        self.gate = nn.Sequential(
            nn.Conv2d(gate_channels, 24, 3, padding=1), nn.GELU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.GELU(), nn.Conv2d(24, 3, 1))
        nn.init.zeros_(self.gate[-1].weight)
        with torch.no_grad():
            self.gate[-1].bias.copy_(torch.log(torch.tensor([0.35, 0.45, 0.20])))

    def forward(self, xs, xt, xc, return_experts=False):
        base = xs[:, :1]
        seasonal = xc[:, 2:3]
        spatial_features = self.spatial(torch.cat((xs, xc), 1))
        temporal_features = self.temporal(torch.cat((xt, xc), 1))
        spatial = base + 0.08 * torch.tanh(self.spatial_head(spatial_features))
        temporal = xc[:, 1:2] + 0.15 * torch.tanh(self.temporal_head(temporal_features))
        experts = torch.cat((spatial, temporal, seasonal), 1)
        disagreements = torch.cat(((spatial-temporal).abs(), (spatial-seasonal).abs(),
                                   (temporal-seasonal).abs()), 1)
        gate_input = torch.cat((xs, xt, xc, experts, disagreements), 1)
        weights = torch.softmax(self.gate(gate_input), 1)
        prediction = (weights * experts).sum(1, keepdim=True)
        prediction = torch.where(xs[:, 1:2] > 0.5, base, prediction)
        if return_experts:
            experts = torch.where(xs[:, 1:2] > 0.5, base.expand_as(experts), experts)
            return prediction, weights, experts
        return prediction, weights


def mcb_scenario_loss(prediction, target, mask, climate, trend, coverage,
                      anchor, scenario_weight=0.15, guard_weight=0.05,
                      anomaly_threshold=0.08, trend_threshold=0.08):
    """Balance errors across three observable/physical regime axes."""
    error = (prediction - target).abs()
    plain = error[mask].mean()
    anomaly = target - climate
    axes = [
        (coverage < .25, (coverage >= .25) & (coverage < .50), coverage >= .50),
        (anomaly < -anomaly_threshold, anomaly.abs() <= anomaly_threshold,
         anomaly > anomaly_threshold),
        (trend < -trend_threshold, trend.abs() <= trend_threshold,
         trend > trend_threshold),
    ]
    balanced_axes = []
    group_values = []
    for groups in axes:
        present = []
        for group in groups:
            selected = mask & group
            if selected.any():
                value = error[selected].mean()
                present.append(value)
                group_values.append(value.detach())
        if present:
            balanced_axes.append(torch.stack(present).mean())
    balanced = torch.stack(balanced_axes).mean() if balanced_axes else plain
    anchor_error = (anchor-target).abs().detach()
    guard = F.relu(error-anchor_error)[mask].mean()
    loss = plain + float(scenario_weight) * (balanced-plain) + float(guard_weight) * guard
    diagnostics = dict(plain=plain.detach(), balanced=balanced.detach(), guard=guard.detach(),
                       worst=torch.stack(group_values).max() if group_values else plain.detach())
    return loss, diagnostics
