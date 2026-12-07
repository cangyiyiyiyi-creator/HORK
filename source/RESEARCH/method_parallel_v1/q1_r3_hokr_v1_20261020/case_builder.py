"""R3 input adapter: rebuild the v1 formal case for an arbitrary visible set.

Copied verbatim from `research_v2.multiyear_method.make_multiyear_case` (the exact
function the frozen v1 `prepare()` uses), from `prepare_inputs(...)` onwards, with
`keep` lifted to a parameter.  The frozen `prepare()` is NOT modified.

Identity contract: calling `build_case(..., keep=<valid & donor_visible>)` must be
bit-identical to `make_multiyear_case(...)`.  `selftest_identity.py` enforces it.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_v2.multiyear_method import (  # noqa: E402
    _last_seven, _local_observed_shift, _weighted_history, prepare_inputs,
)


def build_case(field, count, qa, cloud, dates, lat, lon, climatology,
               day: int, donor_day: int, keep=None):
    target = field[day]
    valid = np.isfinite(target) & (target > 0)
    if keep is None:
        donor_visible = np.isfinite(field[donor_day]) & (field[donor_day] > 0)
        keep = valid & donor_visible
    keep = np.asarray(keep, bool) & valid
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
    weekday = (int(date.astype(int)) + 3) % 7
    weekly = 2 * np.pi * weekday / 7.0
    xc = np.stack((climate, adjusted_climate, regional_climate,
                   np.full_like(base, np.sin(annual)), np.full_like(base, np.cos(annual)),
                   np.full_like(base, np.sin(weekly)), np.full_like(base, np.cos(weekly)),
                   np.full_like(base, global_shift), np.full_like(base, visible_fraction))).astype(np.float32)

    y = np.zeros_like(target, dtype=np.float32)
    y[valid] = np.log10(target[valid])
    keep_standard = valid & (np.isfinite(field[donor_day]) & (field[donor_day] > 0))
    return dict(
        xs=torch.from_numpy(xs), xt=torch.from_numpy(xt), xc=torch.from_numpy(xc),
        y=torch.from_numpy(y[None]), miss=torch.from_numpy(miss[None]),
        keep=keep, valid=valid, linear=target, base=base,
        climate=regional_climate.astype(np.float32),
        trend=xt[11].astype(np.float32), date=str(dates[day]),
        donor_date=str(dates[donor_day]),
        split="r3", target_coverage=float(valid.mean()),
        visible_fraction=visible_fraction,
        hidden_fraction=float(miss.sum() / valid.sum()),
        matches_standard=bool(np.array_equal(keep, keep_standard)),
    )
