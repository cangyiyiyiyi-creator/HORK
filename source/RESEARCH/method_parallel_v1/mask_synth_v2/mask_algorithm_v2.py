"""Common-scoring-set mask algorithm **v2** — 修掉预注册 §8 的 7 项缺陷。

对照 `PREREG_v1_20261018.md` §8（v1 = `mask_algorithm.py`，保留作缺陷留痕）：

| # | v1 缺陷 | v2 处理 |
|---|---|---|
| 1 | 距离统计**方向反了**（在可见点上平均"到 T 的距离"） | 主统计量改为 **在 T 上平均"到最近可见点的距离"**；v1 那个量保留但改名 `legacy_*` |
| 2 | `sparser` **不保证变稀** | 用**正确统计量**算 `direction_ok`，并检查最小操纵量；不达标 → `status="no_effect"` |
| 3 | **T 未定义 / 候选池可能为空** | `scoring` 成为必填并校验非空、⊆ target_valid、∩ visible = ∅；空池显式报 `shortfall` |
| 4 | 值盲测试**未端到端** | `labels` 可选传入，**只用来自审**：重排标签后重跑整套选择流程并比对 |
| 5 | 负对照抓不到"按值选点、保持数量" | 内置 `selector="value_peek"` 探针，值盲审计必须能标记它 |
| 6 | 保护日期**未调用守卫** | 接受 `guard` 可调用对象并**真实调用**，记录结果；守卫拒绝 → `status="guard_refused"` |
| 7 | `shortfall` 未实现；网格形状由有效点极值推算 | `grid_shape` 必填并校验；显式 `shortfall`/`shortfall_reason` |

另：历史计数一律在**固定的 T** 上求均值（不随可见点集漂移），并断言其不变。

本模块**不读取任何测量数组**。
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "GRID_STEP_DEGREES", "valid_mask", "layout_profile", "plan_layout_swap",
    "build_conditions", "audit_conditions", "prior_observation_counts",
]

GRID_STEP_DEGREES = 0.05
MIN_GEOMETRY_SHIFT_DEG = GRID_STEP_DEGREES     # 至少一个格步，否则不算"操纵成功"


# ------------------------------------------------------------------------------- availability
def valid_mask(field) -> np.ndarray:
    """Pipeline availability: finite and strictly positive."""
    values = np.asarray(field, dtype="float64")
    return np.isfinite(values) & (values > 0.0)


# ---------------------------------------------------------------------------------- geometry
def _distance_to_set(shape, cells) -> np.ndarray:
    """Chebyshev-ish grid distance (degrees) from every cell to the nearest cell of ``cells``."""
    rows, cols = int(shape[0]), int(shape[1])
    distance = np.full((rows, cols), np.inf, dtype="float64")
    if len(cells) == 0:
        return distance
    frontier = np.zeros((rows, cols), dtype=bool)
    index = np.asarray(sorted(cells), dtype="int64")
    frontier[index[:, 0], index[:, 1]] = True
    step = 0
    while frontier.any() and step <= max(rows, cols):
        distance[frontier] = step * GRID_STEP_DEGREES
        grown = np.zeros_like(frontier)
        grown[1:, :] |= frontier[:-1, :]
        grown[:-1, :] |= frontier[1:, :]
        grown[:, 1:] |= frontier[:, :-1]
        grown[:, :-1] |= frontier[:, 1:]
        grown[1:, 1:] |= frontier[:-1, :-1]
        grown[1:, :-1] |= frontier[:-1, 1:]
        grown[:-1, 1:] |= frontier[1:, :-1]
        grown[:-1, :-1] |= frontier[1:, 1:]
        frontier = grown & ~np.isfinite(distance)
        step += 1
    return distance


def prior_observation_counts(shape, history_masks) -> np.ndarray:
    counts = np.zeros((int(shape[0]), int(shape[1])), dtype="int64")
    for mask in history_masks:
        counts += np.asarray(mask, dtype="int64")
    return counts


def _mean_at(grid, cells) -> float:
    if not cells:
        return float("nan")
    index = np.array(sorted(cells))
    return float(np.mean(grid[index[:, 0], index[:, 1]]))


def layout_profile(shape, scoring, visible, counts=None) -> dict:
    """Layout statistics. **Primary geometry statistic is T → nearest visible.**

    ``legacy_mean_visible_to_scoring_deg`` is the v1 quantity (wrong direction for
    the question being asked); it is kept only so old records can be re-read.
    """
    scoring = set(map(tuple, scoring))
    visible = set(map(tuple, visible))
    dist_to_visible = _distance_to_set(shape, sorted(visible))
    dist_to_scoring = _distance_to_set(shape, sorted(scoring))
    profile = {
        "scoring_n": len(scoring),
        "visible_n": len(visible),
        "mean_scoring_to_nearest_visible_deg":
            None if not scoring else round(_mean_at(dist_to_visible, scoring), 6),
        "mean_visible_to_nearest_scoring_deg":
            None if not visible else round(_mean_at(dist_to_scoring, visible), 6),
        "unreachable_scoring_cells": None if not scoring else int(
            np.sum(~np.isfinite([dist_to_visible[c] for c in scoring]))),
    }
    if counts is not None:
        # 历史计数只在**固定的 T** 上求均值：A/B 之间必须不变。
        profile["mean_prior_over_scoring"] = (
            None if not scoring else round(_mean_at(counts, scoring), 6))
        profile["mean_prior_over_visible"] = (
            None if not visible else round(_mean_at(counts, visible), 6))
    return profile


def _plain(cell):
    return [int(cell[0]), int(cell[1])]


# ------------------------------------------------------------------------------- validation
def _validate_arguments(scoring, visible, target_valid, grid_shape):
    for name, value in (("scoring", scoring), ("visible", visible),
                        ("target_valid", target_valid)):
        if isinstance(value, np.ndarray):
            raise TypeError(f"{name} must be a set of (row, col) cells, not an array; "
                            "pass {(r, c), ...} (e.g. from np.argwhere(mask))")
    scoring = set(map(tuple, scoring))
    visible = set(map(tuple, visible))
    target_valid = set(map(tuple, target_valid))
    if grid_shape is None:
        raise ValueError("grid_shape is required: deriving it from the valid extremes "
                         "shrinks the grid whenever an edge is missing")
    rows, cols = int(grid_shape[0]), int(grid_shape[1])
    for name, cells in (("scoring", scoring), ("visible", visible),
                        ("target_valid", target_valid)):
        for r, c in cells:
            if not (0 <= r < rows and 0 <= c < cols):
                raise ValueError(f"{name} cell {(r, c)} lies outside grid_shape {(rows, cols)}")
    if not scoring:
        raise ValueError("the scoring set T must be explicit and non-empty")
    if not scoring <= target_valid:
        raise ValueError("the scoring set T must be a subset of the target-day valid cells")
    if scoring & visible:
        raise ValueError("the scoring set must be hidden in condition A")
    return scoring, visible, target_valid, (rows, cols)


# ---------------------------------------------------------------------------------- planner
def plan_layout_swap(scoring, visible, target_valid, *, grid_shape, history_masks=(),
                     desired_context="sparser", max_steps=None, labels=None,
                     selector="geometry", guard=None, guard_context="mask_synth_v2",
                     target_date=None, donor_date=None) -> dict:
    """Relocate visible observations outside T so the **T-to-nearest-visible** layout moves.

    Every move pairs one visible→hidden with one hidden→visible, so the visible count is exact.
    """
    scoring, visible, target_valid, shape = _validate_arguments(
        scoring, visible, target_valid, grid_shape)
    if desired_context not in ("sparser", "denser"):
        raise ValueError("desired_context must be 'sparser' or 'denser'")
    if selector not in ("geometry", "value_peek"):
        raise ValueError("selector must be 'geometry' or 'value_peek'")

    guard_record = {"called": False, "ok": True, "checked": [], "error": None}
    if guard is not None:
        checked = [d for d in (target_date, donor_date) if d is not None]
        guard_record["called"] = True
        guard_record["checked"] = list(checked)
        try:
            guard(checked, context=guard_context)
        except Exception as error:                       # noqa: BLE001 - fail closed
            guard_record["ok"] = False
            guard_record["error"] = f"{type(error).__name__}: {error}"
            return {"status": "guard_refused", "reason": guard_record["error"],
                    "moves": [], "swapped": 0, "shortfall": 0,
                    "requested_steps": 0, "realised_steps": 0,
                    "guard": guard_record, "selector": selector,
                    "labels_influence_detected": False}

    counts = prior_observation_counts(shape, history_masks) if len(history_masks) else None
    dist_to_scoring = _distance_to_set(shape, sorted(scoring))
    swappable_out = sorted(visible - scoring)
    pool = sorted(target_valid - scoring - visible)
    before = layout_profile(shape, scoring, visible, counts)

    base = {"requested_steps": 0, "realised_steps": 0, "shortfall": 0,
            "guard": guard_record, "selector": selector, "desired_context": desired_context}
    if not swappable_out or not pool:
        return {**base, "status": "placement_failed",
                "reason": ("no visible cell outside T to hide" if not swappable_out
                           else "no hidden cell outside T to reveal (structurally empty pool)"),
                "moves": [], "swapped": 0,
                "before": before, "after": before,
                "direction_ok": False, "geometry_change_deg": 0.0,
                "legacy_geometry_change_deg": 0.0,
                "labels_influence_detected": False}

    if selector == "value_peek":
        if labels is None:
            raise ValueError("selector='value_peek' needs labels")
        labels = np.asarray(labels, dtype="float64")
        drop_order = sorted(swappable_out, key=lambda c: (-labels[c], c))
        add_order = sorted(pool, key=lambda c: (labels[c], c))
    else:
        if desired_context == "sparser":
            drop_order = sorted(swappable_out, key=lambda c: (dist_to_scoring[c], c))
            add_order = sorted(pool, key=lambda c: (-dist_to_scoring[c], c))
        else:
            drop_order = sorted(swappable_out, key=lambda c: (-dist_to_scoring[c], c))
            add_order = sorted(pool, key=lambda c: (dist_to_scoring[c], c))

    requested = int(max_steps) if max_steps is not None else min(len(drop_order),
                                                               len(add_order))
    requested = max(0, requested)
    moves, dropped, added = [], set(), set()
    for step in range(min(requested, len(drop_order), len(add_order))):
        drop, add = drop_order[step], add_order[step]
        if drop in added or add in dropped:
            continue
        moves.append({"hidden": _plain(drop), "revealed": _plain(add)})
        dropped.add(drop)
        added.add(add)
    realised = len(moves)
    after_visible = (visible - dropped) | added
    after = layout_profile(shape, scoring, after_visible, counts)
    shortfall = max(0, requested - realised)

    primary_before = before["mean_scoring_to_nearest_visible_deg"]
    primary_after = after["mean_scoring_to_nearest_visible_deg"]
    delta = (None if primary_before is None or primary_after is None
             else round(primary_after - primary_before, 6))
    sign = 1.0 if desired_context == "sparser" else -1.0
    direction_ok = delta is not None and sign * delta >= MIN_GEOMETRY_SHIFT_DEG
    legacy = round((after["mean_visible_to_nearest_scoring_deg"] or 0.0)
                   - (before["mean_visible_to_nearest_scoring_deg"] or 0.0), 6)
    history_invariant = (before.get("mean_prior_over_scoring")
                         == after.get("mean_prior_over_scoring"))

    plan = {**base, "moves": moves, "swapped": realised,
            "requested_steps": requested, "realised_steps": realised,
            "shortfall": shortfall,
            "shortfall_reason": (None if shortfall == 0 else
                                 "the candidate pool cannot supply the requested number of pairs"),
            "before": before, "after": after,
            "geometry_change_deg": delta,
            "direction_ok": bool(direction_ok),
            "min_geometry_shift_deg": MIN_GEOMETRY_SHIFT_DEG,
            "legacy_geometry_change_deg": legacy,
            "history_invariant": bool(history_invariant),
            "labels_influence_detected": False,
            "status": None, "reason": None}
    if realised == 0:
        plan["status"], plan["reason"] = "placement_failed", "no legal pair produced"
    elif not direction_ok:
        plan["status"] = "no_effect"
        plan["reason"] = (f"the {desired_context} manipulation moved the T->visible layout by "
                          f"{delta} deg, below the {MIN_GEOMETRY_SHIFT_DEG} deg requirement "
                          f"or in the wrong direction")
    else:
        plan["status"] = "planned"
    return plan


def build_conditions(scoring, visible_a, target_valid, *, grid_shape, history_masks=(),
                     desired_context="sparser", max_steps=None, labels=None,
                     selector="geometry", guard=None, guard_context="mask_synth_v2",
                     target_date=None, donor_date=None) -> dict:
    """Both masks plus the audit record. Runs the full selection path twice when labels are given,
    so label dependence is detected **end to end** rather than asserted."""
    scoring_set, visible_a, target_valid, _shape = _validate_arguments(
        scoring, visible_a, target_valid, grid_shape)
    plan = plan_layout_swap(scoring_set, visible_a, target_valid, grid_shape=grid_shape,
                            history_masks=history_masks, desired_context=desired_context,
                            max_steps=max_steps, labels=labels, selector=selector,
                            guard=guard, guard_context=guard_context,
                            target_date=target_date, donor_date=donor_date)
    if plan["status"] in ("placement_failed", "guard_refused"):
        same = [_plain(c) for c in sorted(visible_a)]
        return {"status": plan["status"], "plan": plan, "mask_a": same, "mask_b": list(same),
                "audit": audit_conditions(scoring_set, visible_a, visible_a, target_valid,
                                          plan=plan)}

    dropped = {tuple(m["hidden"]) for m in plan["moves"]}
    added = {tuple(m["revealed"]) for m in plan["moves"]}
    visible_b = (visible_a - dropped) | added

    influence = False
    if labels is not None:
        values = np.asarray(labels, dtype="float64")
        rng = np.random.default_rng(20261018)
        permuted = values.copy()
        flat = permuted.reshape(-1)
        rng.shuffle(flat)
        permuted = flat.reshape(permuted.shape)
        twin = plan_layout_swap(scoring_set, visible_a, target_valid, grid_shape=grid_shape,
                                history_masks=history_masks, desired_context=desired_context,
                                max_steps=max_steps, labels=permuted, selector=selector)
        influence = (twin.get("moves") != plan["moves"])
    plan["labels_influence_detected"] = bool(influence)

    return {"status": plan["status"], "plan": plan,
            "mask_a": [_plain(c) for c in sorted(visible_a)],
            "mask_b": [_plain(c) for c in sorted(visible_b)],
            "audit": audit_conditions(scoring_set, visible_a, visible_b, target_valid, plan=plan)}


def audit_conditions(scoring, visible_a, visible_b, target_valid, *, plan=None) -> dict:
    scoring = set(map(tuple, scoring))
    visible_a = set(map(tuple, visible_a))
    visible_b = set(map(tuple, visible_b))
    target_valid = set(map(tuple, target_valid))
    changed = visible_a ^ visible_b
    record = {
        "scoring_set_hidden_in_both": not (scoring & (visible_a | visible_b)),
        "scoring_set_untouched": not (changed & scoring),
        "visible_count_matched": len(visible_a & target_valid) == len(visible_b & target_valid),
        "only_target_valid_touched": changed <= target_valid,
        "changed_cells": int(len(changed)),
        "mask_a_equals_mask_b": visible_a == visible_b,
    }
    if plan is not None:
        record.update({
            "layout_direction_ok": bool(plan.get("direction_ok")),
            "shortfall": int(plan.get("shortfall", 0) or 0),
            "labels_influence_detected": bool(plan.get("labels_influence_detected")),
            "guard_called": bool(plan.get("guard", {}).get("called")),
            "history_invariant": bool(plan.get("history_invariant", True)),
        })
    return record
