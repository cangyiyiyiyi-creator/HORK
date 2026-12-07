#!/usr/bin/env python
"""P 阶段：四种 T 规则的**掩码规划测试**（只读，不看任何模型误差）

回答（每种规则、同一份合法案例清单）：

  1. `|T|` 分布 —— 是否有足够大的评分集（现有探针最小只有 6）；
  2. 候选池 `target_valid − T − keep` 大小与 `== 0` 的案例数；
  3. 成功率（同时满足 `|T| ≥ MIN_T` 且 `pool ≥ MIN_POOL`）；
  4. **实际距离变化** `geometry_change_deg` 分布（走 `mask_synth_v2` 的真实算法）；
  5. 各区、各月**留存案例数**。

四条规则均**值盲 + 确定性**：

  R1 中央 60% 方块            —— 参照；看边缘被排除的影响
  R2 方位分区（四象限）轮转    —— 能否覆盖全域
  R3 连通斑块轮转（8 连通）    —— 能否构造足够大的云状评分块
  R4 距离分层（近/远轮转）      —— 近/远支持下是否都有足够案例

**本脚本不加载任何预测、不计算任何误差。**
"""
from __future__ import annotations

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path("/home/hfuu/桌面/大气")
CASES = ROOT / "RESEARCH/runs/q1_confirmation_2024_2025_v1/cases"
HERE = Path(__file__).resolve().parent
MASK_DIR = HERE.parent / "mask_synth_v2"
GUARD_DIR = HERE.parent / "locked_date_guard_v2"
for p in (MASK_DIR, GUARD_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import mask_algorithm_v2 as mask  # noqa: E402
import locked_dates              # noqa: E402

OUT = HERE / "PLAN_T_rules.json"

# ---- 运行前固定（写进本脚本，不得事后修改）-------------------------------
MIN_T_FLOOR = 50        # 管线自身计算指标的最小像元数
MIN_T_PREFERRED = 200   # 更稳的评分集下限
MIN_POOL = 50           # 候选池下限
MIN_BLOB = 200          # R3：云状评分块的最小面积
N_BLOB_ROTATE = 4       # R3：在最大的前 N 个斑块间轮转
RULES = ("R1_central60", "R2_quadrant", "R3_blob", "R4_distance")


def case_paths():
    return sorted(CASES.glob("*/*/*.npz"))


def parse(p: Path):
    """cases/<year>/<region>/NNNN_<target>_<donor>.npz"""
    parts = p.stem.split("_")
    return p.parent.name, parts[1], parts[2]


def legal_list():
    """排除 target/donor 触及保护日期的案例。

    必须**真实调用** `locked_dates.assert_not_protected`（预注册 §5 第 5 条），
    不得只拿保护日期集合自行比对——后者不验证守卫本身是否生效。
    """
    kept, dropped = [], []
    prot = locked_dates.protected_dates()
    guard_calls = 0
    for p in case_paths():
        region, target, donor = parse(p)
        guard_calls += 1
        try:
            locked_dates.assert_not_protected([target, donor],
                                              context=f"mask_plan:{region}")
        except PermissionError:
            hit = [d for d in (target, donor)
                   if locked_dates.normalize_date(d) in prot]
            dropped.append((p, region, target, donor, hit))
        else:
            kept.append((p, region, target, donor, []))
    if guard_calls != len(kept) + len(dropped):
        raise AssertionError("the guard must be called once per case")
    return kept, dropped, prot, guard_calls


def load_masks(p: Path):
    z = np.load(p, allow_pickle=True)
    keep = np.asarray(z["keep"], bool)
    miss = np.asarray(z["miss"], bool).reshape(keep.shape)      # (1,H,W) -> (H,W)
    if not set(np.unique(keep)) <= {False, True}:
        raise ValueError("keep is not boolean")
    tv = keep | miss
    assert not (keep & miss).any(), "keep and miss overlap"
    return keep, miss, tv


def as_cells(a) -> set:
    """布尔掩膜 -> {(row, col)}；算法只接受坐标集，绝不接受数组。"""
    return {tuple(int(v) for v in rc) for rc in np.argwhere(np.asarray(a, bool))}


# ------------------------------------------------------------------ the four T rules
def rule_r1(miss, keep, tv, index):
    h, w = miss.shape
    win = np.zeros_like(miss)
    win[int(h * 0.2):int(h * 0.8), int(w * 0.2):int(w * 0.8)] = True
    return miss & win, {}


def rule_r2(miss, keep, tv, index):
    """四象限轮转：0=左上, 1=右上, 2=左下, 3=右下。"""
    h, w = miss.shape
    q = index % 4
    r0, r1 = (0, h // 2) if q < 2 else (h // 2, h)
    c0, c1 = (0, w // 2) if q % 2 == 0 else (w // 2, w)
    win = np.zeros_like(miss)
    win[r0:r1, c0:c1] = True
    return miss & win, {"quadrant": q}


def rule_r3(miss, keep, tv, index):
    labels, n = ndimage.label(miss, structure=np.ones((3, 3), bool))
    if n == 0:
        return np.zeros_like(miss), {"blobs": 0, "largest": 0}
    sizes = np.bincount(labels.ravel())[1:]
    order = np.argsort(-sizes)
    big = [lab for lab in order if sizes[lab] >= MIN_BLOB]
    info = {"blobs": int(n), "largest": int(sizes.max()),
            "blobs_ge_min": len(big)}
    if not big:
        return np.zeros_like(miss), info
    pick = big[index % min(len(big), N_BLOB_ROTATE)]
    info["picked_size"] = int(sizes[pick])
    return labels == (pick + 1), info


def rule_r4(miss, keep, tv, index):
    if not keep.any() or not miss.any():
        return np.zeros_like(miss), {"stratum": None}
    dist = mask._distance_to_set(miss.shape, sorted(map(tuple, np.argwhere(keep))))
    d = dist[miss]
    finite = np.isfinite(d)
    if not finite.any():
        return np.zeros_like(miss), {"stratum": None}
    cut = float(np.median(d[finite]))
    near = index % 2 == 0
    sel = (d <= cut) if near else (d > cut)
    out = np.zeros_like(miss)
    coords = np.argwhere(miss)
    out[coords[sel, 0], coords[sel, 1]] = True
    return out, {"stratum": "near" if near else "far", "cut": round(cut, 4),
                 "n_near": int((d <= cut).sum()), "n_far": int((d > cut).sum())}


RULES_FN = {"R1_central60": rule_r1, "R2_quadrant": rule_r2,
            "R3_blob": rule_r3, "R4_distance": rule_r4}


def summarise(values):
    if not values:
        return None
    a = np.asarray(values, float)
    return {"n": int(a.size), "min": float(a.min()), "p25": float(np.percentile(a, 25)),
            "median": float(np.median(a)), "p75": float(np.percentile(a, 75)),
            "max": float(a.max()), "mean": float(a.mean())}


def main() -> None:
    kept, dropped, prot, guard_calls = legal_list()
    print(f"案例总数 {len(kept) + len(dropped)}  合法 {len(kept)}  "
          f"因保护日期排除 {len(dropped)}  （保护日期 {len(prot)} 个）", flush=True)
    print(f"守卫 assert_not_protected 实际调用 {guard_calls} 次"
          f"（= 案例总数，校验通过）", flush=True)
    by_reason = defaultdict(int)
    for *_x, hit in dropped:
        for d in hit:
            by_reason[d] += 1
    print(f"  排除涉及的日期：{dict(sorted(by_reason.items()))}\n", flush=True)

    # 按区、按 (区, 月) 计数
    region_month = defaultdict(lambda: defaultdict(int))
    for _p, region, target, _donor, _h in kept:
        region_month[region][target[:7]] += 1

    report = {"legal_cases": len(kept), "dropped": len(dropped),
              "guard_calls": guard_calls,
              "protected": sorted(prot), "min_t_floor": MIN_T_FLOOR,
              "min_t_preferred": MIN_T_PREFERRED, "min_pool": MIN_POOL,
              "min_blob": MIN_BLOB, "rules": {}}

    per_case_rows = []

    for rule in RULES:
        # ⚠ 轮转计数必须在**每条规则内部**重新开始，
        # 否则 R2/R3 会继承前一条规则的计数，选择不再是各自独立的轮转。
        counter = defaultdict(int)
        t_sizes, pools, shifts = [], [], []
        status = defaultdict(int)
        fails = defaultdict(int)
        below_floor = below_pref = 0
        region_counts = defaultdict(lambda: defaultdict(int))
        extra = defaultdict(list)

        for p, region, target, donor, _h in kept:
            idx = counter[region]
            counter[region] += 1
            keep, miss, tv = load_masks(p)
            T, info = RULES_FN[rule](miss, keep, tv, idx)
            n_t = int(T.sum())
            pool = int((tv & ~T & ~keep).sum())
            t_sizes.append(n_t)
            pools.append(pool)
            for k, v in info.items():
                if isinstance(v, (int, float)):
                    extra[k].append(v)
            below_floor += n_t < MIN_T_FLOOR
            below_pref += n_t < MIN_T_PREFERRED

            if n_t < MIN_T_FLOOR:
                fails["|T|<floor"] += 1
                status["t_too_small"] += 1
                region_counts[region]                       # 保留空区，便于对齐三区
                continue
            if pool < MIN_POOL:
                fails["pool<min"] += 1
                status["pool_too_small"] += 1
                region_counts[region]
                continue

            plan = mask.plan_layout_swap(as_cells(T), as_cells(keep), as_cells(tv),
                                         grid_shape=keep.shape, desired_context="sparser")
            status[plan["status"]] += 1
            if plan["status"] == "planned":
                shifts.append(plan["geometry_change_deg"])
                region_counts[region][target[:7]] += 1
            else:
                fails[plan["status"]] += 1
            per_case_rows.append({"rule": rule, "case": p.name, "region": region,
                                  "target": target, "n_t": n_t, "pool": pool,
                                  "status": plan["status"],
                                  "shift": plan.get("geometry_change_deg")})

        ok = status.get("planned", 0)
        report["rules"][rule] = {
            "n_cases": len(kept),
            "abs_T": summarise(t_sizes),
            "pool": summarise(pools),
            "n_T_below_floor": int(below_floor),
            "n_T_below_preferred": int(below_pref),
            "n_pool_zero": int(sum(1 for v in pools if v == 0)),
            "status": dict(status),
            "failures": dict(fails),
            "success_rate": ok / len(kept) if kept else float("nan"),
            "geometry_change_deg": summarise(shifts),
            "n_shift_ge_one_step": int(sum(1 for v in shifts
                                            if v >= mask.GRID_STEP_DEGREES)),
            "extra": {k: summarise(v) for k, v in extra.items()},
            "region_month_kept": {r: dict(sorted(m.items()))
                                  for r, m in sorted(region_counts.items())},
        }

        print(f"===== {rule} =====")
        print(f"  |T|      min/中位/max = {report['rules'][rule]['abs_T']['min']:.0f} / "
              f"{report['rules'][rule]['abs_T']['median']:.0f} / "
              f"{report['rules'][rule]['abs_T']['max']:.0f}   "
              f"<{MIN_T_FLOOR}: {below_floor}   <{MIN_T_PREFERRED}: {below_pref}")
        print(f"  候选池    min/中位/max = {report['rules'][rule]['pool']['min']:.0f} / "
              f"{report['rules'][rule]['pool']['median']:.0f} / "
              f"{report['rules'][rule]['pool']['max']:.0f}   池=0: "
              f"{report['rules'][rule]['n_pool_zero']}")
        print(f"  成功率    {ok}/{len(kept)} = {100 * report['rules'][rule]['success_rate']:.1f}%"
              f"   状态 {dict(status)}")
        if shifts:
            g = report["rules"][rule]["geometry_change_deg"]
            print(f"  距离变化  中位 {g['median']:.4f}°  "
                  f"≥1 格步占比 {100 * report['rules'][rule]['n_shift_ge_one_step'] / len(shifts):.1f}%")
        print(flush=True)

    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float),
                   encoding="utf-8")
    print(f"[saved] {OUT}")

    # 各区各月留存（以 R1 为例，四规则清单相同、成功率不同）
    print("\n合法案例 区×月 计数：")
    for region in sorted(region_month):
        print(f"  {region}: {dict(sorted(region_month[region].items()))}")


if __name__ == "__main__":
    main()
