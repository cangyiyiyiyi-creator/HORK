#!/usr/bin/env python
"""E 阶段冻结：把主比较所需的一切固定下来，之后评分只读这个文件。

冻结内容
--------
1. **代码**：`plan_T_rules.py`、`mask_algorithm_v2.py`、`synthetic_mask_validation_v2.py`、
   本预注册 `PREREG_v2_20261018.md` 的 sha256；
2. **R3 参数**：`MIN_T_FLOOR / MIN_POOL / MIN_BLOB / N_BLOB_ROTATE / GRID_STEP`；
3. **案例**：667 个合法案例的 `region / target / donor / 相对路径 / 轮转索引 / |T| / 池 / 状态`，
   `status=planned` 的 505 例再记 **T、A 可见集、B 可见集三份掩膜哈希**；
4. **checkpoint**：7 臂 × 3 种子 = 21 个 `selected.pt` 的 sha256 与字节数；
5. **全局摘要**：上述记录的规范化 JSON 的 sha256。

**只读。不加载预测、不训练、不评分。**

用法：
    python -X utf8 -u freeze_E_R3.py            # 生成
    python -X utf8 -u freeze_E_R3.py --verify   # 只校验已冻结文件是否仍然一致
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/hfuu/桌面/大气")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "mask_synth_v2"),
                str(HERE.parent / "locked_date_guard_v2")]

import mask_algorithm_v2 as mask  # noqa: E402
import plan_T_rules as P          # noqa: E402

OUT = HERE / "FREEZE_E_R3.json"
RUNS = ROOT / "RESEARCH/runs"
CHECKPOINT_ARMS = {
    "q1_paper_reference_v2": ("ours", "unet_wide", "unet_narrow"),
    "q1_paper_baselines_v3": ("dw_pcnn_no2", "utilise_no2", "ms2tan_no2", "dincae2_no2"),
}
SEEDS = (0, 1, 2)
RULE = "R3_blob"


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_mask(a: np.ndarray) -> str:
    return hashlib.sha256(np.packbits(np.asarray(a, bool)).tobytes()).hexdigest()


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":")).encode("utf-8")


def build() -> dict:
    kept, dropped, prot, guard_calls = P.legal_list()
    counter: dict[str, int] = {}
    cases = []
    for path, region, target, donor, _hit in kept:
        idx = counter.get(region, 0)
        counter[region] = idx + 1
        keep, miss, tv = P.load_masks(path)
        T, info = P.rule_r3(miss, keep, tv, idx)
        n_t = int(T.sum())
        pool = int((tv & ~T & ~keep).sum())
        rec = {"region": region, "target": target, "donor": donor,
               "relpath": str(path.relative_to(ROOT)),
               "rot_index": idx, "n_t": n_t, "pool": pool,
               "picked_blob_size": info.get("picked_size")}
        if n_t < P.MIN_T_FLOOR:
            rec["status"] = "t_too_small"
        elif pool < P.MIN_POOL:
            rec["status"] = "pool_too_small"
        else:
            plan = mask.plan_layout_swap(P.as_cells(T), P.as_cells(keep), P.as_cells(tv),
                                         grid_shape=keep.shape, desired_context="sparser")
            rec["status"] = plan["status"]
            rec["geometry_change_deg"] = plan.get("geometry_change_deg")
            if plan["status"] == "planned":
                dropped_cells = {tuple(m["hidden"]) for m in plan["moves"]}
                added_cells = {tuple(m["revealed"]) for m in plan["moves"]}
                T_cells = P.as_cells(T)
                vis_a = P.as_cells(keep)
                vis_b = (vis_a - dropped_cells) | added_cells

                def to_mask(cells):
                    out = np.zeros(miss.shape, bool)
                    for r, c in cells:
                        out[r, c] = True
                    return out

                rec["sha_T"] = sha_mask(to_mask(T_cells))
                rec["sha_visible_A"] = sha_mask(to_mask(vis_a))
                rec["sha_visible_B"] = sha_mask(to_mask(vis_b))
                rec["n_moves"] = len(plan["moves"])
        cases.append(rec)

    planned = [c for c in cases if c["status"] == "planned"]
    from collections import Counter
    per_region = Counter(c["region"] for c in planned)
    per_region_month = Counter((c["region"], c["target"][:7]) for c in planned)

    checkpoints = {}
    for folder, arms in CHECKPOINT_ARMS.items():
        for arm in arms:
            for seed in SEEDS:
                p = RUNS / folder / f"{arm}_s{seed}" / "selected.pt"
                key = f"{folder}/{arm}_s{seed}"
                checkpoints[key] = (
                    {"path": str(p.relative_to(ROOT)), "sha256": sha_file(p),
                     "bytes": p.stat().st_size} if p.exists()
                    else {"path": str(p.relative_to(ROOT)), "missing": True})

    code = {}
    for p in (HERE / "plan_T_rules.py",
              HERE.parent / "mask_synth_v2" / "mask_algorithm_v2.py",
              HERE.parent / "mask_synth_v2" / "synthetic_mask_validation_v2.py",
              HERE / "PREREG_v2_20261018.md",
              HERE / "R3_NATURAL_GEOMETRY_20261018.md"):
        code[str(p.relative_to(ROOT))] = sha_file(p)

    manifest = {
        "created": "2026-10-18",
        "purpose": "E 阶段冻结（主比较 ours vs unet_wide，R3 连通缺口压力测试）",
        "rule": RULE,
        "rule_parameters": {
            "MIN_T_FLOOR": P.MIN_T_FLOOR, "MIN_T_PREFERRED": P.MIN_T_PREFERRED,
            "MIN_POOL": P.MIN_POOL, "MIN_BLOB": P.MIN_BLOB,
            "N_BLOB_ROTATE": P.N_BLOB_ROTATE,
            "GRID_STEP_DEGREES": mask.GRID_STEP_DEGREES,
            "MIN_GEOMETRY_SHIFT_DEG": mask.MIN_GEOMETRY_SHIFT_DEG,
            "connectivity": "8-连通（structure=ones(3,3)）",
            "rotation": "每区独立计数，index % min(len(较大斑块), N_BLOB_ROTATE)",
        },
        "guard": {"module": "locked_date_guard_v2/locked_dates.py",
                  "calls": guard_calls, "protected_days": sorted(prot),
                  "sha256": sha_file(HERE.parent / "locked_date_guard_v2" / "locked_dates.py")},
        "cases": {"total": len(cases), "planned": len(planned),
                  "dropped_protected": len(dropped),
                  "per_region_planned": dict(sorted(per_region.items())),
                  "per_region_month_planned": {f"{r}|{m}": n
                                               for (r, m), n in sorted(per_region_month.items())},
                  "records": cases},
        "checkpoints": checkpoints,
        "code": code,
    }
    manifest["global_sha256"] = hashlib.sha256(canonical(manifest)).hexdigest()
    return manifest


def verify() -> int:
    frozen = json.loads(OUT.read_text(encoding="utf-8"))
    bad = []
    for rel, digest in frozen["code"].items():
        if sha_file(ROOT / rel) != digest:
            bad.append(f"code changed: {rel}")
    for key, rec in frozen["checkpoints"].items():
        if rec.get("missing"):
            bad.append(f"checkpoint missing: {key}")
        elif sha_file(ROOT / rec["path"]) != rec["sha256"]:
            bad.append(f"checkpoint changed: {key}")
    fresh = build()
    if fresh["global_sha256"] != frozen["global_sha256"]:
        bad.append("case/mask digest changed (rotation or masks differ)")
    print("VERIFY:", "PASS" if not bad else "FAIL")
    for msg in bad:
        print("  -", msg)
    return 0 if not bad else 1


def main() -> int:
    if "--verify" in sys.argv:
        return verify()
    manifest = build()
    OUT.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    c = manifest["cases"]
    print(f"合法案例 {c['total']}  可评分 {c['planned']}  排除(保护日) {c['dropped_protected']}")
    print(f"  每区可评分: {c['per_region_planned']}")
    print(f"  区×月格: {len(c['per_region_month_planned'])}")
    miss_ck = [k for k, v in manifest["checkpoints"].items() if v.get("missing")]
    print(f"checkpoint: {len(manifest['checkpoints'])} 个，缺失 {len(miss_ck)}")
    print(f"global_sha256 = {manifest['global_sha256']}")
    print(f"[saved] {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
