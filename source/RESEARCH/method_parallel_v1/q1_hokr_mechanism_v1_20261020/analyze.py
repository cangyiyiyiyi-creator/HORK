"""Two predeclared, seed-averaged development comparisons, never a seed/date pool."""
import json
import numpy as np
from mechanism import HERE, C, D, R, ARMS, run_path
from freeze import verify
from runner import completed


def validated(rows):
    keys = [(r["region"], r["date"], r["donor"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate case")
    C.assert_no_2025(rows)
    if any(r["date"][:4] != "2024" or not np.isfinite(r["mae"]) or r["mae"] < 0 for r in rows):
        raise RuntimeError("bad development metric")
    groups = {(r["region"], r["date"][5:7]) for r in rows}
    if groups != {(r, f"{m:02d}") for r in C.REGIONS for m in range(1, 13)}:
        raise RuntimeError("missing region-month; never silently drop")
    return {key: row for key, row in zip(keys, rows)}


def average_seeds(rows_by_seed):
    maps = [validated(rows) for rows in rows_by_seed]
    if len(maps) != 3 or any(set(m) != set(maps[0]) for m in maps):
        raise RuntimeError("three paired seeds required")
    result = []
    for k in sorted(maps[0]):
        if len({m[k]["n_hidden"] for m in maps}) != 1:
            raise RuntimeError("scoring masks differ across seeds")
        row = dict(maps[0][k])
        row["mae"] = float(np.mean([m[k]["mae"] for m in maps]))
        result.append(row)
    return result


def main():
    digest = verify()
    all_rows, means, table = {}, {}, {}
    for arm in ("full",) + ARMS:
        all_rows[arm] = []
        table[arm] = []
        for seed in C.SEEDS:
            if arm != "full" and not completed(arm, seed, digest):
                raise RuntimeError("missing run")
            out = run_path(arm, seed)
            rows = json.loads((out / "selected_dev.json").read_text())
            validated(rows)
            m = json.loads((out / "manifest.json").read_text())
            if abs(D.macro(rows) - m["macro_mae"]) > 1e-10:
                raise RuntimeError("manifest/rows disagreement")
            all_rows[arm].append(rows)
            table[arm].append({"seed": seed, "mae": D.macro(rows),
                               "selected_step": m["selected_step"],
                               "seconds": m["seconds"],
                               "parameters_total": m.get("parameters_total", m.get("parameters_trainable")),
                               "parameters_active": m.get("parameters_effectively_active")})
        means[arm] = average_seeds(all_rows[arm])
    primary = []
    for name, treatment, control in (
            ("reliability_increment", "full", "no_reliability"),
            ("explicit_solver_given_no_reliability", "no_reliability", "prior_only")):
        a, b = means[treatment], means[control]
        am, bm = validated(a), validated(b)
        if set(am) != set(bm) or any(am[k]["n_hidden"] != bm[k]["n_hidden"] for k in am):
            raise RuntimeError("unpaired treatment/control")
        daily, point = R.daily_contributions(a, b)
        e = {"name": name, "treatment": treatment, "control": control,
             "relative_gain_pp": 100 * point / D.macro(b),
             "seed_gains_pp": [100 * (1 - D.macro(x) / D.macro(y))
                               for x, y in zip(all_rows[treatment], all_rows[control])]}
        e.update(R.block_bootstrap(daily, point, 7, 4000))
        e["sensitivity_28d"] = R.block_bootstrap(daily, point, 28, 4000)
        for result in (e, e["sensitivity_28d"]):
            result["relative_ci95_pp"] = [100 * v / D.macro(b) for v in result["ci95"]]
        primary.append(e)
    R.holm(primary)
    R.holm([e["sensitivity_28d"] for e in primary])
    for e in primary:
        if e["holm_reject_0_05"] and e["point_absolute_improvement"] > 0:
            e["decision"] = "development_support"
        elif e["holm_reject_0_05"] and e["point_absolute_improvement"] < 0:
            e["decision"] = "development_reverse_effect"
        else:
            e["decision"] = "inconclusive_not_equivalence"
    # Optional descriptive aggregate, deliberately outside the two-test family.
    total_gain = 100 * (1 - D.macro(means["full"]) / D.macro(means["prior_only"]))
    result = {"freeze": digest, "scope": "2024 development; checkpoint-selection conditional",
              "family_size": 2, "table": table, "primary": primary,
              "full_vs_prior_only_descriptive_gain_pp": total_gain,
              "seed_unit": "average per case first; no tripling the date sample",
              "no_2025": True}
    C.write(HERE / "RESULTS_2024.json", result)
    lines = ["# HOKR 机制消融：2024 开发证据", "",
             "仅开发集；区间条件于已选 checkpoint，不是新盲测或因果机制证明。",
             "种子先逐案例平均，36 个区域×月份固定等权；7 日主分析、28 日敏感性。",
             "", "| 臂 | s0 MAE | s1 MAE | s2 MAE |", "|---|---:|---:|---:|"]
    for arm, rows in table.items():
        lines.append("| " + arm + " | " + " | ".join(f"{r['mae']:.9f}" for r in rows) + " |")
    lines += ["", "| 主比较 | 增益 pp | 7d CI pp | Holm p | 28d CI pp | 判读 |",
              "|---|---:|---|---:|---|---|"]
    for e in primary:
        lines.append(f"| {e['name']} | {e['relative_gain_pp']:.3f} | "
                     f"{e['relative_ci95_pp']} | {e['holm_adjusted_p']:.5f} | "
                     f"{e['sensitivity_28d']['relative_ci95_pp']} | {e['decision']} |")
    lines += ["", "无显著差异不等于组件无效。M2 仍通过上下文/冻结主干使用当前观测；"
              "比较只检验显式求解分支的增量。prior_only 的求解器参数保留但不参与预测，"
              "有效参数较少；不得称严格等有效容量。全部单元、种子和失败运行必须保留。"]
    (HERE / "REPORT_2024.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
