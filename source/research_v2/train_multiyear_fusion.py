"""Rolling-year training for the multi-year heterogeneous fusion method."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import platform
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from research_v2.multiyear_method import (
    MultiYearHeterogeneousFusion,
    fit_harmonic_climatology,
    make_multiyear_case,
    mcb_scenario_loss,
)


VERSION = "multiyear-heterogeneous-fusion-v1"
FOLDS = {
    "a": (range(2021, 2023), 2023),
    "b": (range(2021, 2024), 2024),
    "final": (range(2021, 2025), 2025),
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def select_dates(dates, coverage, year, per_month):
    selected = []
    text = dates.astype(str)
    for month in range(1, 13):
        candidates = np.flatnonzero(np.char.startswith(text, f"{year}-{month:02d}") & (coverage >= .08))
        if len(candidates) == 0:
            continue
        candidates = candidates[np.argsort(coverage[candidates])]
        positions = np.unique(np.linspace(0, len(candidates)-1, min(per_month, len(candidates))).round().astype(int))
        selected.extend(candidates[positions].tolist())
    return selected


def donor_dates(dates, coverage, year, month, number):
    text = dates.astype(str)
    ids = np.flatnonzero(np.char.startswith(text, f"{year}-{month:02d}") &
                         (coverage >= .25) & (coverage <= .75))
    if len(ids) == 0:
        ids = np.flatnonzero(np.char.startswith(text, f"{year}-{month:02d}") & (coverage > 0))
    ids = ids[np.argsort(coverage[ids])]
    if len(ids) <= number:
        return ids.tolist()
    positions = np.linspace(0, len(ids)-1, number+2)[1:-1].round().astype(int)
    return ids[positions].tolist()


def build_cases(field, count, qa, cloud, dates, lat, lon, climate, years,
                split, targets_per_month, donors_per_month):
    coverage = (np.isfinite(field) & (field > 0)).mean((1, 2))
    cases = []
    for year in years:
        targets = select_dates(dates, coverage, year, targets_per_month)
        for day in targets:
            month = int(str(dates[day])[5:7])
            for donor in donor_dates(dates, coverage, year, month, donors_per_month):
                if donor == day:
                    continue
                case = make_multiyear_case(field, count, qa, cloud, dates, lat, lon,
                                           climate, day, donor, split)
                if case is not None:
                    cases.append(case)
    return cases


def starts(size, patch):
    return sorted(set(list(range(0, size-patch+1, patch//2)) + [size-patch]))


def tiled_predict(model, case, patch, batch_size=12):
    height, width = case["base"].shape
    positions = [(i, j) for i in starts(height, patch) for j in starts(width, patch)]
    total = np.zeros((height, width), dtype=np.float64)
    weights_total = np.zeros_like(total)
    gate_total = np.zeros((3, height, width), dtype=np.float64)
    edge = np.maximum(.1, 1-np.abs(np.linspace(-1, 1, patch)))
    tile_weight = edge[:, None] * edge[None, :]
    model.eval()
    with torch.no_grad():
        for begin in range(0, len(positions), batch_size):
            batch_positions = positions[begin:begin+batch_size]
            xs = torch.stack([case["xs"][:, i:i+patch, j:j+patch] for i, j in batch_positions])
            xt = torch.stack([case["xt"][:, i:i+patch, j:j+patch] for i, j in batch_positions])
            xc = torch.stack([case["xc"][:, i:i+patch, j:j+patch] for i, j in batch_positions])
            pred, gate = model(xs, xt, xc)
            pred = pred.numpy()[:, 0]; gate = gate.numpy()
            for (i, j), values, gate_values in zip(batch_positions, pred, gate):
                total[i:i+patch, j:j+patch] += values * tile_weight
                gate_total[:, i:i+patch, j:j+patch] += gate_values * tile_weight
                weights_total[i:i+patch, j:j+patch] += tile_weight
    prediction = total / weights_total
    gate = gate_total / weights_total[None]
    prediction = np.where(case["keep"], case["base"], prediction)
    return prediction, gate


def metrics(prediction, case, method, gate=None):
    mask = case["miss"][0].numpy()
    target_log = case["y"][0].numpy()
    target = case["linear"]
    linear = np.power(10.0, prediction)
    error = linear-target
    row = dict(method=method, date=case["date"], donor_date=case["donor_date"],
               target_coverage=case["target_coverage"], visible_fraction=case["visible_fraction"],
               n_hidden=int(mask.sum()), mae_log10=float(np.abs(prediction[mask]-target_log[mask]).mean()),
               mae_linear=float(np.abs(error[mask]).mean()),
               rmse_linear=float(np.sqrt(np.square(error[mask]).mean())),
               bias_linear=float(error[mask].mean()))
    if gate is not None:
        row.update(gate_spatial=float(gate[0][mask].mean()),
                   gate_temporal=float(gate[1][mask].mean()),
                   gate_seasonal=float(gate[2][mask].mean()))
    else:
        row.update(gate_spatial=float("nan"), gate_temporal=float("nan"), gate_seasonal=float("nan"))
    return row


def evaluate(model, cases, patch):
    rows = []
    for case in cases:
        prediction, gate = tiled_predict(model, case, patch)
        rows.append(metrics(prediction, case, "multiyear_fusion", gate))
    return rows


def baseline_rows(cases):
    rows = []
    for case in cases:
        rows.append(metrics(case["base"], case, "rbf"))
        rows.append(metrics(case["climate"], case, "seasonal_adjusted"))
        for weight in (.25, .50, .75):
            prediction = weight*case["base"] + (1-weight)*case["climate"]
            rows.append(metrics(prediction, case, f"fixed_rbf_{weight:.2f}"))
    return rows


def mean_metric(rows, method, key="mae_log10"):
    values = [row[key] for row in rows if row["method"] == method]
    return float(np.mean(values)) if values else float("nan")


def sample_patch(case, patch, rng):
    height, width = case["base"].shape
    for _ in range(40):
        i = int(rng.integers(0, height-patch+1)); j = int(rng.integers(0, width-patch+1))
        if int(case["miss"][:, i:i+patch, j:j+patch].sum()) >= 20:
            return i, j
    return 0, 0


def case_groups(cases):
    groups = [[], [], []]
    for case in cases:
        coverage = case["target_coverage"]
        group = 0 if coverage < .3 else 1 if coverage < .6 else 2
        groups[group].append(case)
    nonempty = [group for group in groups if group]
    if not nonempty:
        raise RuntimeError("No training cases")
    return nonempty


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="RESEARCH/data/daily_multiyear_v1/daily_inputs_2021_2025.npz")
    parser.add_argument("--out", required=True)
    parser.add_argument("--fold", choices=list(FOLDS), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patch", type=int, default=40)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--train-targets", type=int, default=4)
    parser.add_argument("--validation-targets", type=int, default=5)
    parser.add_argument("--donors", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--no-trend", action="store_true")
    parser.add_argument("--scenario-weight", type=float, default=.15)
    parser.add_argument("--guard-weight", type=float, default=.05)
    args = parser.parse_args()

    output = Path(args.out); output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads); torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    with np.load(args.data) as archive:
        field, count, qa, cloud, dates, lat, lon = [archive[key] for key in
            ("field_linear", "count", "qa", "cloud", "dates", "lat", "lon")]
    train_years, validation_year = FOLDS[args.fold]
    train_years = list(train_years)
    year_numbers = dates.astype("datetime64[Y]").astype(int) + 1970
    train_mask = np.isin(year_numbers, train_years)
    started = time.monotonic()
    climatology = fit_harmonic_climatology(field, dates, train_mask, count,
                                            include_trend=not args.no_trend)
    climate = climatology.predict(dates)
    np.savez_compressed(output / "climatology.npz", coefficients=climatology.coefficients,
                        reference_year=climatology.reference_year,
                        include_trend=int(climatology.include_trend))
    print(f"climatology ready elapsed={time.monotonic()-started:.1f}s", flush=True)
    train_cases = build_cases(field, count, qa, cloud, dates, lat, lon, climate,
                              train_years, "train", args.train_targets, args.donors)
    validation_cases = build_cases(field, count, qa, cloud, dates, lat, lon, climate,
                                   [validation_year], "validation", args.validation_targets, args.donors)
    print(f"cases train={len(train_cases)} validation={len(validation_cases)} elapsed={time.monotonic()-started:.1f}s", flush=True)
    if not train_cases or not validation_cases:
        raise RuntimeError("Empty train or validation cases")

    # Validation-year climatology is trained on earlier years. Changing every
    # hidden validation label must therefore leave every model input bit exact.
    probe = validation_cases[0]
    day = int(np.flatnonzero(dates == probe["date"])[0])
    donor = int(np.flatnonzero(dates == probe["donor_date"])[0])
    changed = field.copy()
    changed[day][probe["miss"][0].numpy()] *= 100.0
    audit = make_multiyear_case(changed, count, qa, cloud, dates, lat, lon, climate,
                                day, donor, "validation")
    target_isolation = all(torch.equal(probe[key], audit[key]) for key in ("xs", "xt", "xc"))
    if not target_isolation:
        raise AssertionError("Target-isolation audit failed")
    del changed, audit

    baseline = baseline_rows(validation_cases)
    save_csv(output / "baseline_metrics.csv", baseline)
    baseline_summary = {method: mean_metric(baseline, method) for method in sorted({r["method"] for r in baseline})}
    print("baselines " + json.dumps(baseline_summary), flush=True)

    model = MultiYearHeterogeneousFusion()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    groups = case_groups(train_cases)
    history = []
    best_value = float("inf"); best_step = 0; best_state = copy.deepcopy(model.state_dict())

    def validate(step):
        nonlocal best_value, best_step, best_state
        rows = evaluate(model, validation_cases, args.patch)
        value = mean_metric(rows, "multiyear_fusion")
        entry = dict(step=step, validation_mae_log10=value,
                     gate_spatial=float(np.mean([r["gate_spatial"] for r in rows])),
                     gate_temporal=float(np.mean([r["gate_temporal"] for r in rows])),
                     gate_seasonal=float(np.mean([r["gate_seasonal"] for r in rows])))
        history.append(entry)
        if value < best_value:
            best_value=value; best_step=step; best_state=copy.deepcopy(model.state_dict())
        print(json.dumps(entry) + f" elapsed={time.monotonic()-started:.1f}s", flush=True)

    frozen_final = args.fold == "final"
    if not frozen_final:
        validate(0)
    model.train()
    for step in range(1, args.steps+1):
        batch_cases = []
        for _ in range(args.batch):
            group = groups[int(rng.integers(len(groups)))]
            batch_cases.append(group[int(rng.integers(len(group)))])
        crops = [sample_patch(case, args.patch, rng) for case in batch_cases]
        def stack(key):
            return torch.stack([case[key][:, i:i+args.patch, j:j+args.patch]
                                for case, (i, j) in zip(batch_cases, crops)])
        xs, xt, xc, target, mask = map(stack, ("xs", "xt", "xc", "y", "miss"))
        prediction, _ = model(xs, xt, xc)
        loss, diagnostics = mcb_scenario_loss(
            prediction, target, mask, xc[:, 2:3], xt[:, 11:12], xs[:, 7:8], xs[:, :1],
            scenario_weight=args.scenario_weight, guard_weight=args.guard_weight)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        if not frozen_final and (step % args.eval_every == 0 or step == args.steps):
            validate(step); model.train()

    if frozen_final:
        # The held-out year cannot select an intermediate checkpoint.  The
        # training length was frozen from rolling validation before this run.
        best_step = args.steps
        best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), output / "selected.pt")
    selected_rows = evaluate(model, validation_cases, args.patch)
    if frozen_final:
        best_value = mean_metric(selected_rows, "multiyear_fusion")
        history.append(dict(step=args.steps, validation_mae_log10=best_value,
                            gate_spatial=float(np.mean([r["gate_spatial"] for r in selected_rows])),
                            gate_temporal=float(np.mean([r["gate_temporal"] for r in selected_rows])),
                            gate_seasonal=float(np.mean([r["gate_seasonal"] for r in selected_rows]))))
    save_csv(output / "selected_validation_metrics.csv", selected_rows)
    save_csv(output / "training_history.csv", history)
    cases_manifest = [{key: case[key] for key in ("date", "donor_date", "split", "target_coverage",
                                                   "visible_fraction", "hidden_fraction")}
                      for case in train_cases + validation_cases]
    save_csv(output / "cases_manifest.csv", cases_manifest)
    manifest = dict(
        version=VERSION, args=vars(args), data_sha256=sha256(args.data), python=platform.python_version(),
        numpy=np.__version__, torch=torch.__version__, train_years=train_years,
        validation_year=validation_year, train_cases=len(train_cases), validation_cases=len(validation_cases),
        climatology=dict(harmonics="annual+semiannual", trend=not args.no_trend,
                         fit_years=train_years, reference_year=climatology.reference_year),
        fusion="seasonal + target-day spatial + causal 60-day temporal experts; reliability softmax",
        mcb="balanced losses across coverage, seasonal anomaly and temporal-change regimes",
        target_isolation="PASS: hidden validation labels x100 leave xs, xt and xc bit-identical; "
                         "NO2, QA, cloud and count are removed together.",
        selection=("precommitted final training step; held-out year evaluated once after training"
                   if frozen_final else "minimum validation mean case log10 MAE including step zero"),
        best_step=best_step, best_validation_mae_log10=best_value,
        baselines=baseline_summary,
        elapsed_seconds=time.monotonic()-started)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    source = output / "source"; source.mkdir()
    for name in ("research_v2/train_multiyear_fusion.py", "research_v2/multiyear_method.py",
                 "research_v2/prepare_daily_multiyear.py"):
        destination = source / name; destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(name, destination)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
