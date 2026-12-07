"""Leakage-audited monthly TROPOMI-only benchmark. Run as a module.

python -m research_v2.benchmark --out RESEARCH/runs/monthly_v2
This is an internal controlled comparison, not a reproduction of PCNN papers.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import time

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
import torch
from torch import nn

from research_v2.protocol import random_block_mask, aligned_origin, linear_area_mean
from train_fusion import load_monthly, build_model

VERSION = "tropomi-only-v2.0"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_inputs(observed_linear, lat, lon, neighbors=24):
    """Only observed data enter this function; missing values MUST be NaN.

    Coordinates use a local equal-distance approximation in km. Targets and
    pre-mask fields are deliberately absent from this API. Too few observations
    cause explicit failure rather than silent filling from hidden data.
    """
    values = np.asarray(observed_linear, dtype=np.float64)
    keep = np.isfinite(values) & (values > 0)
    if keep.sum() < 3:
        raise ValueError("Spatial RBF needs at least three observations")
    xx, yy = np.meshgrid((lon - np.mean(lon)) * 111.0 * np.cos(np.deg2rad(np.mean(lat))),
                         (lat - np.mean(lat)) * 111.0)
    points = np.column_stack((xx[keep], yy[keep]))
    targets = np.column_stack((xx[~keep], yy[~keep]))
    logs = np.zeros(values.shape, dtype=np.float64)
    logs[keep] = np.log10(values[keep])
    base = logs.copy()
    fallback = False
    if len(targets):
        try:
            rbf = RBFInterpolator(points, logs[keep], neighbors=min(neighbors, len(points)),
                                  kernel="linear", smoothing=0.01, degree=0)
            base[~keep] = rbf(targets)
        except np.linalg.LinAlgError:
            fallback = True
            dist, ids = cKDTree(points).query(targets, k=min(8, len(points)))
            weights = 1 / np.maximum(dist, 1e-6) ** 2
            base[~keep] = (weights * logs[keep][ids]).sum(-1) / weights.sum(-1)
    if not np.isfinite(base).all():
        raise FloatingPointError("Nonfinite RBF prediction")
    xa = np.stack((base, keep)).astype("float32")
    xb = np.stack((logs, keep)).astype("float32")
    distance = cKDTree(points).query(np.column_stack((xx.ravel(), yy.ravel())))[0].reshape(values.shape)
    return {"xa": torch.from_numpy(xa), "xb": torch.from_numpy(xb),
            "base": base.astype("float32"), "keep": keep, "distance_km": distance,
            "rbf_fallback": fallback}


def prepare_case(field, valid, lat, lon, frac, mask_seed, month, split):
    visible = random_block_mask(*field.shape, frac, np.random.default_rng(mask_seed))
    keep = valid & visible
    observed = np.where(keep, field, np.nan)
    case = prepare_inputs(observed, lat, lon)
    # The following values are exclusively used as labels, loss masks and metrics.
    y = np.zeros(field.shape, dtype="float32")
    y[valid] = np.log10(field[valid])
    case.update(y=torch.from_numpy(y[None]), miss=torch.from_numpy((valid & ~keep)[None]),
                linear=field, valid=valid, month=str(month), split=split,
                frac=float(frac), mask_seed=int(mask_seed),
                realized_grid=float((~visible).mean()),
                realized_valid=float((valid & ~keep).sum() / valid.sum()))
    return case


class PlainCNN(nn.Module):
    def __init__(self, width):
        super().__init__()
        layers = []
        for incoming in (4, width, width):
            layers += [nn.Conv2d(incoming, width, 3, padding=1), nn.GroupNorm(1, width), nn.GELU()]
        layers += [nn.Conv2d(width, 2, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, xa, xb):
        return self.net(torch.cat((xa, xb), 1))


class NoAttention(nn.Module):
    """Same evidence3 local projection/residual path, spatial masks fixed at one."""
    def __init__(self):
        super().__init__()
        original = build_model("evidence3", 2, 2)
        self.projection = original.projection
        self.residual = original.residual
        self.residual_logit = original.residual_logit
        self.residual_max = original.residual_max

    def forward(self, xa, xb):
        a, b = self.projection(xa), self.projection(xb)
        delta = self.residual(torch.cat((a, b, (a - b).abs()), 1))
        return xa + xb + self.residual_max * self.residual_logit.sigmoid() * delta


class ResidualReconstructor(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind == "cnn":
            target = sum(p.numel() for p in build_model("evidence3", 2, 2).parameters())
            # Exact parameter formula for PlainCNN: 18*w*w + 47*w + 2.
            width = min(range(16, 129), key=lambda w: abs(18*w*w + 47*w + 2 - target))
            self.backbone = PlainCNN(width)
        elif kind == "noattention":
            self.backbone = NoAttention()
        else:
            self.backbone = build_model(kind, 2, 2)
        self.head = nn.Conv2d(2, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, xa, xb):
        output = self.backbone(xa, xb)
        if isinstance(output, tuple):
            output = output[0]
        prediction = xa[:, :1] + self.head(output)
        # Exact observation preservation is shared by every reported method.
        return torch.where(xa[:, 1:2] > 0.5, xa[:, :1], prediction)


def tiled_predict(model, case, patch, batch_size=16):
    """Train-sized overlapping tiles avoid global-normalization size changes."""
    h, w = case["base"].shape
    def starts(n):
        return sorted(set(list(range(0, n - patch + 1, patch // 2)) + [n - patch]))
    positions = [(i, j) for i in starts(h) for j in starts(w)]
    total = np.zeros((h, w), dtype="float64")
    weights = np.zeros_like(total)
    # Nonzero triangular weights preserve coverage at external domain edges.
    t = np.maximum(0.1, 1 - np.abs(np.linspace(-1, 1, patch)))
    tile_weight = t[:, None] * t[None, :]
    with torch.no_grad():
        for start in range(0, len(positions), batch_size):
            pos = positions[start:start + batch_size]
            a = torch.stack([case["xa"][:, i:i+patch, j:j+patch] for i, j in pos])
            b = torch.stack([case["xb"][:, i:i+patch, j:j+patch] for i, j in pos])
            predictions = model(a, b).numpy()[:, 0]
            for (i, j), prediction in zip(pos, predictions):
                total[i:i+patch, j:j+patch] += prediction * tile_weight
                weights[i:i+patch, j:j+patch] += tile_weight
    result = total / weights
    return np.where(case["keep"], case["base"], result)


def score(pred_log, case, lat):
    valid, miss = case["valid"], case["miss"][0].numpy()
    truth_log = case["y"][0].numpy()
    if not np.isfinite(pred_log).all():
        raise FloatingPointError("Nonfinite model output")
    pred = np.power(10., pred_log)
    if not np.isfinite(pred).all():
        raise FloatingPointError("Linear prediction overflow")
    err = pred - case["linear"]
    hot = miss & (case["linear"] >= np.quantile(case["linear"][valid], .95))
    def mae(mask):
        return float(np.abs(err[mask]).mean()) if mask.any() else float("nan")
    common_true = torch.tensor(np.where(valid, case["linear"], np.nan))[None, None]
    common_pred = torch.tensor(np.where(valid, pred, np.nan))[None, None]
    coarse_err = linear_area_mean(common_pred, 5, lat) - linear_area_mean(common_true, 5, lat)
    area = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], valid.shape)
    return dict(mae_log10=float(np.abs(pred_log[miss] - truth_log[miss]).mean()),
                mae_linear=mae(miss), rmse_linear=float(np.sqrt(np.mean(err[miss] ** 2))),
                bias_linear=float(err[miss].mean()), hot_mae_linear=mae(hot),
                hot_bias_linear=float(err[hot].mean()) if hot.any() else float("nan"),
                coarse_mae_linear=float(coarse_err[torch.isfinite(coarse_err)].abs().mean()),
                total_relative_bias=float((err[valid] * area[valid]).sum() /
                                          (case["linear"][valid] * area[valid]).sum()),
                near_mae_linear=mae(miss & (case["distance_km"] <= 25)),
                far_mae_linear=mae(miss & (case["distance_km"] > 25)),
                n_missing=int(miss.sum()), n_hot=int(hot.sum()),
                realized_grid=case["realized_grid"], realized_valid=case["realized_valid"])


def validation_mae(model, cases, patch):
    model.eval()
    return float(np.mean([np.abs(tiled_predict(model, c, patch)[c["miss"][0].numpy()] -
                                c["y"][0].numpy()[c["miss"][0].numpy()]).mean() for c in cases]))


def save_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc", default="anhui_2024_2025_monthly_0.05deg.nc")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="cnn,noattention,evidence3,unet")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--train-masks", type=int, default=4)
    ap.add_argument("--eval-masks", type=int, default=3)
    ap.add_argument("--fractions", default="0.35,0.65")
    ap.add_argument("--patch", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    field, count, lat, lon, months = load_monthly(args.nc)
    field, count, lat, lon = field[:, :105, :95], count[:, :105, :95], lat[:105], lon[:95]
    if list(months) != [f"{y}{m:02}" for y in (2024, 2025) for m in range(1, 13)]:
        raise ValueError("This frozen monthly protocol expects Jan 2024 through Dec 2025")
    valid = np.isfinite(field) & (field > 0) & (count >= 2)
    splits = {"train": list(range(12)), "validation": list(range(12, 18)), "test": list(range(18, 24))}
    fractions = [float(x) for x in args.fractions.split(",")]
    models = args.models.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    manifest = dict(version=VERSION, args=vars(args), splits={k: [str(months[i]) for i in v] for k,v in splits.items()},
                    data_sha256=sha256(args.nc), units="linear: 1e15 molecules/cm2; log: log10(linear)",
                    python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                    source_sha256={p:sha256(p) for p in ["research_v2/benchmark.py", "research_v2/protocol.py",
                                                       "train_fusion.py", "fusion_kit/fuse.py"]},
                    note="Monthly feasibility study. Test months were examined in historical v1 research, so not historically blind.",
                    selection="minimum validation log10 MAE, including step-zero RBF; test evaluated after all model selection",
                    missingness="whole 12x12 blocks; report realized fraction; same masks and examples for all models",
                    input="TROPOMI visible observations and their RBF interpolation only; no oracle/OMI coarse channel",
                    excluded_nonpositive=int((np.isfinite(field) & (field <= 0)).sum()),
                    excluded_low_count=int((np.isfinite(field) & (count < 2)).sum()))
    for relative in ["research_v2/__init__.py", "research_v2/benchmark.py", "research_v2/protocol.py",
                     "train_fusion.py", "fusion_kit/__init__.py", "fusion_kit/fuse.py",
                     "fusion_kit/consistency.py", "fusion_kit/losses.py"]:
        destination = out / "source" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(relative, destination)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=True), flush=True)
    cases = {k: [] for k in splits}
    mask_manifest = []
    for split, indices in splits.items():
        n_masks = args.train_masks if split == "train" else args.eval_masks
        for i in indices:
            for fidx, fraction in enumerate(fractions):
                for rep in range(n_masks):
                    mask_seed = 100000 + 1000*i + 100*fidx + rep
                    case = prepare_case(field[i], valid[i], lat, lon, fraction, mask_seed, months[i], split)
                    cases[split].append(case)
                    mask_manifest.append({k:case[k] for k in ["month","split","frac","mask_seed","realized_grid","realized_valid","rbf_fallback"]})
        print(f"prepared {split}: {len(cases[split])} cases", flush=True)
    save_csv(out / "masks.csv", mask_manifest)
    # Deterministic probe: change every hidden valid target, inputs must stay equal.
    probe = cases["train"][0]
    perturbed = field[0].copy()
    perturbed[probe["miss"][0].numpy()] *= 100
    changed = prepare_case(perturbed, valid[0], lat, lon, probe["frac"], probe["mask_seed"], months[0], "train")
    assert torch.equal(probe["xa"], changed["xa"]) and torch.equal(probe["xb"], changed["xb"])
    print("hidden-target perturbation audit: PASS", flush=True)
    history, selections = [], []
    for kind in models:
        for seed in seeds:
            torch.manual_seed(seed)
            model = ResidualReconstructor(kind)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            rng = np.random.default_rng(seed + 5000)
            best = validation_mae(model, cases["validation"], args.patch)
            best_step, best_state = 0, copy.deepcopy(model.state_dict())
            history.append(dict(model=kind, seed=seed, step=0, validation_mae_log10=best, training_loss=float("nan")))
            t0 = time.monotonic()
            for step in range(1, args.steps + 1):
                model.train()
                aa, bb, yy, mm = [], [], [], []
                for _ in range(args.batch):
                    c = cases["train"][int(rng.integers(len(cases["train"])))]
                    i = aligned_origin(field.shape[1], args.patch, 5, rng)
                    j = aligned_origin(field.shape[2], args.patch, 5, rng)
                    sl = (slice(None), slice(i,i+args.patch), slice(j,j+args.patch))
                    aa.append(c["xa"][sl]); bb.append(c["xb"][sl]); yy.append(c["y"][sl]); mm.append(c["miss"][sl])
                a,b,y,m = map(torch.stack, (aa,bb,yy,mm))
                prediction = model(a,b)
                loss = (prediction[m] - y[m]).abs().mean() if m.any() else prediction.sum()*0
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"nonfinite loss: {kind}, {seed}, {step}")
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                if step % args.eval_every == 0 or step == args.steps:
                    val = validation_mae(model, cases["validation"], args.patch)
                    history.append(dict(model=kind, seed=seed, step=step, validation_mae_log10=val, training_loss=float(loss)))
                    if val < best:
                        best, best_step, best_state = val, step, copy.deepcopy(model.state_dict())
                    print(f"{kind} seed={seed} step={step}/{args.steps} val={val:.6f} best={best:.6f}@{best_step} elapsed={time.monotonic()-t0:.1f}s", flush=True)
                    save_csv(out / "training_history.csv", history)
            torch.save(best_state, out / f"{kind}_seed{seed}.pt")
            selections.append(dict(model=kind, seed=seed, best_step=best_step, validation_mae_log10=best,
                                   parameters=sum(p.numel() for p in model.parameters()), seconds=time.monotonic()-t0))
            save_csv(out / "selections.csv", selections)
    # No test metrics are computed before all checkpoints have been selected.
    rows = []
    def add_results(name, seed, model=None):
        for c in cases["test"]:
            prediction = c["base"] if model is None else tiled_predict(model,c,args.patch)
            rows.append(dict(model=name, seed=seed, month=c["month"], fraction=c["frac"], mask_seed=c["mask_seed"],
                             **score(prediction,c,lat)))
    add_results("rbf", -1)
    for selection in selections:
        kind, seed = selection["model"], selection["seed"]
        model = ResidualReconstructor(kind)
        model.load_state_dict(torch.load(out / f"{kind}_seed{seed}.pt", weights_only=True))
        model.eval()
        add_results(kind, seed, model)
        print(f"test completed: {kind} seed={seed}", flush=True)
    save_csv(out / "test_cases.csv", rows)
    (out / "COMPLETE.json").write_text(json.dumps({"status":"complete","test_rows":len(rows)}),encoding="utf-8")
    print(f"COMPLETE: {out}", flush=True)


if __name__ == "__main__":
    main()
