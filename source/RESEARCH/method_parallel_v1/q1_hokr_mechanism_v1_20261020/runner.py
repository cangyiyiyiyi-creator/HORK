"""Six fresh, fixed-budget retrainings; 2024 only. Never starts on import."""
import argparse
import json
import time
import numpy as np
import torch
from mechanism import C, D, T, HERE, ARMS, KEYS, MechanismHOKR, cases, run_path, active_parameters
from freeze import verify


def finite_tensors(tensors, label):
    for x in tensors:
        if torch.is_tensor(x) and not torch.isfinite(x).all():
            raise FloatingPointError(label)


def completed(mode, seed, digest):
    out = run_path(mode, seed)
    if not out.exists():
        return False
    if not (out / "manifest.json").exists():
        raise RuntimeError(f"incomplete run retained; do not overwrite: {out}")
    m = json.loads((out / "manifest.json").read_text())
    if m["source_freeze"] != digest or m["actual_steps"] != C.CORRECTOR_STEPS:
        raise RuntimeError("completed run provenance/budget mismatch")
    for name, field in (("selected.pt", "checkpoint_sha256"),
                        ("last.pt", "last_checkpoint_sha256"),
                        ("selected_dev.json", "selected_dev_sha256")):
        if C.sha(out / name) != m[field]:
            raise RuntimeError("completed run changed: " + name)
    history = json.loads((out / "history.json").read_text())
    if [r["step"] for r in history] != list(range(0, 2401, 200)):
        raise RuntimeError("validation opportunities changed")
    return True


def reference_gate(seed, device):
    manifest, dev = cases(seed, "dev")
    model = MechanismHOKR("full", manifest["statistics"], manifest["latent_statistics"]).to(device)
    path = run_path("full", seed)
    model.load_state_dict(torch.load(path / "selected.pt", map_location=device, weights_only=True))
    rows = T.evaluate_corrector(model, dev, device, KEYS)
    T.compare_rows(rows, json.loads((path / "selected_dev.json").read_text()),
                   "full_HOKR_replay")
    print(json.dumps({"reference_gate": "PASS", "seed": seed, "cases": len(rows)}), flush=True)
    return {"seed": seed, "cases": len(rows), "passed": True, "mae_atol": 1e-10}


def train_one(mode, seed, digest, reference):
    if completed(mode, seed, digest):
        print(f"verified complete: {mode} s{seed}", flush=True)
        return
    device = T.setup(seed)  # resets RNG after reference replay, TF32 disabled
    manifest, train = cases(seed, "train")
    _, dev = cases(seed, "dev")
    model = MechanismHOKR(mode, manifest["statistics"], manifest["latent_statistics"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    groups = [[i for i, r in enumerate(train.records) if r["region"] == region]
              for region in C.REGIONS]
    if not all(groups):
        raise RuntimeError("empty training region")
    out = run_path(mode, seed)
    out.mkdir(parents=True, exist_ok=False)
    C.write(out / "STARTED.json", {"source_freeze": digest, "mode": mode, "seed": seed,
                                  "reference_gate": reference, "torch": torch.__version__})
    history, losses, best_rows = [], [], None
    stopping = T.EarlyStopping(4)  # selection bookkeeping only, no early exit
    start = time.monotonic()
    for step in range(C.CORRECTOR_STEPS + 1):
        if step:
            group = groups[int(rng.integers(3))]
            batch = [train[group[int(rng.integers(len(group)))]] for _ in range(4)]
            model.train()
            pred = model(*T.stack(batch, KEYS, device))
            finite_tensors([pred], "nonfinite prediction")
            y, mask = T.stack(batch, ("y", "miss"), device)
            mask = mask.bool()
            if not mask.any():
                raise RuntimeError("empty training score mask")
            loss = (pred - y).abs()[mask].mean()
            finite_tensors([loss], "nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            finite_tensors([p.grad for p in model.parameters() if p.grad is not None],
                           "nonfinite gradient")
            # No extra clipping: same Adam update as formal HOKR.
            optimizer.step()
            finite_tensors(model.parameters(), "nonfinite parameter")
            finite_tensors([v for state in optimizer.state.values() for v in state.values()],
                           "nonfinite optimizer state")
            losses.append({"step": step, "loss": float(loss.detach().cpu())})
            if step % 100 == 0:
                C.write(out / "progress.json", {"step": step, "cap": 2400,
                                              "seconds": time.monotonic() - start})
                C.write(out / "losses.json", losses)
        if step % C.VALIDATION_EVERY == 0:
            rows = T.evaluate_corrector(model, dev, device, KEYS)
            value = D.macro(rows)
            if not np.isfinite(value):
                raise FloatingPointError("macro")
            if step == 0:
                T.compare_rows(rows, json.loads((C.seed_cache(seed) / "teacher_dev.json").read_text()),
                               "zero_adapter")
            improved, _ = stopping.update(value, step)
            history.append({"step": step, "macro_mae": value})
            C.write(out / f"dev_step{step:04d}.json", rows)
            C.write(out / "history.json", history)
            if improved:
                best_rows = rows
                torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                           out / "selected.pt")
            print(json.dumps({"mode": mode, "seed": seed, **history[-1]}), flush=True)
    if step != 2400 or len(history) != 13:
        raise RuntimeError("fixed budget violated")
    torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, out / "last.pt")
    C.write(out / "selected_dev.json", best_rows)
    C.write(out / "losses.json", losses)
    verify()
    C.write(out / "manifest.json", {
        "mode": mode, "seed": seed, "source_freeze": digest, "actual_steps": step,
        "selected_step": stopping.best_step, "macro_mae": stopping.best,
        "validation_opportunities": len(history), "early_stopping": False,
        "parameters_total": sum(p.numel() for p in model.parameters()),
        "parameters_effectively_active": active_parameters(model),
        "teacher_sha256": manifest["teacher_sha256"],
        "checkpoint_sha256": C.sha(out / "selected.pt"),
        "last_checkpoint_sha256": C.sha(out / "last.pt"),
        "selected_dev_sha256": C.sha(out / "selected_dev.json"),
        "seconds": time.monotonic() - start, "no_2025": True,
        "reference_gate": reference})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=C.SEEDS, required=True)
    p.add_argument("--arm", choices=ARMS + ("both",), default="both")
    args = p.parse_args()
    digest = verify()
    modes = ARMS if args.arm == "both" else (args.arm,)
    if not all(completed(m, args.seed, digest) for m in modes):
        gate = reference_gate(args.seed, T.setup(args.seed))
        for mode in modes:
            train_one(mode, args.seed, digest, gate)
