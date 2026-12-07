"""HOKR paired ablations. No edits to the formal model or input builder."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORMAL = HERE.parent / "q1_three_methods_formal_v1_20261019"
sys.path.insert(0, str(FORMAL))

import torch
import common as C
import data as D
import train as T
import report as R
from models import HOKRHier

ARMS = ("no_reliability", "prior_only")
KEYS = T.CORRECTOR_KEYS["meta"]
OUTPUT = C.RUNS / "q1_hokr_mechanism_v1_20261020"


class MechanismHOKR(HOKRHier):
    def __init__(self, mode, stats, latent_stats):
        if mode not in ("full",) + ARMS:
            raise ValueError(mode)
        # Exactly the same random draws, parameters and buffers as HOKR.
        super().__init__("cams_hidden", stats, latent_stats)
        self.mode = mode

    def analyse(self, kernel_base, prior, observed, keep):
        if self.mode == "prior_only":
            # No analysis solver and no reliability feature. Context, latent,
            # masks, CAMS prior and final observation copy remain unchanged.
            return prior, prior.new_zeros(prior.shape[0]), None
        posterior, score, leave = super().analyse(kernel_base, prior, observed, keep)
        if self.mode == "no_reliability":
            score = torch.zeros_like(score)
        return posterior, score, leave


def run_path(mode, seed):
    if mode == "full":
        return C.run_dir("corrector", seed, "cams_hidden")
    return OUTPUT / f"{mode}_s{seed}_v1"


def cases(seed, split):
    import json
    root = C.seed_cache(seed)
    manifest = json.loads((root / "manifest.json").read_text())
    records = [r for r in manifest["records"] if r["split"] == split]
    if not records:
        raise RuntimeError("empty split")
    years = {"train": {"2022", "2023"}, "dev": {"2024"}}[split]
    if any(r["date"][:4] not in years or r["donor"][:4] not in years for r in records):
        raise RuntimeError("unexpected year in " + split)
    ds = D.SeedCases(records, True)  # includes protected-date guard and file hashes
    ds.bind(root)
    return manifest, ds


def active_parameters(model):
    dormant = ("kernel.", "log_ridge", "local_log_ridge", "local_gain")
    active = sum(p.numel() for name, p in model.named_parameters()
                 if model.mode != "prior_only" or not name.startswith(dormant))
    if model.mode != "full":
        # The last input channel is identically zero; its first-conv weights
        # cannot affect prediction (no weight decay in the fixed optimizer).
        active -= model.body[0].weight[:, -1].numel()
    return active
