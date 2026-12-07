"""Precommitted spatial and temporal development protocol for v3.

The protocol deliberately separates method development from the spatially
locked Pearl River Delta evaluation.  Preparing the files is allowed; model
selection code must reject the locked region unless ``--unlock-final`` is
explicitly supplied after the method configuration has been frozen.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Region:
    key: str
    name: str
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    role: str


REGIONS = {
    "ncp": Region("ncp", "North China Plain", 34.0, 41.0, 112.0, 120.0, "development"),
    "yrd": Region("yrd", "Yangtze River Delta", 27.0, 34.0, 115.0, 123.0, "development"),
    "scb": Region("scb", "Sichuan Basin", 27.0, 33.0, 101.5, 108.5, "development"),
    "prd": Region("prd", "Pearl River Delta", 21.0, 25.0, 109.0, 116.0, "locked_spatial_test"),
}

PROTOCOL = {
    "version": "q1-protocol-v1",
    "development_regions": ["ncp", "yrd", "scb"],
    "locked_spatial_region": "prd",
    "training_years": [2021, 2022, 2023],
    "temporal_validation_year": 2024,
    "reused_comparison_year": 2025,
    "selection_metric": "macro mean log10-MAE across development regions and months",
    "selection_rule": (
        "Architecture, losses, training length and seeds are selected with 2021-2023 training "
        "and 2024 validation in development regions only. PRD metrics remain unread until a "
        "configuration hash is frozen. 2025 is reported as a reused comparison year, not a "
        "pristine temporal blind test."
    ),
    "natural_gap_rule": (
        "Artificial donor masks measure controlled reconstruction. Claims about natural gaps "
        "require an independent coincident source such as GEMS, Pandora or another satellite."
    ),
}


def write_protocol(path: str | Path) -> None:
    payload = dict(PROTOCOL)
    payload["regions"] = {key: asdict(value) for key, value in REGIONS.items()}
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def assert_region_available(region: str, unlock_final: bool = False) -> None:
    if region not in REGIONS:
        raise KeyError(f"Unknown region: {region}")
    if REGIONS[region].role == "locked_spatial_test" and not unlock_final:
        raise PermissionError(
            "PRD is the locked spatial test. Freeze the selected configuration and pass "
            "unlock_final=True only for the one-time final evaluation."
        )

