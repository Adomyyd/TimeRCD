from __future__ import annotations

import copy
from pathlib import Path

import torch

from .config import ExperimentConfig, validate_config
from .losses import P0_VARIANT, P1_CLEAN_VARIANT
from .models import build_model, prepare_model, unwrap_model
from .paths import EXPERIMENTS_ROOT, resolve_repo_path

DATA_FILES = {
    "path": "experiments/data/400k/dataset_400000_samples_Nonelen_1.0ratio_univariate_attr_set.pkl",
    "manifest_path": "experiments/data/400k/dataset_400000_samples_Nonelen_1.0ratio_univariate_attr_set.manifest.json",
}


def load_legacy_checkpoint(
    checkpoint: str | Path,
    method: str,
    runtime_overrides: dict | None = None,
) -> tuple[ExperimentConfig, torch.nn.Module, int]:
    expected = {"p0": P0_VARIANT, "p1_clean": P1_CLEAN_VARIANT}.get(method)
    if expected is None:
        raise ValueError("method must be 'p0' or 'p1_clean'")
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    saved = payload.get("config")
    if not isinstance(saved, dict):
        raise ValueError("Legacy checkpoint does not contain a training config")
    if saved.get("experiment_id") != expected:
        raise ValueError(f"Legacy checkpoint is {saved.get('experiment_id')}, expected {expected}")
    raw = copy.deepcopy(saved)
    for key, value in DATA_FILES.items():
        raw["data"][key] = str(resolve_repo_path(value))
    raw.setdefault("loss", {})["classification_padding"] = "official"
    if runtime_overrides:
        raw["runtime"].update(runtime_overrides)
    validate_config(raw)
    config = ExperimentConfig(raw=raw, path=path.parent / "config.json")
    model = build_model(raw)
    unwrap_model(model).load_state_dict(payload["model_state_dict"], strict=True)
    model = prepare_model(model, raw).eval()
    return config, model, int(payload.get("epoch", -1))


def default_data_path() -> Path:
    return resolve_repo_path(DATA_FILES["path"])


def default_manifest_path() -> Path:
    return resolve_repo_path(DATA_FILES["manifest_path"])


def experiments_root() -> Path:
    return EXPERIMENTS_ROOT
