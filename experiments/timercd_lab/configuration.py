from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .config import ExperimentConfig, load_config, validate_config
from .paths import EXPERIMENTS_ROOT, resolve_repo_path

METHODS = {
    "p0": ("p0.json", "p0_mask_x"),
    "p1_clean": ("p1_clean.json", "p1_mask_x_normal_clean"),
}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must be a JSON object: {path}")
    return value


def _merge(base: dict, overlay: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def resolve_config(
    method: str,
    protocol: str = "stable_400k",
    runtime: str = "single_gpu",
    *,
    batch_size: int | None = None,
    epochs: int | None = None,
    max_samples: int | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> ExperimentConfig:
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {sorted(METHODS)}")
    config_root = EXPERIMENTS_ROOT / "configs"
    method_file, experiment_id = METHODS[method]
    sources = {
        "method": config_root / "methods" / method_file,
        "protocol": config_root / "protocols" / f"{protocol}.json",
        "runtime": config_root / "runtimes" / f"{runtime}.json",
    }
    for path in sources.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    raw: dict[str, Any] = {}
    for path in sources.values():
        raw = _merge(raw, _read(path))
    raw["schema_version"] = 1
    raw["experiment_id"] = experiment_id
    raw.pop("method", None)
    for key in ("parallel", "gpu_ids"):
        if key in raw:
            raw["runtime"][key] = raw.pop(key)
    raw.pop("devices", None)
    raw["runtime"].pop("devices", None)
    if batch_size is not None:
        raw["optimization"]["batch_size"] = int(batch_size)
    if epochs is not None:
        raw["optimization"]["epochs"] = int(epochs)
    if max_samples is not None:
        raw["split"]["max_samples"] = int(max_samples)
    if diagnostics is not None:
        raw["diagnostics"] = diagnostics
    validate_config(raw)
    raw["data"]["path"] = str(resolve_repo_path(raw["data"]["path"]))
    raw["data"]["manifest_path"] = str(resolve_repo_path(raw["data"]["manifest_path"]))
    provenance = Path(f"<composed:{method}+{protocol}+{runtime}>")
    return ExperimentConfig(raw=raw, path=provenance)


def load_legacy_config(path: str | Path) -> ExperimentConfig:
    """Load a historical run config for read-only evaluation of legacy checkpoints."""
    return load_config(path)
