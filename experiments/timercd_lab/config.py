from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .data import file_manifest
from .losses import (
    NORMAL_REFERENCE_VARIANTS,
    P0_VARIANT,
    P1_CLEAN_VARIANT,
    reference_conflict_atol,
    validate_classification_padding,
)
from .models import build_model, validate_parallel_config
from .paths import resolve_repo_path

VARIANTS = {P0_VARIANT, P1_CLEAN_VARIANT}
BATCH_SAMPLERS = {"sequential", "length_bucket"}


@dataclass(frozen=True)
class ExperimentConfig:
    raw: dict[str, Any]
    path: Path

    @property
    def experiment_id(self) -> str:
        return str(self.raw["experiment_id"])

    @property
    def data_path(self) -> Path:
        return Path(self.raw["data"]["path"])

    @property
    def manifest_path(self) -> Path:
        return Path(self.raw["data"]["manifest_path"])

    @property
    def seed(self) -> int:
        return int(self.raw["runtime"]["seed"])

    @property
    def device(self) -> str:
        return str(self.raw["runtime"]["device"])

    def as_dict(self) -> dict[str, Any]:
        return self.raw


def load_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path).resolve()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    validate_config(raw)
    raw["loss"].setdefault("classification_padding", "official")
    raw["data"]["path"] = str(resolve_repo_path(raw["data"]["path"]))
    raw["data"]["manifest_path"] = str(resolve_repo_path(raw["data"]["manifest_path"]))
    return ExperimentConfig(raw=raw, path=config_path)


def validate_config(raw: dict[str, Any]) -> None:
    required = {
        "schema_version", "experiment_id", "data", "split", "input", "model",
        "loss", "optimization", "runtime", "evaluation",
    }
    missing = required - set(raw)
    unknown = set(raw) - required - {"diagnostics"}
    if missing:
        raise ValueError(f"Missing config fields: {sorted(missing)}")
    if unknown:
        raise ValueError(f"Unknown config fields: {sorted(unknown)}")
    if raw["experiment_id"] not in VARIANTS:
        raise ValueError(f"Unsupported experiment_id: {raw['experiment_id']}; expected {sorted(VARIANTS)}")
    for key, value in {"input_mode": "masked_x", "target": "x", "mask_unit": "patch"}.items():
        if raw["input"].get(key) != value:
            raise ValueError(f"input.{key} must be {value!r}")
    if not 0.0 < float(raw["input"].get("mask_ratio", 0.15)) < 1.0:
        raise ValueError("input.mask_ratio must be between 0 and 1")
    if int(raw["input"]["mask_patch_size"]) <= 0 or int(raw["model"]["patch_size"]) <= 0:
        raise ValueError("patch sizes must be positive")
    if int(raw["model"]["num_features"]) != 1:
        raise ValueError("Only num_features=1 is supported")
    retired_model_fields = {"final_norm", "anomaly_head_mode", "sublayer_norm"} & set(raw["model"])
    if retired_model_fields:
        raise ValueError(f"Retired model fields are not supported: {sorted(retired_model_fields)}")
    max_samples = raw["split"].get("max_samples")
    if max_samples is not None and (type(max_samples) is not int or max_samples < 2):
        raise ValueError("split.max_samples must be null or an integer >= 2")
    normal_weight = float(raw["loss"].get("normal_reference_weight", 0))
    weights = [float(raw["loss"][key]) for key in ("reconstruction_weight", "classification_weight")] + [normal_weight]
    if not all(math.isfinite(weight) and weight >= 0 for weight in weights):
        raise ValueError("loss weights must be finite and non-negative")
    if raw["experiment_id"] in NORMAL_REFERENCE_VARIANTS and normal_weight <= 0:
        raise ValueError("P1-clean requires positive loss.normal_reference_weight")
    if raw["experiment_id"] == P0_VARIANT and normal_weight != 0:
        raise ValueError("P0 has no normal reference head")
    if raw["experiment_id"] == P1_CLEAN_VARIANT:
        if float(raw["loss"].get("normal_reference_conflict_atol", 1e-5)) != 1e-5:
            raise ValueError("P1-clean conflict tolerance is frozen at 1e-5")
    validate_classification_padding(raw["loss"].get("classification_padding", "official"))
    if float(raw["loss"]["reconstruction_weight"]) + float(raw["loss"]["classification_weight"]) <= 0:
        raise ValueError("at least one primary loss weight must be positive")
    if int(raw["optimization"]["batch_size"]) <= 0 or int(raw["optimization"]["epochs"]) <= 0:
        raise ValueError("batch_size and epochs must be positive")
    if int(raw["optimization"]["log_freq"]) <= 0:
        raise ValueError("optimization.log_freq must be positive")
    if raw["optimization"].get("batch_sampler", "sequential") not in BATCH_SAMPLERS:
        raise ValueError("optimization.batch_sampler must be 'sequential' or 'length_bucket'")
    if int(raw["optimization"].get("bucket_multiplier", 50)) <= 0:
        raise ValueError("optimization.bucket_multiplier must be positive")
    if not raw["data"]["path"] or not raw["data"]["manifest_path"]:
        raise ValueError("data paths must be provided")
    _validate_diagnostics(raw)
    validate_optimization(raw["optimization"])
    validate_parallel_config(raw)


def _validate_diagnostics(raw: dict[str, Any]) -> None:
    if "diagnostics" not in raw:
        return
    diagnostic = raw["diagnostics"]
    allowed = {
        "enabled", "every_batch", "reference_epoch0", "loss_threshold", "grad_threshold", "start_epoch",
        "stop_on_mismatch", "detailed", "detail_interval", "snapshot_interval", "max_events",
    }
    if not isinstance(diagnostic, dict) or set(diagnostic) - allowed:
        raise ValueError("Invalid diagnostics fields")
    for key in ("enabled", "detailed", "stop_on_mismatch"):
        if not isinstance(diagnostic.get(key, False), bool):
            raise ValueError(f"diagnostics.{key} must be boolean")
    if diagnostic.get("every_batch", True) is not True:
        raise ValueError("diagnostics records every batch")
    if int(diagnostic.get("snapshot_interval", 0)) < 0 or int(diagnostic.get("detail_interval", 100)) < 1:
        raise ValueError("Invalid diagnostics intervals")
    if int(diagnostic.get("max_events", 6)) < 1 or int(diagnostic.get("start_epoch", 1)) < 0:
        raise ValueError("Invalid diagnostics event count or start epoch")
    if diagnostic.get("snapshot_interval", 0) and not diagnostic.get("detailed", False):
        raise ValueError("diagnostics.snapshot_interval requires detailed diagnostics")
    for key, default in (("loss_threshold", 10), ("grad_threshold", 1000)):
        value = float(diagnostic.get(key, default))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"diagnostics.{key} must be finite and positive")


def validate_optimization(options: dict) -> None:
    weight_decay = float(options.get("weight_decay", 0.0))
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("optimization.weight_decay must be finite and non-negative")
    grad_accum_steps = options.get("grad_accum_steps", 1)
    if isinstance(grad_accum_steps, bool) or not isinstance(grad_accum_steps, int) or grad_accum_steps < 1:
        raise ValueError("optimization.grad_accum_steps must be an integer >= 1")
    wd_2d_only = options.get("weight_decay_2d_only", False)
    if not isinstance(wd_2d_only, bool):
        raise ValueError("optimization.weight_decay_2d_only must be boolean")
    clip = options.get("gradient_clip_norm")
    if clip is not None and (not math.isfinite(float(clip)) or float(clip) <= 0):
        raise ValueError("gradient_clip_norm must be finite and positive")
    schedule = options.get("lr_schedule")
    if schedule is None:
        return
    if set(schedule) != {"kind", "warmup_epochs", "total_epochs", "min_lr", "start_factor"}:
        raise ValueError("Invalid lr_schedule fields")
    if schedule["kind"] != "warmup_cosine":
        raise ValueError("lr_schedule.kind must be warmup_cosine")
    peak = float(options["learning_rate"])
    minimum, factor = float(schedule["min_lr"]), float(schedule["start_factor"])
    warm, total = int(schedule["warmup_epochs"]), int(schedule["total_epochs"])
    if not (math.isfinite(peak) and 0 <= minimum <= peak and 0 < factor <= 1):
        raise ValueError("Invalid schedule learning rates or start_factor")
    if not (1 <= warm < total and int(options["epochs"]) <= total):
        raise ValueError("Require 1 <= warmup_epochs < total_epochs and epochs <= total_epochs")


def run_audit(config: ExperimentConfig) -> dict:
    if not config.data_path.is_file():
        raise FileNotFoundError(config.data_path)
    if not config.manifest_path.is_file():
        raise FileNotFoundError(config.manifest_path)
    manifest = file_manifest(config.data_path, config.manifest_path)
    declared = manifest["declared"]
    declared_config = declared.get("config", {})
    if declared_config.get("is_multivariate") is not False or declared_config.get("num_features") != 1:
        raise ValueError("Manifest must declare the existing univariate dataset")
    actual_samples = int(declared.get("actual_samples", 0))
    max_samples = config.raw["split"].get("max_samples")
    if max_samples is not None and max_samples > actual_samples:
        raise ValueError(f"split.max_samples ({max_samples}) exceeds dataset size ({actual_samples})")
    effective_samples = int(max_samples if max_samples is not None else actual_samples)
    train_samples = int(effective_samples * float(config.raw["split"]["train_ratio"]))
    test_samples = effective_samples - train_samples
    if train_samples <= 0 or test_samples <= 0:
        raise ValueError("train/test split must both be non-empty")
    model = build_model(config.raw)
    return {
        "status": "passed",
        "experiment_id": config.experiment_id,
        "data_manifest": manifest,
        "train_samples": train_samples,
        "test_samples": test_samples,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "protocol_checks": {
            "input_mode": config.raw["input"]["input_mode"],
            "target": config.raw["input"]["target"],
            "normal_reference_conflict_atol": reference_conflict_atol(config.raw),
            "normal_reference_target": "x0" if model.normal_reference_head is not None else None,
            "normal_reference_weight": float(config.raw["loss"].get("normal_reference_weight", 0)),
            "encoder_patch_size": model.encoder.patch_size,
            "max_samples": max_samples,
            "mask_patch_size": int(config.raw["input"]["mask_patch_size"]),
            "mask_ratio": float(config.raw["input"]["mask_ratio"]),
            "batch_sampler": str(config.raw["optimization"].get("batch_sampler", "sequential")),
            "batch_size": int(config.raw["optimization"]["batch_size"]),
            "grad_accum_steps": int(config.raw["optimization"].get("grad_accum_steps", 1)),
            "weight_decay": float(config.raw["optimization"]["weight_decay"]),
            "weight_decay_2d_only": bool(config.raw["optimization"].get("weight_decay_2d_only", False)),
            "encoder_token_visible_if_any_point_visible": True,
            "classification_padding": config.raw["loss"].get("classification_padding", "official"),
            "classification_uses_valid_mask": False,
            "padding_label_is_not_used_as_normal": False,
        },
    }
