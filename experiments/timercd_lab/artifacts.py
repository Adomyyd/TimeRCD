from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from .config import ExperimentConfig
from .paths import EXPERIMENTS_ROOT, REPO_ROOT

RUNS_ROOT = EXPERIMENTS_ROOT / "runs"
REGISTRY_PATH = RUNS_ROOT / "registry.jsonl"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def environment_record(config: ExperimentConfig) -> dict[str, Any]:
    return {
        "created_utc": utc_now(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "requested_device": config.device,
        "parallel": config.raw["runtime"].get("parallel", "none"),
        "gpu_ids": config.raw["runtime"].get("gpu_ids"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "visible_gpus": [
            {"id": index, "name": torch.cuda.get_device_name(index)}
            for index in range(torch.cuda.device_count())
        ],
        "git_revision": git_revision(),
    }


def _portable(raw: dict[str, Any]) -> dict[str, Any]:
    result = json.loads(json.dumps(raw))
    for key in ("path", "manifest_path"):
        value = Path(result["data"][key])
        try:
            result["data"][key] = str(value.resolve().relative_to(REPO_ROOT))
        except ValueError:
            pass
    return result


class RunStore:
    def __init__(self, run_id: str):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{2,127}", run_id):
            raise ValueError("run-id must be 3-128 characters: letters, digits, '.', '_' or '-'")
        self.run_id = run_id
        self.path = RUNS_ROOT / run_id
        if self.path.exists():
            raise FileExistsError(f"Run directory already exists: {self.path}")

    def create(self, config: ExperimentConfig, command: list[str], mode: str) -> dict[str, Any]:
        for name in ("metrics", "checkpoints", "diagnostics"):
            (self.path / name).mkdir(parents=True, exist_ok=True)
        write_json(self.path / "config.json", _portable(config.raw))
        (self.path / "command.txt").write_text(" ".join(command) + "\n", encoding="utf-8")
        write_json(self.path / "environment.json", environment_record(config))
        status = {"run_id": self.run_id, "mode": mode, "status": "running", "started_utc": utc_now()}
        self.set_status(status)
        self._append_registry(config, "running", mode)
        return status

    def set_status(self, status: dict[str, Any]) -> None:
        write_json(self.path / "status.json", status)

    def _append_registry(self, config: ExperimentConfig, status: str, mode: str) -> None:
        REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "run_id": self.run_id,
            "experiment_id": config.experiment_id,
            "mode": mode,
            "status": status,
            "run_dir": str(self.path.relative_to(EXPERIMENTS_ROOT)),
            "updated_utc": utc_now(),
        }
        with REGISTRY_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_path(run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{2,127}", run_id):
        raise ValueError("Invalid run-id")
    path = RUNS_ROOT / run_id
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


def list_runs() -> list[dict[str, Any]]:
    if not RUNS_ROOT.is_dir():
        return []
    records = []
    for path in sorted(RUNS_ROOT.iterdir()):
        if not path.is_dir():
            continue
        status_path = path / "status.json"
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {"status": "unknown"}
        records.append({
            "run_id": path.name,
            "status": status.get("status", "unknown"),
            "mode": status.get("mode"),
            "started_utc": status.get("started_utc"),
            "completed_utc": status.get("completed_utc"),
        })
    return records
