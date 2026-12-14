from __future__ import annotations

import copy
import pickle
import sys
from pathlib import Path

import pytest
import torch

EXPERIMENTS = Path(__file__).resolve().parents[1]
REPO = EXPERIMENTS.parent
for path in (REPO, EXPERIMENTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from timercd_lab.configuration import resolve_config
from timercd_lab.models import build_model, prepare_model
from timercd_lab.train import run_smoke, set_seed, train_model


@pytest.fixture
def tiny_config(tmp_path):
    config = resolve_config("p0", protocol="legacy_400k_wd1e5", runtime="single_gpu", batch_size=4, epochs=2).raw
    config["runtime"].update(device="cpu", parallel="none", gpu_ids=None)
    config["model"].update(
        d_model=32, d_proj=8, patch_size=4, num_layers=1, num_heads=4,
        dropout=0.1, d_ff_dropout=0.1,
    )
    config["optimization"].update(batch_size=4, epochs=2, log_freq=1)
    config["split"]["train_ratio"] = 0.75
    rows = []
    for length in range(129, 153, 2):
        x = torch.linspace(-2, 2, length).unsqueeze(-1)
        rows.append({
            "time_series": x,
            "normal_time_series": x * 0.9,
            "labels": (torch.arange(length) % 5 == 0).long(),
        })
    path = tmp_path / "data.pkl"
    with path.open("wb") as handle:
        pickle.dump(rows, handle)
    config["data"]["path"] = str(path)
    config["data"]["manifest_path"] = str(tmp_path / "missing-manifest.json")
    return config


@pytest.fixture
def train_tiny(tiny_config):
    def run(method: str, name: str, epochs: int = 2, diagnostics: bool = False):
        config = copy.deepcopy(tiny_config)
        config["experiment_id"] = "p0_mask_x" if method == "p0" else "p1_mask_x_normal_clean"
        if method == "p1":
            config["loss"]["normal_reference_weight"] = 1.0
            config["loss"]["normal_reference_conflict_atol"] = 1e-5
        config["optimization"]["epochs"] = epochs
        if diagnostics:
            config["diagnostics"] = {
                "enabled": True, "every_batch": True, "start_epoch": 1,
                "loss_threshold": 1e20, "grad_threshold": 1e20,
            }
        run_dir = Path(name)
        run_dir.mkdir(parents=True)
        set_seed(72)
        model = prepare_model(build_model(config), config)
        run_smoke(model, config)
        result = train_model(model, config, run_dir)
        return config, run_dir, result
    return run
