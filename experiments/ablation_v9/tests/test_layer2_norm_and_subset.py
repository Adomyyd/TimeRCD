from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch

from src.benchmark_eval import detection_model
from src.config import load_config, run_audit, validate_config
from src.data import build_mmap_cache, load_indices
from src.models import build_model, final_norm_mode


def _tiny_config(final_norm: str | None = None, max_samples: int | None = None) -> dict:
    cfg = {
        "schema_version": 1,
        "experiment_id": "p1_mask_x_normal_clean",
        "data": {"path": "dummy.pkl", "manifest_path": "dummy.manifest.json"},
        "split": {"train_ratio": 0.8, "seed": 42},
        "input": {
            "input_mode": "masked_x",
            "target": "x",
            "mask_ratio": 0.15,
            "mask_unit": "patch",
            "mask_patch_size": 4,
        },
        "model": {
            "d_model": 16,
            "d_proj": 8,
            "patch_size": 4,
            "num_layers": 2,
            "num_heads": 2,
            "d_ff_dropout": 0.0,
            "use_rope": True,
            "num_features": 1,
            "activation": "gelu",
            "dropout": 0.0,
        },
        "loss": {
            "reconstruction_weight": 1.0,
            "classification_weight": 1.0,
            "classification_padding": "official",
            "normal_reference_weight": 1.0,
        },
        "optimization": {
            "batch_size": 2,
            "batch_sampler": "length_bucket",
            "bucket_multiplier": 2,
            "learning_rate": 1e-3,
            "weight_decay": 0.0,
            "epochs": 2,
            "early_stopping_patience": 2,
            "num_workers": 0,
            "log_freq": 1,
            "gradient_clip_norm": 5.0,
        },
        "runtime": {
            "seed": 7,
            "device": "cpu",
            "parallel": "none",
            "gpu_ids": None,
            "mixed_precision": False,
        },
        "evaluation": {
            "validation_mask_seed": 20261109,
            "threshold_source": "validation_only",
        },
    }
    if final_norm is not None:
        cfg["model"]["final_norm"] = final_norm
    if max_samples is not None:
        cfg["split"]["max_samples"] = max_samples
    return cfg


def test_final_norm_default_and_rms_post_proj_contract():
    cfg_default = _tiny_config()
    cfg_none = _tiny_config(final_norm="none")
    cfg_rms = _tiny_config(final_norm="rms_post_proj")
    validate_config(cfg_default)
    validate_config(cfg_none)
    validate_config(cfg_rms)
    assert final_norm_mode(cfg_default) == "none"
    assert final_norm_mode(cfg_rms) == "rms_post_proj"

    torch.manual_seed(123)
    m_def = build_model(cfg_default)
    torch.manual_seed(123)
    m_none = build_model(cfg_none)
    torch.manual_seed(123)
    m_rms = build_model(cfg_rms)

    assert list(m_def.state_dict().keys()) == list(m_none.state_dict().keys())
    for k in m_def.state_dict():
        assert torch.equal(m_def.state_dict()[k], m_none.state_dict()[k])
        assert torch.equal(m_def.state_dict()[k], m_rms.state_dict()[k])

    assert m_def.final_norm is None
    assert m_rms.final_norm is not None
    diff_params = sum(p.numel() for p in m_rms.parameters()) - sum(p.numel() for p in m_def.parameters())
    assert diff_params == cfg_rms["model"]["d_proj"]

    # Verify DetectionHead matches AblationPretrainModel logits and RMSNorm bounds h
    m_rms.eval()
    scorer = detection_model(m_rms)
    x = torch.randn(2, 16, 1) * 50.0
    mask = torch.ones(2, 16, dtype=torch.bool)
    with torch.no_grad():
        out = m_rms(x, mask)
        det_logits = scorer(x, mask)
    assert torch.allclose(out["logits"], det_logits, atol=1e-6)
    rms = out["h"].pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)


def test_invalid_final_norm_and_max_samples_rejected():
    with pytest.raises(ValueError, match="model.final_norm"):
        validate_config(_tiny_config(final_norm="layernorm"))
    for bad in (True, 0, 1, -5, "100"):
        with pytest.raises(ValueError, match="split.max_samples"):
            validate_config(_tiny_config(max_samples=bad))


def test_load_indices_max_samples_matches_pkl_and_mmap(tmp_path: Path):
    samples = [
        {
            "time_series": np.linspace(0.0, 1.0, 16 + i, dtype=np.float64),
            "normal_time_series": np.linspace(0.0, 1.0, 16 + i, dtype=np.float64),
            "labels": np.zeros(16 + i, dtype=np.int64),
        }
        for i in range(20)
    ]
    pkl_path = tmp_path / "toy.pkl"
    with pkl_path.open("wb") as handle:
        pickle.dump(samples, handle)

    full_tr, full_va = load_indices(pkl_path, 0.8, 42)
    sub_tr, sub_va = load_indices(pkl_path, 0.8, 42, max_samples=10)
    assert len(sub_tr) == 8 and len(sub_va) == 2
    assert sub_tr + sub_va == (full_tr + full_va)[:10]

    build_mmap_cache(pkl_path, verify_samples=5)
    sub_tr_m, sub_va_m = load_indices(pkl_path, 0.8, 42, max_samples=10)
    assert sub_tr_m == sub_tr and sub_va_m == sub_va

    with pytest.raises(ValueError, match="split.max_samples"):
        load_indices(pkl_path, 0.8, 42, max_samples=21)


def test_fast80k_configs_pass_contract_and_audit():
    cfg_dir = Path(__file__).resolve().parents[1] / "audits/layer2_norm_probe_20261202"
    c0 = load_config(cfg_dir / "p1_clean_fast80k_baseline.json")
    c1 = load_config(cfg_dir / "p1_clean_fast80k_rmsnorm.json")
    c2 = load_config(cfg_dir / "p1_clean_fast80k_logrmsnorm.json")
    assert c0.raw["split"]["max_samples"] == 80000
    assert c1.raw["split"]["max_samples"] == 80000
    assert c2.raw["split"]["max_samples"] == 80000
    assert final_norm_mode(c0.raw) == "none"
    assert final_norm_mode(c1.raw) == "rms_post_proj"
    assert final_norm_mode(c2.raw) == "log_rms_post_proj"

    repo_root = Path(__file__).resolve().parents[3]
    if (repo_root / c0.data_path).is_file():
        import os
        old_cwd = os.getcwd()
        try:
            os.chdir(repo_root)
            a0 = run_audit(c0)
            a1 = run_audit(c1)
            a2 = run_audit(c2)
        finally:
            os.chdir(old_cwd)
        assert a0["train_samples"] == 76000 and a0["test_samples"] == 4000
        assert a1["train_samples"] == 76000 and a1["test_samples"] == 4000
        assert a2["train_samples"] == 76000 and a2["test_samples"] == 4000
        assert a1["parameter_count"] - a0["parameter_count"] == 256
        assert a2["parameter_count"] - a0["parameter_count"] == 256
        assert a0["protocol_checks"]["final_norm"] == "none"
        assert a1["protocol_checks"]["final_norm"] == "rms_post_proj"
        assert a2["protocol_checks"]["final_norm"] == "log_rms_post_proj"


def test_log_rms_post_proj_contract_and_properties():
    cfg_def = _tiny_config()
    cfg_log = _tiny_config(final_norm="log_rms_post_proj")
    validate_config(cfg_log)
    assert final_norm_mode(cfg_log) == "log_rms_post_proj"

    torch.manual_seed(123)
    m_def = build_model(cfg_def)
    torch.manual_seed(123)
    m_log = build_model(cfg_log)

    # Shared parameter initialization parity preserved via fork_rng
    for k in m_def.state_dict():
        assert torch.equal(m_def.state_dict()[k], m_log.state_dict()[k])
    diff_params = sum(p.numel() for p in m_log.parameters()) - sum(p.numel() for p in m_def.parameters())
    assert diff_params == cfg_log["model"]["d_proj"]

    # DetectionHead exact logit parity
    m_log.eval()
    scorer = detection_model(m_log)
    x = torch.randn(2, 16, 1) * 50.0
    mask = torch.ones(2, 16, dtype=torch.bool)
    with torch.no_grad():
        out = m_log(x, mask)
        det_logits = scorer(x, mask)
    assert torch.allclose(out["logits"], det_logits, atol=1e-6)

    # Verify mathematical properties: zero-safe, monotonic sublinear radial growth, non-zero radial gradient
    norm_mod = m_log.final_norm
    assert norm_mod is not None
    zero_in = torch.zeros(1, 4, 8, requires_grad=True)
    zero_out = norm_mod(zero_in)
    assert torch.isfinite(zero_out).all() and torch.allclose(zero_out, torch.zeros_like(zero_out))
    zero_out.sum().backward()
    assert torch.isfinite(zero_in.grad).all()

    base_vec = torch.ones(1, 1, 8)
    s_small = norm_mod(base_vec * 2.0).pow(2).mean().sqrt().item()
    s_spike = norm_mod(base_vec * 40.0).pow(2).mean().sqrt().item()
    s_huge = norm_mod(base_vec * 1000.0).pow(2).mean().sqrt().item()
    # Strict monotonic ordering (spike > normal) and logarithmic compression (huge << linear 1000)
    assert s_small < s_spike < s_huge
    assert abs(s_small - np.log1p(2.0)) < 1e-4
    assert abs(s_spike - np.log1p(40.0)) < 1e-4
    assert abs(s_huge - np.log1p(1000.0)) < 1e-4

    # Non-zero radial gradient (breaks scale invariance unlike plain RMSNorm)
    scale_var = torch.tensor(10.0, requires_grad=True)
    out_scaled = norm_mod(base_vec * scale_var)
    out_scaled.pow(2).mean().backward()
    assert scale_var.grad is not None and scale_var.grad.item() > 0.0
