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
from src.models import PostNormSublayer, PreNormLinear, RadialAngularAnomalyHead, anomaly_head_mode, build_model, final_norm_mode, sublayer_norm_mode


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


def test_preproj_rms_and_radial_angular_contracts():
    cfg_base = _tiny_config(final_norm="none")
    cfg_3a = _tiny_config(final_norm="rms_pre_proj")
    cfg_3b = _tiny_config(final_norm="rms_pre_proj")
    cfg_3b["model"]["anomaly_head_mode"] = "radial_angular"

    assert final_norm_mode(cfg_3a) == "rms_pre_proj"
    assert anomaly_head_mode(cfg_base) == "standard"
    assert anomaly_head_mode(cfg_3a) == "standard"
    assert anomaly_head_mode(cfg_3b) == "radial_angular"
    validate_config(cfg_3a)
    validate_config(cfg_3b)

    with pytest.raises(ValueError, match="model.anomaly_head_mode"):
        bad = _tiny_config(final_norm="rms_pre_proj")
        bad["model"]["anomaly_head_mode"] = "invalid_head"
        validate_config(bad)

    torch.manual_seed(2026)
    m0 = build_model(cfg_base)
    torch.manual_seed(2026)
    m3a = build_model(cfg_3a)
    torch.manual_seed(2026)
    m3b = build_model(cfg_3b)

    d_model = cfg_base["model"]["d_model"]
    d_proj = cfg_base["model"]["d_proj"]
    n0 = sum(p.numel() for p in m0.parameters())
    n3a = sum(p.numel() for p in m3a.parameters())
    n3b = sum(p.numel() for p in m3b.parameters())
    assert n3a == n0 + d_model
    assert n3b == n0 + d_model + d_proj + (d_proj // 2)

    assert isinstance(m3a.encoder.projection_layer, PreNormLinear)
    assert isinstance(m3b.encoder.projection_layer, PreNormLinear)
    assert isinstance(m3b.anomaly_head, RadialAngularAnomalyHead)
    assert m3a.final_norm is None and m3b.final_norm is None

    # Shared parameter initialization parity via fork_rng
    sd0, sd3a, sd3b = m0.state_dict(), m3a.state_dict(), m3b.state_dict()
    for name, val in sd0.items():
        if name == "encoder.projection_layer.weight":
            assert torch.equal(val, sd3a["encoder.projection_layer.linear.weight"])
            assert torch.equal(val, sd3b["encoder.projection_layer.linear.weight"])
        elif name == "encoder.projection_layer.bias":
            assert torch.equal(val, sd3a["encoder.projection_layer.linear.bias"])
            assert torch.equal(val, sd3b["encoder.projection_layer.linear.bias"])
        elif name.startswith("anomaly_head."):
            assert torch.equal(val, sd3a[name])
        else:
            assert torch.equal(val, sd3a[name]), f"3A mismatch on {name}"
            assert torch.equal(val, sd3b[name]), f"3B mismatch on {name}"

    # DetectionHead parity & backward gradient flow for both 3A and 3B
    x = torch.randn(2, 48, 1)
    valid = torch.ones(2, 48, dtype=torch.bool)
    valid[1, 30:] = False
    for m in (m3a, m3b):
        m.eval()
        with torch.no_grad():
            out = m(x, valid)
            det = detection_model(m)(x, valid)
        assert torch.allclose(out["logits"], det, atol=1e-6)
        m.train()
        out_tr = m(x, valid)
        loss = out_tr["logits"].pow(2).mean() + out_tr["reconstruction"].pow(2).mean() + out_tr["normal_reference"].pow(2).mean()
        loss.backward()
        assert m.encoder.projection_layer.norm.scale.grad is not None
        assert float(m.encoder.projection_layer.norm.scale.grad.abs().sum()) > 0.0
        if isinstance(m.anomaly_head, RadialAngularAnomalyHead):
            assert m.anomaly_head.angular_norm.scale.grad is not None
            assert float(m.anomaly_head.angular_norm.scale.grad.abs().sum()) > 0.0


def test_radial_angular_head_invariants():
    torch.manual_seed(7)
    head = RadialAngularAnomalyHead(d_proj=16, dropout=0.0).eval()
    h = torch.randn(2, 32, 1, 16) + 2.0
    valid = torch.ones(2, 32, dtype=torch.bool)
    valid[0, 20:] = False
    valid[1, 12:] = False

    with torch.no_grad():
        # 1. Exact global positive scale invariance (c = 100.0)
        r1 = head.relative_log_radial(h, valid)
        r2 = head.relative_log_radial(h * 100.0, valid)
        assert torch.allclose(r1, r2, atol=1e-5)
        y1 = head(h, valid)
        y2 = head(h * 100.0, valid)
        assert torch.allclose(y1, y2, atol=1e-5)

        # 2. Constant-norm window produces identically zero r_tilde
        h_const = torch.ones(2, 16, 1, 16) * 5.0
        r_const = head.relative_log_radial(h_const, torch.ones(2, 16, dtype=torch.bool))
        assert torch.allclose(r_const, torch.zeros_like(r_const), atol=1e-6)

        # 3. Strict padding isolation: exploding padded positions cannot perturb valid outputs
        h_corrupt = h.clone()
        h_corrupt[0, 20:] = 1e6
        h_corrupt[1, 12:] = -1e6
        r_clean = head.relative_log_radial(h, valid)
        r_corrupt = head.relative_log_radial(h_corrupt, valid)
        assert torch.allclose(r_clean[0, :20], r_corrupt[0, :20], atol=1e-6)
        assert torch.allclose(r_clean[1, :12], r_corrupt[1, :12], atol=1e-6)
        y_clean = head(h, valid)
        y_corrupt = head(h_corrupt, valid)
        assert torch.allclose(y_clean[0, :20], y_corrupt[0, :20], atol=1e-6)
        assert torch.allclose(y_clean[1, :12], y_corrupt[1, :12], atol=1e-6)

        # 4. All-False mask fallback remains finite (no NaN/Inf)
        all_false = torch.zeros(2, 32, dtype=torch.bool)
        r_fb = head.relative_log_radial(h, all_false)
        y_fb = head(h, all_false)
        assert torch.isfinite(r_fb).all() and torch.isfinite(y_fb).all()


def test_fast80k_arm3_configs_audit():
    audit_dir = Path(__file__).resolve().parents[1] / "audits" / "layer2_norm_probe_20261202"
    c0 = load_config(audit_dir / "p1_clean_fast80k_baseline.json")
    c3a = load_config(audit_dir / "p1_clean_fast80k_preproj_rms.json")
    c3b = load_config(audit_dir / "p1_clean_fast80k_preproj_decoupled.json")
    assert final_norm_mode(c3a.raw) == "rms_pre_proj"
    assert anomaly_head_mode(c3a.raw) == "standard"
    assert final_norm_mode(c3b.raw) == "rms_pre_proj"
    assert anomaly_head_mode(c3b.raw) == "radial_angular"
    a0, a3a, a3b = run_audit(c0), run_audit(c3a), run_audit(c3b)
    assert a3a["status"] == "passed" and a3b["status"] == "passed"
    assert a3a["parameter_count"] == a0["parameter_count"] + 512
    assert a3b["parameter_count"] == a0["parameter_count"] + 896
    assert a3a["protocol_checks"]["final_norm"] == "rms_pre_proj"
    assert a3a["protocol_checks"]["anomaly_head_mode"] == "standard"
    assert a3b["protocol_checks"]["final_norm"] == "rms_pre_proj"
    assert a3b["protocol_checks"]["anomaly_head_mode"] == "radial_angular"


def test_peri_ln_contract_and_bounded_sublayers():
    cfg_base = _tiny_config(final_norm="none")
    cfg_peri = _tiny_config(final_norm="none")
    cfg_peri["model"]["sublayer_norm"] = "peri_ln"

    assert sublayer_norm_mode(cfg_base) == "none"
    assert sublayer_norm_mode(cfg_peri) == "peri_ln"
    validate_config(cfg_peri)

    with pytest.raises(ValueError, match="model.sublayer_norm"):
        bad = _tiny_config(final_norm="none")
        bad["model"]["sublayer_norm"] = "post_ln_bad"
        validate_config(bad)

    torch.manual_seed(2026)
    m0 = build_model(cfg_base)
    torch.manual_seed(2026)
    mp = build_model(cfg_peri)

    d_model = cfg_base["model"]["d_model"]
    num_layers = cfg_base["model"]["num_layers"]
    n0 = sum(p.numel() for p in m0.parameters())
    np_ = sum(p.numel() for p in mp.parameters())
    assert np_ == n0 + 2 * num_layers * d_model

    for layer in mp.encoder.transformer_encoder.layers:
        assert isinstance(layer.self_attn, PostNormSublayer)
        assert isinstance(layer.mlp, PostNormSublayer)

    # Shared parameter initialization parity via fork_rng
    sd0, sdp = m0.state_dict(), mp.state_dict()
    for name, val in sd0.items():
        if ".self_attn." in name:
            mapped = name.replace(".self_attn.", ".self_attn.sublayer.")
            assert torch.equal(val, sdp[mapped]), f"Peri-LN mismatch on {name}"
        elif ".mlp." in name:
            mapped = name.replace(".mlp.", ".mlp.sublayer.")
            assert torch.equal(val, sdp[mapped]), f"Peri-LN mismatch on {name}"
        else:
            assert torch.equal(val, sdp[name]), f"Peri-LN mismatch on {name}"

    # Verify sublayer output is strictly bounded (~sqrt(d_model)) even under huge MLP weight inflation
    with torch.no_grad():
        mp.encoder.transformer_encoder.layers[0].mlp.sublayer.gate_proj.weight.mul_(50.0)
        mp.encoder.transformer_encoder.layers[0].mlp.sublayer.up_proj.weight.mul_(50.0)
        mp.encoder.transformer_encoder.layers[0].mlp.sublayer.down_proj.weight.mul_(50.0)
        x = torch.randn(2, 48, 1)
        valid = torch.ones(2, 48, dtype=torch.bool)
        captured = {}
        h_mlp = mp.encoder.transformer_encoder.layers[0].mlp.register_forward_hook(
            lambda _m, _i, o: captured.setdefault("mlp0", o.detach())
        )
        out = mp(x, valid)
        h_mlp.remove()
        det = detection_model(mp.eval())(x, valid)
        assert torch.allclose(mp.eval()(x, valid)["logits"], det, atol=1e-6)
        mlp0_l2 = float(captured["mlp0"].norm(dim=-1).max().item())
        assert abs(mlp0_l2 - (d_model ** 0.5)) < 1e-2, f"Expected bounded unit-RMS norm ~{d_model**0.5}, got {mlp0_l2}"

    # Verify gradients reach every PostNormSublayer RMSNorm scale
    mp.train()
    out_tr = mp(x, valid)
    loss = out_tr["logits"].pow(2).mean() + out_tr["reconstruction"].pow(2).mean() + out_tr["normal_reference"].pow(2).mean()
    loss.backward()
    for layer in mp.encoder.transformer_encoder.layers:
        assert layer.self_attn.norm.scale.grad is not None and float(layer.self_attn.norm.scale.grad.abs().sum()) > 0.0
        assert layer.mlp.norm.scale.grad is not None and float(layer.mlp.norm.scale.grad.abs().sum()) > 0.0


def test_fast80k_arm4_configs_audit():
    audit_dir = Path(__file__).resolve().parents[1] / "audits" / "layer2_norm_probe_20261202"
    c0 = load_config(audit_dir / "p1_clean_fast80k_baseline.json")
    c4a = load_config(audit_dir / "p1_clean_fast80k_periln.json")
    c4b = load_config(audit_dir / "p1_clean_fast80k_periln_wd1e2.json")
    assert sublayer_norm_mode(c4a.raw) == "peri_ln"
    assert sublayer_norm_mode(c4b.raw) == "peri_ln"
    assert float(c4a.raw["optimization"]["weight_decay"]) == 1e-5
    assert float(c4b.raw["optimization"]["weight_decay"]) == 1e-2
    a0, a4a, a4b = run_audit(c0), run_audit(c4a), run_audit(c4b)
    assert a4a["status"] == "passed" and a4b["status"] == "passed"
    assert a4a["parameter_count"] == a0["parameter_count"] + 8192
    assert a4b["parameter_count"] == a0["parameter_count"] + 8192
    assert a4a["protocol_checks"]["sublayer_norm"] == "peri_ln"
    assert a4a["protocol_checks"]["final_norm"] == "none"
    assert a4b["protocol_checks"]["sublayer_norm"] == "peri_ln"
