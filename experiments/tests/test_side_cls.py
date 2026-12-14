from __future__ import annotations

import json
from pathlib import Path

import torch

from experiments.timercd_lab.blindspot import BlindSpotCounterfactualBranch, compute_blindspot_loss
from experiments.timercd_lab.side_cls import ClassificationSideBranch, compute_side_cls_loss


def test_side_cls_capacity_matches_v3a():
    v3a_cfg = json.loads(Path("experiments/configs/methods/p2_v3a_dual_r02_mse.json").read_text(encoding="utf-8"))
    cls_cfg = json.loads(Path("experiments/configs/methods/p2_cls_side_branch.json").read_text(encoding="utf-8"))
    v3a = BlindSpotCounterfactualBranch(**v3a_cfg["blindspot"])
    side = ClassificationSideBranch(**cls_cfg["side_cls"])
    n_v3a = sum(p.numel() for p in v3a.parameters())
    n_cls = sum(p.numel() for p in side.parameters())
    assert n_cls >= n_v3a
    assert (n_cls - n_v3a) / n_v3a < 0.02


def test_side_cls_padding_invariance_and_grad():
    torch.manual_seed(0)
    model = ClassificationSideBranch(patch_size=16, d_model=64, num_layers=2, num_heads=4, ff_mult=2, dropout=0.0)
    model.eval()
    x1 = torch.randn(2, 50, 1)
    x2 = x1.clone()
    valid = torch.zeros(2, 50, dtype=torch.bool)
    valid[0, :35] = True
    valid[1, :50] = True
    x2[0, 35:] = 999.0  # corrupt padded tail

    out1 = model(x1, valid)
    out2 = model(x2, valid)
    assert out1.shape == (2, 50, 2)
    assert torch.allclose(out1[0, :35], out2[0, :35], atol=1e-5)

    model.train()
    y = torch.randint(0, 2, (2, 50))
    res = compute_side_cls_loss(model(x1, valid), {"y": y, "valid": valid})
    assert res["denominator"] == 85
    res["total"].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_p2_obs_config_and_target_x_loss():
    obs_cfg = json.loads(Path("experiments/configs/methods/p2_obs_dual_r02_mse.json").read_text(encoding="utf-8"))
    assert obs_cfg["loss"]["target_key"] == "x"
    assert obs_cfg["loss"]["conflict_atol"] is None
    assert obs_cfg["optimization"]["batch_size"] == 32
    assert obs_cfg["optimization"]["grad_accum_steps"] == 8

    model = BlindSpotCounterfactualBranch(patch_size=16, d_model=32, num_layers=1, num_heads=2, ff_mult=2, radii=(0, 2))
    x = torch.randn(2, 64, 1)
    x0 = torch.zeros_like(x)
    y = torch.zeros(2, 64, dtype=torch.long)
    valid = torch.ones(2, 64, dtype=torch.bool)
    out = model(x, valid)
    res = compute_blindspot_loss(out, {"x": x, "x0": x0, "y": y, "valid": valid}, conflict_atol=None, target_key="x")
    assert res["filtered_count"] == 0
    assert res["active_count"] == 128
    # Verify loss matches target x, not x0
    expected = sum(((out["mu"][r] - x).square().mean()) for r in (0, 2))
    assert torch.allclose(res["total"], expected, atol=1e-6)
