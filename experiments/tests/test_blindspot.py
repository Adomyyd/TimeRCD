from __future__ import annotations

import pytest
import torch

from timercd_lab.blindspot import BlindSpotCounterfactualBranch, compute_blindspot_loss


@pytest.mark.parametrize("share_weights", [True, False])
@pytest.mark.parametrize("top_cross_fusion", [False, True])
@pytest.mark.parametrize("radii", [(0,), (0, 2)])
def test_blindspot_strict_zero_leakage_autograd(share_weights: bool, top_cross_fusion: bool, radii: tuple[int, ...]):
    """Hard assertion: d(mu_hat^(r)[patch q]) / d(X[q-r .. q+r]) == 0 strictly, while neighbors are non-zero."""
    torch.manual_seed(1234)
    p = 16
    num_patches = 8
    t_len = num_patches * p - 5  # non-multiple of patch_size + trailing padding
    model = BlindSpotCounterfactualBranch(
        patch_size=p,
        d_model=64,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
        radii=radii,
        share_direction_weights=share_weights,
        heteroscedastic=True,
        top_cross_fusion=top_cross_fusion,
    ).eval()

    x = torch.randn(2, t_len, 1, requires_grad=True)
    valid = torch.ones(2, t_len, dtype=torch.bool)
    valid[1, 90:] = False  # heavy right-padding on sample 1

    out = model(x, valid)

    for r in radii:
        for q in (0, 3, 5, num_patches - 1):
            start = q * p
            end = min((q + 1) * p, t_len)
            if start >= t_len:
                continue
            for kind in ("mu", "var"):
                x.grad = None
                pred_patch = out[kind][r][0, start:end, 0]
                loss = (pred_patch * torch.linspace(0.5, 1.5, len(pred_patch))).sum()
                loss.backward(retain_graph=True)
                assert x.grad is not None
                assert torch.isfinite(x.grad).all()

                # Forbidden blind-spot interval: patches [q-r, q+r]
                forb_start = max(0, (q - r) * p)
                forb_end = min(t_len, (q + r + 1) * p)
                max_leak = x.grad[0, forb_start:forb_end, 0].abs().max().item()
                assert max_leak == 0.0, (
                    f"LEAK DETECTED! share={share_weights}, cross={top_cross_fusion}, "
                    f"r={r}, q={q}, kind={kind}, max_leak={max_leak}"
                )

                # Non-vacuous check: for an interior patch with valid neighbors outside blind-spot,
                # gradient w.r.t. allowed context must be strictly non-zero!
                if q == 3 and kind == "mu":
                    left_ok_end = (q - r) * p
                    right_ok_start = (q + r + 1) * p
                    allowed_grad = 0.0
                    if left_ok_end > 0:
                        allowed_grad = max(allowed_grad, x.grad[0, :left_ok_end, 0].abs().max().item())
                    if right_ok_start < t_len:
                        allowed_grad = max(allowed_grad, x.grad[0, right_ok_start:, 0].abs().max().item())
                    assert allowed_grad > 0.0, "Blind-spot output appears disconnected from allowed context!"

    # Verify padded tail of sample 1 never leaks into valid region of sample 1
    x.grad = None
    out["mu"][radii[0]][1, :90, 0].sum().backward()
    assert x.grad[1, 90:, 0].abs().max().item() == 0.0


def test_blindspot_extreme_spike_numerical_safety():
    """Extreme spike input (zmax = 50) produces finite outputs, variances in bounds, and finite grads."""
    torch.manual_seed(42)
    model = BlindSpotCounterfactualBranch(
        patch_size=16, d_model=64, num_layers=2, num_heads=4,
        dropout=0.0, radii=(0, 2), share_direction_weights=True, heteroscedastic=True,
    )
    x = torch.randn(2, 160, 1)
    x[0, 50, 0] = 50.0
    x[1, 100, 0] = -50.0
    x0 = torch.randn(2, 160, 1)
    y = torch.zeros(2, 160, dtype=torch.long)
    y[0, 50] = 1
    valid = torch.ones(2, 160, dtype=torch.bool)
    valid[1, 130:] = False

    out = model(x, valid)
    for r in (0, 2):
        assert torch.isfinite(out["mu"][r]).all()
        assert torch.isfinite(out["var"][r]).all()
        assert out["var"][r].min().item() >= model.var_min - 1e-9
        assert out["var"][r].max().item() <= model.var_max + 1e-6

    losses = compute_blindspot_loss(out, {"x": x, "x0": x0, "y": y, "valid": valid}, beta_nll=0.5)
    assert torch.isfinite(losses["total"]).all()
    losses["total"].backward()
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite grad in {name}"


@pytest.mark.parametrize("seq_len", [10, 16, 32, 48])
@pytest.mark.parametrize("top_cross_fusion", [False, True])
def test_blindspot_short_sequence_boundaries(seq_len: int, top_cross_fusion: bool):
    """Short sequences (N <= 2r + 2) and heavy padding must never produce NaN/Inf."""
    torch.manual_seed(7)
    model = BlindSpotCounterfactualBranch(
        patch_size=16, d_model=64, num_layers=2, num_heads=4,
        dropout=0.0, radii=(0, 2), share_direction_weights=True,
        heteroscedastic=False, top_cross_fusion=top_cross_fusion,
    )
    x = torch.randn(2, seq_len, 1)
    valid = torch.ones(2, seq_len, dtype=torch.bool)
    if seq_len >= 16:
        valid[1, seq_len // 2 :] = False

    out = model(x, valid)
    for r in (0, 2):
        assert out["mu"][r].shape == (2, seq_len, 1)
        assert torch.isfinite(out["mu"][r]).all()
    loss = sum(v.square().mean() for v in out["mu"].values())
    loss.backward()
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite grad in {name}"


def test_blindspot_loss_conflict_filter_and_fixed_denominator():
    """Conflict points (y=0 and |x-x0|>1e-5) are excluded from numerator while denominator stays |V|."""
    x = torch.zeros(1, 4, 1)
    x0 = torch.zeros(1, 4, 1)
    x0[0, 1, 0] = 1.0  # conflict: y=0 and |x-x0|=1.0 > 1e-5
    y = torch.tensor([[0, 0, 1, -1]], dtype=torch.long)
    valid = torch.tensor([[True, True, True, False]])  # |V| = 3
    mu = torch.tensor([[[2.0], [100.0], [3.0], [999.0]]])  # sq err: [4, ignored, 9, ignored]

    res = compute_blindspot_loss({"mu": {0: mu}}, {"x": x, "x0": x0, "y": y, "valid": valid})
    assert res["denominator"] == 3
    assert res["filtered_count"] == 1
    assert res["active_count"] == 2
    assert abs(res["total"].item() - (4.0 + 9.0) / 3.0) < 1e-6
