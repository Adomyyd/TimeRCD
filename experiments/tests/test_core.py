from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from timercd_lab.config import validate_config
from timercd_lab.configuration import resolve_config
from timercd_lab.data import apply_input_mask, sample_patch_mask
from timercd_lab.losses import compute_losses, reference_conflict_atol
from timercd_lab.models import build_model


def test_only_p0_and_p1_are_accepted():
    config = resolve_config("p0").raw
    for retired in ("p1_mask_x_normal", "p2_mask_x_normal_anomaly_patch", "p1_full_x"):
        changed = copy.deepcopy(config)
        changed["experiment_id"] = retired
        with pytest.raises(ValueError, match="Unsupported"):
            validate_config(changed)
    for field in ("final_norm", "sublayer_norm", "anomaly_head_mode"):
        changed = copy.deepcopy(config)
        changed["model"][field] = "none"
        with pytest.raises(ValueError, match="Retired"):
            validate_config(changed)


def test_p1_conflict_tolerance_is_frozen():
    config = resolve_config("p1").raw
    config["loss"]["normal_reference_conflict_atol"] = 1e-4
    with pytest.raises(ValueError, match="frozen"):
        validate_config(config)


def test_patch_mask_and_input_mask_are_consistent():
    valid = torch.ones(2, 33, dtype=torch.bool)
    valid[1, 30:] = False
    mask = sample_patch_mask(valid, 4, 0.5, torch.Generator().manual_seed(72))
    x = torch.randn(2, 33, 1)
    masked = apply_input_mask(x, mask)
    assert mask.shape == valid.shape
    assert not (mask & ~valid).any()
    assert torch.equal(masked[~mask], x[~mask])
    assert (masked[mask] == 0).all()


def test_p1_uses_fixed_denominator_and_filters_only_conflicts():
    x = torch.tensor([[[1.0], [2.0], [3.0], [4.0]]])
    x0 = torch.tensor([[[1.0], [9.0], [3.0], [4.0]]])
    batch = {
        "x": x, "x0": x0,
        "y": torch.tensor([[0, 0, 1, -1]]),
        "valid": torch.tensor([[True, True, True, False]]),
    }
    output = {
        "reconstruction": torch.zeros_like(x, requires_grad=True),
        "normal_reference": torch.zeros_like(x, requires_grad=True),
        "logits": torch.zeros(1, 4, 2, requires_grad=True),
    }
    mask = torch.tensor([[True, True, True, True]])
    config = {"experiment_id": "p1_mask_x_normal_clean"}
    losses = compute_losses(
        output, batch, "x", 1.0, 1.0, mask, "official",
        normal_reference_weight=1.0, normal_reference_conflict_atol=reference_conflict_atol(config),
    )
    assert losses["normal_reference_denominator"] == 3
    assert losses["normal_reference_filtered_count"] == 1
    assert losses["normal_reference_count"] == 2
    assert losses["normal_reference"].item() == pytest.approx(10.0 / 3)


def test_shared_initialization_and_single_forward_are_preserved():
    p0 = resolve_config("p0").raw
    p0["model"].update(d_model=32, d_proj=16, patch_size=4, num_layers=1, num_heads=4)
    clean = copy.deepcopy(p0)
    clean["experiment_id"] = "p1_mask_x_normal_clean"
    clean["loss"]["normal_reference_weight"] = 1.0
    torch.manual_seed(72)
    base = build_model(p0).eval()
    rng = torch.get_rng_state()
    torch.manual_seed(72)
    model = build_model(clean).eval()
    assert torch.equal(rng, torch.get_rng_state())
    for key, value in base.state_dict().items():
        assert torch.equal(value, model.state_dict()[key]), key
    x = torch.randn(2, 32, 1)
    visible = torch.ones(2, 32, dtype=torch.bool)
    assert torch.equal(base(x, visible)["logits"], model(x, visible)["logits"])


@pytest.mark.parametrize("method", ["p0", "p1"])
def test_fixed_batch_matches_frozen_legacy_golden(method):
    golden_dir = Path(__file__).parent / "golden"
    golden_file = "p0.pt" if method == "p0" else "p1_clean.pt"
    record = torch.load(golden_dir / golden_file, map_location="cpu", weights_only=False)
    metadata = json.loads((golden_dir / "summary.json").read_text(encoding="utf-8"))
    exact = torch.__version__ == metadata["torch"]

    def assert_tensor(actual, expected, label):
        if exact:
            assert torch.equal(actual, expected), label
        else:
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6, msg=label)
    config = copy.deepcopy(record["config"])
    validate_config(config)
    torch.manual_seed(123)
    model = build_model(config).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    from timercd_lab.train import make_batch_inputs
    x_input, visible, mask = make_batch_inputs(record["batch"], config, torch.Generator().manual_seed(789))
    assert torch.equal(x_input, record["x_input"])
    assert torch.equal(visible, record["visible"])
    assert torch.equal(mask, record["mask"])
    output = model(x_input, visible)
    losses = compute_losses(
        output, record["batch"], "x", 1.0, 1.0, mask, "official",
        normal_reference_weight=float(config["loss"].get("normal_reference_weight", 0)),
        normal_reference_conflict_atol=reference_conflict_atol(config),
    )
    for key, value in record["output"].items():
        assert_tensor(output[key], value, key)
    for key, value in record["losses"].items():
        if isinstance(value, torch.Tensor):
            assert_tensor(losses[key], value, key)
        else:
            assert losses[key] == value, key
    losses["total"].backward()
    for name, value in record["grads"].items():
        assert_tensor(model.get_parameter(name).grad, value, name)
    optimizer.step()
    for name, value in record["params_after_step"].items():
        assert_tensor(model.get_parameter(name), value, name)


def test_official_evaluation_protocol_loads():
    from timercd_lab.benchmark_eval import DEFAULT_PROTOCOL, load_protocol
    protocol = load_protocol(DEFAULT_PROTOCOL)
    assert protocol["protocol_id"] == "official_uni_d458549"
    assert protocol["eval_real_only"] is True
    assert protocol["save_scores"] is False


def test_metric_workers_resolution_and_validation():
    from timercd_lab.metric_worker import resolve_metric_workers

    assert resolve_metric_workers({}) == 1
    assert resolve_metric_workers({"metric_workers": 4}) == 4
    auto_w = resolve_metric_workers({"metric_workers": "auto"})
    assert 1 <= auto_w <= 48
    for bad in (0, -2, True, "invalid", 1.5):
        with pytest.raises(ValueError, match="metric_workers"):
            resolve_metric_workers({"metric_workers": bad})


def test_single_process_fast_metrics_matches_nested_official_metrics():
    import numpy as np
    from timercd_lab.benchmark_eval import DEFAULT_PROTOCOL, METRIC_KEYS, load_protocol, official_metrics

    rng = np.random.default_rng(123)
    labels = np.zeros(400, dtype=int)
    labels[80:95] = 1
    labels[260:275] = 1
    scores = rng.normal(0.0, 1.0, size=400) + 1.5 * labels

    proto_nested = load_protocol(DEFAULT_PROTOCOL)
    proto_nested["metric_workers"] = 1
    proto_nested["heavy_workers"] = 2
    proto_nested["light_workers"] = 2
    proto_nested["f1_t_n_splits"] = 100

    proto_single = dict(proto_nested)
    proto_single["metric_workers"] = 2

    nested = official_metrics(scores, labels, 10, proto_nested)
    single = official_metrics(scores, labels, 10, proto_single)
    for key in METRIC_KEYS:
        if np.isnan(nested[key]):
            assert np.isnan(single[key]), key
        else:
            assert single[key] == nested[key], f"Mismatch on {key}: {single[key]} != {nested[key]}"


def test_parallel_metric_worker_pool_executes_multiple_jobs():
    import numpy as np
    from timercd_lab.benchmark_eval import DEFAULT_PROTOCOL, METRIC_KEYS, load_protocol
    from timercd_lab.metric_worker import OfficialMetricWorker

    rng = np.random.default_rng(7)
    labels = np.zeros(200, dtype=int)
    labels[50:60] = 1
    s1 = rng.normal(size=200) + 2.0 * labels
    s2 = rng.normal(size=200) + 1.0 * labels

    proto = load_protocol(DEFAULT_PROTOCOL)
    proto["metric_workers"] = 2
    proto["f1_t_n_splits"] = 80
    with OfficialMetricWorker(proto) as worker:
        assert worker.info["workers"] == 2
        assert worker.info["single_process_inner"] is True
        assert worker.info["cuda_initialized"] is False
        f1 = worker.submit(s1, labels, 8)
        f2 = worker.submit(s2, labels, 8)
        r1, r2 = f1.result(), f2.result()
    assert set(r1) == set(METRIC_KEYS)
    assert set(r2) == set(METRIC_KEYS)
    assert r1["AUC-PR"] > 0.5


@pytest.mark.parametrize("protocol", ["opt_80k", "opt_400k", "legacy_400k_wd1e5"])
@pytest.mark.parametrize("method", ["p0", "p1"])
def test_all_protocols_resolve_and_validate(method, protocol):
    cfg = resolve_config(method, protocol=protocol, runtime="single_gpu")
    assert cfg.experiment_id == ("p0_mask_x" if method == "p0" else "p1_mask_x_normal_clean")
    if protocol in ("opt_80k", "opt_400k"):
        assert cfg.raw["optimization"]["grad_accum_steps"] == 8
        assert cfg.raw["optimization"]["weight_decay"] == pytest.approx(0.01)
        assert cfg.raw["optimization"]["weight_decay_2d_only"] is True
    else:
        assert cfg.raw["optimization"].get("grad_accum_steps", 1) == 1
        assert cfg.raw["optimization"]["weight_decay"] == pytest.approx(1e-5)
