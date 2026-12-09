from __future__ import annotations

import copy

import pytest
import torch

from timercd_lab.diagnostics import compare_states, rng_state
from timercd_lab.legacy import load_legacy_checkpoint
from timercd_lab.models import build_model, prepare_model
from timercd_lab.train import run_smoke, set_seed, train_model


@pytest.mark.parametrize("method", ["p0", "p1_clean"])
def test_training_loop_and_checkpoint_selection(tmp_path, train_tiny, method):
    config, run_dir, result = train_tiny(method, tmp_path / method, epochs=2)
    assert result["status"] == "completed"
    assert result["best_epoch"] in (0, 1)
    payload = torch.load(run_dir / "checkpoints/best.pth", map_location="cpu", weights_only=False)
    assert payload["config"]["experiment_id"] == config["experiment_id"]
    assert "rng" in payload["training_state"]
    if method == "p1_clean":
        assert (run_dir / "checkpoints/best_recon_cls.pth").is_file()
        assert result["best_recon_cls_epoch"] in (0, 1)
    else:
        assert not (run_dir / "checkpoints/best_recon_cls.pth").exists()


def test_resume_matches_uninterrupted_cpu_training(tmp_path, tiny_config):
    def prepare(config, run_dir):
        run_dir.mkdir(parents=True)
        set_seed(72)
        model = prepare_model(build_model(config), config)
        run_smoke(model, config)
        return model

    full_config = copy.deepcopy(tiny_config)
    full_config["optimization"]["epochs"] = 3
    full = tmp_path / "full"
    train_model(prepare(full_config, full), full_config, full)
    expected = torch.load(full / "checkpoints/epoch_0002.pth", map_location="cpu", weights_only=False)
    expected_rng = rng_state()

    short_config = copy.deepcopy(tiny_config)
    short_config["optimization"]["epochs"] = 2
    partial = tmp_path / "partial"
    train_model(prepare(short_config, partial), short_config, partial)
    checkpoint = partial / "checkpoints/epoch_0001.pth"

    resumed = tmp_path / "resumed"
    model = prepare(full_config, resumed)
    result = train_model(model, full_config, resumed, resume_from=checkpoint, checkpoint_keep_last=2)
    actual = torch.load(resumed / "checkpoints/epoch_0002.pth", map_location="cpu", weights_only=False)
    assert result["best_epoch"] == 2
    for key in ("model_state_dict", "optimizer_state_dict", "validation"):
        assert not compare_states(actual[key], expected[key], key)
    for key in ("best_loss", "best_epoch", "stale", "next_epoch"):
        assert actual["training_state"][key] == expected["training_state"][key]
    assert_rng_equal(rng_state(), expected_rng)


def assert_rng_equal(actual, expected):
    assert actual["python"] == expected["python"]
    assert actual["numpy"][0] == expected["numpy"][0]
    assert (actual["numpy"][1] == expected["numpy"][1]).all()
    assert actual["numpy"][2:] == expected["numpy"][2:]
    assert torch.equal(actual["torch_cpu"], expected["torch_cpu"])
    assert len(actual["torch_cuda"]) == len(expected["torch_cuda"])
    assert all(torch.equal(a, b) for a, b in zip(actual["torch_cuda"], expected["torch_cuda"]))


@pytest.mark.parametrize("method", ["p0", "p1_clean"])
def test_diagnostics_do_not_change_training(tmp_path, tiny_config, method):
    configs = []
    checkpoints = []
    for enabled in (False, True):
        config = copy.deepcopy(tiny_config)
        config["experiment_id"] = "p0_mask_x" if method == "p0" else "p1_mask_x_normal_clean"
        if method == "p1_clean":
            config["loss"]["normal_reference_weight"] = 1.0
            config["loss"]["normal_reference_conflict_atol"] = 1e-5
        if enabled:
            config["diagnostics"] = {
                "enabled": True, "every_batch": True, "start_epoch": 1,
                "loss_threshold": 1e20, "grad_threshold": 1e20,
            }
        run_dir = tmp_path / str(enabled)
        run_dir.mkdir()
        set_seed(72)
        model = prepare_model(build_model(config), config)
        run_smoke(model, config)
        train_model(model, config, run_dir)
        configs.append(config)
        checkpoints.append(torch.load(run_dir / "checkpoints/epoch_0001.pth", map_location="cpu", weights_only=False))
    assert not compare_states(checkpoints[0]["model_state_dict"], checkpoints[1]["model_state_dict"])
    assert not compare_states(checkpoints[0]["optimizer_state_dict"], checkpoints[1]["optimizer_state_dict"])
    assert checkpoints[0]["validation"] == checkpoints[1]["validation"]


def test_legacy_checkpoint_loader_reads_old_config_and_weights(tmp_path, train_tiny):
    config, run_dir, _ = train_tiny("p0", tmp_path / "legacy", epochs=1)
    checkpoint = run_dir / "checkpoints/best.pth"
    loaded_config, model, epoch = load_legacy_checkpoint(
        checkpoint, "p0", {"device": "cpu", "parallel": "none", "gpu_ids": None}
    )
    assert epoch == 0
    assert loaded_config.experiment_id == "p0_mask_x"
    original = build_model(config)
    original.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"])
    original.eval()
    x = torch.randn(2, 32, 1)
    visible = torch.ones(2, 32, dtype=torch.bool)
    assert torch.equal(original(x, visible)["logits"], model(x, visible)["logits"])


def test_build_optimizer_2d_weight_decay_grouping(tiny_config):
    from timercd_lab.train import build_optimizer

    model = build_model(tiny_config)
    opt = build_optimizer(model, {"learning_rate": 5e-4, "weight_decay": 1e-2, "weight_decay_2d_only": True})
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(1e-2)
    assert opt.param_groups[1]["weight_decay"] == pytest.approx(0.0)
    assert len(opt.param_groups[0]["params"]) > 0
    assert len(opt.param_groups[1]["params"]) > 0
    assert all(p.ndim >= 2 for p in opt.param_groups[0]["params"])
    assert all(p.ndim < 2 for p in opt.param_groups[1]["params"])
    total_grouped = sum(len(g["params"]) for g in opt.param_groups)
    total_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    assert total_grouped == total_trainable


def test_grad_accum_and_2d_wd_resume_matches_uninterrupted(tmp_path, tiny_config):
    def prepare(config, run_dir):
        run_dir.mkdir(parents=True)
        set_seed(72)
        model = prepare_model(build_model(config), config)
        run_smoke(model, config)
        return model

    full_config = copy.deepcopy(tiny_config)
    full_config["optimization"]["epochs"] = 3
    full_config["optimization"]["grad_accum_steps"] = 3
    full_config["optimization"]["weight_decay"] = 0.01
    full_config["optimization"]["weight_decay_2d_only"] = True
    full_config["optimization"]["lr_schedule"]["total_epochs"] = 3
    full = tmp_path / "full_ga"
    train_model(prepare(full_config, full), full_config, full)
    expected = torch.load(full / "checkpoints/epoch_0002.pth", map_location="cpu", weights_only=False)
    expected_rng = rng_state()

    short_config = copy.deepcopy(full_config)
    short_config["optimization"]["epochs"] = 2
    partial = tmp_path / "partial_ga"
    train_model(prepare(short_config, partial), short_config, partial)
    checkpoint = partial / "checkpoints/epoch_0001.pth"

    resumed = tmp_path / "resumed_ga"
    model = prepare(full_config, resumed)
    train_model(model, full_config, resumed, resume_from=checkpoint, checkpoint_keep_last=2)
    actual = torch.load(resumed / "checkpoints/epoch_0002.pth", map_location="cpu", weights_only=False)
    for key in ("model_state_dict", "optimizer_state_dict", "validation"):
        assert not compare_states(actual[key], expected[key], key)
    assert actual["training_state"]["optimization_control"] == expected["training_state"]["optimization_control"]
    assert_rng_equal(rng_state(), expected_rng)
