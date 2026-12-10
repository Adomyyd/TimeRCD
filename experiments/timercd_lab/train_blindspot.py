#!/usr/bin/env python3
"""Standalone config-driven trainer for the decoupled BlindSpotCounterfactualBranch (Gate 2A / 2B)."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "experiments") not in sys.path:
    sys.path.insert(0, str(REPO / "experiments"))

from timercd_lab.blindspot import BlindSpotCounterfactualBranch, compute_blindspot_loss
from timercd_lab.data import (
    LengthBucketBatchSampler,
    PairedTimeSeriesDataset,
    collate_samples,
    load_indices,
    sample_lengths,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class _FlatBlindSpotWrapper(nn.Module):
    """Flatten nested dict outputs into stacked tensors for clean nn.DataParallel gather."""

    def __init__(self, core: BlindSpotCounterfactualBranch):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor, valid: torch.Tensor):
        out = self.core(x, valid)
        mu_stack = torch.stack([out["mu"][r] for r in self.core.radii], dim=1)  # (B, R, T, C)
        if "var" in out:
            var_stack = torch.stack([out["var"][r] for r in self.core.radii], dim=1)
            return mu_stack, var_stack
        return (mu_stack,)


def _unstack_output(packed, radii: tuple[int, ...]) -> dict[str, dict[int, torch.Tensor]]:
    mu_stack = packed[0]
    res: dict[str, dict[int, torch.Tensor]] = {"mu": {r: mu_stack[:, i] for i, r in enumerate(radii)}}
    if len(packed) > 1:
        var_stack = packed[1]
        res["var"] = {r: var_stack[:, i] for i, r in enumerate(radii)}
    return res


def build_optimizer(model: nn.Module, opt_cfg: dict) -> torch.optim.AdamW:
    lr = float(opt_cfg["learning_rate"])
    wd = float(opt_cfg["weight_decay"])
    if not bool(opt_cfg.get("weight_decay_2d_only", True)):
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )


def lr_for_epoch(epoch: int, opt_cfg: dict) -> float:
    sched = opt_cfg["lr_schedule"]
    base_lr = float(opt_cfg["learning_rate"])
    min_lr = float(sched["min_lr"])
    warmup = int(sched["warmup_epochs"])
    total = int(sched["total_epochs"])
    start_factor = float(sched["start_factor"])
    if epoch <= warmup:
        frac = (epoch - 1) / max(1, warmup)
        return base_lr * (start_factor + (1.0 - start_factor) * frac)
    progress = min(1.0, (epoch - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def max_linear_spectral_norm(model: nn.Module) -> float:
    max_s = 0.0
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.Linear) and m.weight.ndim == 2:
                s = float(torch.linalg.matrix_norm(m.weight.detach().float(), ord=2).item())
                if s > max_s:
                    max_s = s
    return max_s


def evaluate_val(model_exec: nn.Module, core: BlindSpotCounterfactualBranch, val_loader: DataLoader,
                 loss_cfg: dict, device: torch.device, n_gpus: int) -> dict:
    model_exec.eval()
    total_loss_sum = 0.0
    total_denom = 0
    total_filtered = 0
    total_active = 0
    sq_sum = 0.0
    with torch.inference_mode():
        for batch in val_loader:
            x = batch["x"].to(device, non_blocking=True)
            x0 = batch["x0"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            dev_batch = {"x": x, "x0": x0, "y": y, "valid": valid}
            packed = model_exec(x, valid) if x.shape[0] >= n_gpus else _FlatBlindSpotWrapper(core)(x, valid)
            out = _unstack_output(packed, core.radii)
            res = compute_blindspot_loss(
                out,
                dev_batch,
                conflict_atol=loss_cfg["conflict_atol"],
                target_key=loss_cfg["target_key"],
                beta_nll=loss_cfg["beta_nll"],
            )
            denom = int(res["denominator"])
            total_loss_sum += float(res["total"].item()) * denom
            total_denom += denom
            total_filtered += int(res["filtered_count"])
            total_active += int(res["active_count"])
            # Also track pure MSE on r0 for clean cross-stage comparison
            r0 = core.radii[0]
            mse_res = compute_blindspot_loss(
                {"mu": {r0: out["mu"][r0]}},
                dev_batch,
                conflict_atol=loss_cfg["conflict_atol"],
                target_key=loss_cfg["target_key"],
                beta_nll=None,
            )
            sq_sum += float(mse_res["total"].item()) * denom
    return {
        "val_loss": total_loss_sum / max(1, total_denom),
        "val_mse_r0": sq_sum / max(1, total_denom),
        "val_points": total_denom,
        "val_active": total_active,
        "val_filtered": total_filtered,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--run-id", type=str, required=True)
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    run_dir = REPO / "experiments/runs" / args.run_id
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing run_dir: {run_dir}")
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    set_seed(int(cfg["runtime"]["seed"]))
    gpu_ids = [int(g) for g in cfg["runtime"]["gpu_ids"]]
    device = torch.device(f"cuda:{gpu_ids[0]}" if torch.cuda.is_available() else "cpu")
    n_gpus = len(gpu_ids) if torch.cuda.is_available() else 1

    core = BlindSpotCounterfactualBranch(**cfg["blindspot"]).to(device)
    n_params = sum(p.numel() for p in core.parameters())
    wrapped = _FlatBlindSpotWrapper(core)
    model_exec = nn.DataParallel(wrapped, device_ids=gpu_ids) if n_gpus > 1 else wrapped

    data_path = REPO / cfg["data"]["path"]
    train_idx, val_idx = load_indices(
        data_path,
        float(cfg["split"]["train_ratio"]),
        int(cfg["split"]["seed"]),
        max_samples=cfg["split"].get("max_samples"),
    )
    lengths = sample_lengths(data_path)

    opt_cfg = cfg["optimization"]
    bs = int(opt_cfg["batch_size"])
    ga = int(opt_cfg["grad_accum_steps"])
    num_workers = int(opt_cfg.get("num_workers", 2))

    train_ds = PairedTimeSeriesDataset(data_path, train_idx)
    val_ds = PairedTimeSeriesDataset(data_path, val_idx)
    train_sampler = LengthBucketBatchSampler(
        list(range(len(train_idx))),
        [lengths[i] for i in train_idx],
        bs,
        int(cfg["runtime"]["seed"]),
        int(opt_cfg.get("bucket_multiplier", 50)),
    )
    val_sampler = LengthBucketBatchSampler(
        list(range(len(val_idx))),
        [lengths[i] for i in val_idx],
        bs,
        int(cfg["runtime"]["seed"]) + 1,
        int(opt_cfg.get("bucket_multiplier", 50)),
    )
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=num_workers, collate_fn=collate_samples, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, num_workers=num_workers, collate_fn=collate_samples, pin_memory=True)

    optimizer = build_optimizer(core, opt_cfg)
    loss_cfg = cfg["loss"]
    epochs = int(opt_cfg["epochs"])
    patience = int(opt_cfg["early_stopping_patience"])
    clip_norm = float(opt_cfg["gradient_clip_norm"])
    log_freq = int(opt_cfg.get("log_freq", 100))

    log_path = run_dir / "train.log"

    def log(msg: str) -> None:
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    log(f"Start {args.run_id}: params={n_params:,} ({n_params/1e6:.2f}M), gpus={gpu_ids}, train={len(train_idx)}, val={len(val_idx)}, bs={bs}, ga={ga}, eff_bs={bs*ga}")
    (run_dir / "status.json").write_text(json.dumps({"status": "running", "params": n_params, "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2) + "\n")

    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history = []
    t_all = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        train_sampler.set_epoch(epoch)
        lr = lr_for_epoch(epoch, opt_cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        model_exec.train()
        optimizer.zero_grad(set_to_none=True)
        ep_loss_sum = 0.0
        ep_denom = 0
        ep_filtered = 0
        steps = len(train_loader)
        grad_norms = []

        for step, batch in enumerate(train_loader, 1):
            x = batch["x"].to(device, non_blocking=True)
            x0 = batch["x0"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            dev_batch = {"x": x, "x0": x0, "y": y, "valid": valid}

            packed = model_exec(x, valid) if x.shape[0] >= n_gpus else wrapped(x, valid)
            out = _unstack_output(packed, core.radii)
            res = compute_blindspot_loss(
                out,
                dev_batch,
                conflict_atol=loss_cfg["conflict_atol"],
                target_key=loss_cfg["target_key"],
                beta_nll=loss_cfg["beta_nll"],
            )
            loss = res["total"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch={epoch}, step={step}: {loss.item()}")

            # Scale by actual accumulation group size
            rem = steps - ((step - 1) // ga) * ga
            group_size = min(ga, rem)
            (loss / group_size).backward()

            denom = int(res["denominator"])
            ep_loss_sum += float(loss.item()) * denom
            ep_denom += denom
            ep_filtered += int(res["filtered_count"])

            if step % ga == 0 or step == steps:
                gn = float(torch.nn.utils.clip_grad_norm_(core.parameters(), clip_norm).item())
                grad_norms.append(gn)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if step % log_freq == 0 or step == steps:
                log(f"  ep {epoch:02d}/{epochs} step {step:04d}/{steps} lr={lr:.2e} tr_loss={ep_loss_sum/max(1,ep_denom):.5f} gn={grad_norms[-1] if grad_norms else 0.0:.3f}")

        tr_loss = ep_loss_sum / max(1, ep_denom)
        val_stats = evaluate_val(model_exec, core, val_loader, loss_cfg, device, n_gpus)
        spec_max = max_linear_spectral_norm(core)
        ep_sec = time.perf_counter() - t_ep

        rec = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": round(tr_loss, 6),
            "val_loss": round(val_stats["val_loss"], 6),
            "val_mse_r0": round(val_stats["val_mse_r0"], 6),
            "max_linear_sigma": round(spec_max, 4),
            "max_grad_norm": round(max(grad_norms) if grad_norms else 0.0, 4),
            "elapsed_sec": round(ep_sec, 1),
        }
        history.append(rec)
        log(f"[EP {epoch:02d}] tr={rec['train_loss']:.5f} val={rec['val_loss']:.5f} val_mse_r0={rec['val_mse_r0']:.5f} sigma_max={rec['max_linear_sigma']:.3f} time={ep_sec:.1f}s")

        payload = {
            "epoch": epoch,
            "config": cfg,
            "model_state_dict": core.state_dict(),
            "metrics": rec,
        }
        torch.save(payload, ckpt_dir / "last.pth")
        if val_stats["val_loss"] < best_val:
            best_val = val_stats["val_loss"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save(payload, ckpt_dir / "best.pth")
        else:
            bad_epochs += 1

        (run_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        if bad_epochs >= patience:
            log(f"Early stopping at epoch {epoch} (best_epoch={best_epoch}, best_val={best_val:.6f})")
            break

    total_sec = time.perf_counter() - t_all
    status = {
        "status": "completed",
        "params": n_params,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val, 6),
        "total_seconds": round(total_sec, 1),
    }
    (run_dir / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    log(f"DONE {args.run_id}: best_epoch={best_epoch}, best_val={best_val:.6f}, total={total_sec:.1f}s")


if __name__ == "__main__":
    main()
