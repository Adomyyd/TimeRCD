#!/usr/bin/env python3
"""Trainer for capacity-matched classification-only side branch (P2-cls ablation)."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import (
    LengthBucketBatchSampler,
    PairedTimeSeriesDataset,
    apply_input_mask,
    collate_samples,
    load_indices,
    sample_lengths,
    sample_patch_mask,
)
from .side_cls import ClassificationSideBranch, compute_side_cls_loss
from .train_blindspot import build_optimizer, lr_for_epoch, max_linear_spectral_norm, set_seed


@torch.inference_mode()
def evaluate_val(model_exec: nn.Module, core: ClassificationSideBranch, loader: DataLoader, device: torch.device, n_gpus: int) -> dict[str, float]:
    model_exec.eval()
    total_loss = 0.0
    total_pts = 0
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        logits = model_exec(x, valid) if x.shape[0] >= n_gpus else core(x, valid)
        res = compute_side_cls_loss(logits, {"y": y, "valid": valid})
        denom = int(res["denominator"])
        total_loss += float(res["total"].item()) * denom
        total_pts += denom
    return {"val_ce": total_loss / max(1, total_pts)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", default="experiments/runs")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    run_dir = Path(args.output_root) / args.run_id
    ckpt_dir = run_dir / "checkpoints"
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing run_dir: {run_dir}")
    ckpt_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    seed = int(cfg["runtime"]["seed"])
    set_seed(seed)

    gpu_ids = list(cfg["runtime"]["gpu_ids"])
    device = torch.device(f"cuda:{gpu_ids[0]}")
    n_gpus = len(gpu_ids)

    data_path = cfg["data"]["path"]
    split_cfg = cfg["split"]
    train_idx, val_idx = load_indices(
        data_path,
        train_ratio=float(split_cfg["train_ratio"]),
        seed=int(split_cfg["seed"]),
        max_samples=int(split_cfg["max_samples"]),
    )
    lengths = sample_lengths(data_path)
    train_ds = PairedTimeSeriesDataset(data_path, train_idx)
    val_ds = PairedTimeSeriesDataset(data_path, val_idx)

    opt_cfg = cfg["optimization"]
    bs = int(opt_cfg["batch_size"])
    ga = int(opt_cfg["grad_accum_steps"])
    num_workers = int(opt_cfg.get("num_workers", 0))

    train_sampler = LengthBucketBatchSampler(
        indices=list(range(len(train_idx))),
        lengths=[lengths[i] for i in train_idx],
        batch_size=bs,
        seed=seed,
        bucket_multiplier=int(opt_cfg.get("bucket_multiplier", 50)),
    )
    val_sampler = LengthBucketBatchSampler(
        indices=list(range(len(val_idx))),
        lengths=[lengths[i] for i in val_idx],
        batch_size=bs,
        seed=seed,
        bucket_multiplier=int(opt_cfg.get("bucket_multiplier", 50)),
    )
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collate_samples, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, collate_fn=collate_samples, num_workers=num_workers, pin_memory=True)

    core = ClassificationSideBranch(**cfg["side_cls"]).to(device)
    n_params = sum(p.numel() for p in core.parameters())
    model_exec: nn.Module = nn.DataParallel(core, device_ids=gpu_ids) if n_gpus > 1 else core

    optimizer = build_optimizer(core, opt_cfg)

    inp_cfg = cfg["input"]
    mask_ratio = float(inp_cfg.get("mask_ratio", 0.15))
    mask_patch_size = int(inp_cfg.get("mask_patch_size", 16))
    epochs = int(opt_cfg["epochs"])
    patience = int(opt_cfg["early_stopping_patience"])
    clip_norm = float(opt_cfg["gradient_clip_norm"])
    log_freq = int(opt_cfg.get("log_freq", 100))

    log_path = run_dir / "train.log"

    def log(msg: str) -> None:
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    log(f"Start {args.run_id}: params={n_params:,} ({n_params/1e6:.2f}M), gpus={gpu_ids}, train={len(train_idx)}, val={len(val_idx)}, bs={bs}, ga={ga}, eff_bs={bs*ga}, mask_ratio={mask_ratio}")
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
        steps = len(train_loader)
        grad_norms = []
        mask_gen = torch.Generator().manual_seed(seed + epoch * 10007)

        for step, batch in enumerate(train_loader, 1):
            x = batch["x"]
            valid = batch["valid"]
            if mask_ratio > 0.0:
                mask = sample_patch_mask(valid, mask_patch_size=mask_patch_size, ratio=mask_ratio, generator=mask_gen)
                x_in = apply_input_mask(x, mask).to(device, non_blocking=True)
            else:
                x_in = x.to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            valid_dev = valid.to(device, non_blocking=True)

            logits = model_exec(x_in, valid_dev) if x_in.shape[0] >= n_gpus else core(x_in, valid_dev)
            res = compute_side_cls_loss(logits, {"y": y, "valid": valid_dev})
            loss = res["total"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch={epoch}, step={step}: {loss.item()}")

            rem = steps - ((step - 1) // ga) * ga
            group_size = min(ga, rem)
            (loss / group_size).backward()

            denom = int(res["denominator"])
            ep_loss_sum += float(loss.item()) * denom
            ep_denom += denom

            if step % ga == 0 or step == steps:
                gn = float(torch.nn.utils.clip_grad_norm_(core.parameters(), clip_norm).item())
                grad_norms.append(gn)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if step % log_freq == 0 or step == steps:
                log(f"  ep {epoch:02d}/{epochs} step {step:04d}/{steps} lr={lr:.2e} tr_ce={ep_loss_sum/max(1,ep_denom):.5f} gn={grad_norms[-1] if grad_norms else 0.0:.3f}")

        tr_ce = ep_loss_sum / max(1, ep_denom)
        val_stats = evaluate_val(model_exec, core, val_loader, device, n_gpus)
        spec_max = max_linear_spectral_norm(core)
        ep_sec = time.perf_counter() - t_ep

        rec = {
            "epoch": epoch,
            "lr": lr,
            "train_ce": round(tr_ce, 6),
            "val_ce": round(val_stats["val_ce"], 6),
            "max_linear_sigma": round(spec_max, 4),
            "max_grad_norm": round(max(grad_norms) if grad_norms else 0.0, 4),
            "elapsed_sec": round(ep_sec, 1),
        }
        history.append(rec)
        log(f"[EP {epoch:02d}] tr_ce={rec['train_ce']:.5f} val_ce={rec['val_ce']:.5f} sigma_max={rec['max_linear_sigma']:.3f} time={ep_sec:.1f}s")

        payload = {
            "epoch": epoch,
            "config": cfg,
            "model_state_dict": core.state_dict(),
            "metrics": rec,
        }
        torch.save(payload, ckpt_dir / "last.pth")
        if val_stats["val_ce"] < best_val:
            best_val = val_stats["val_ce"]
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
        "best_val_ce": round(best_val, 6),
        "total_seconds": round(total_sec, 1),
    }
    (run_dir / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    log(f"DONE {args.run_id}: best_epoch={best_epoch}, best_val_ce={best_val:.6f}, total={total_sec:.1f}s")


if __name__ == "__main__":
    main()
