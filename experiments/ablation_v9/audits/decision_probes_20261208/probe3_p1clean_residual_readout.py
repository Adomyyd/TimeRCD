#!/usr/bin/env python3
"""Residual readout probe on cleaned 400k P1-clean (tests whether cleaned X0_hat carries real inference signal)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
ROOT = BASE.parents[1]
sys.path[:0] = [str(BASE), str(ROOT)]

from src.benchmark_eval import load_protocol, read_real_series, real_targets
from src.data import apply_input_mask, load_data, load_indices
from src.models import build_model
from utils.dataset import TimeRCDDataset

PROTOCOL = load_protocol()


def windows(values: np.ndarray, device: torch.device):
    arr = np.asarray(values, dtype=float).reshape(-1, 1)
    width = min(len(arr), int(PROTOCOL["window_size"]))
    ds = TimeRCDDataset(arr, width, stride=width, normalize=True)
    for i in range(len(ds)):
        x, valid = ds[i]
        yield i * width, x[None].to(device), valid[None].to(device), int(valid.sum())


@torch.inference_mode()
def extract_features(model, values: np.ndarray, device: torch.device) -> np.ndarray:
    result = []
    for _, x, valid, n in windows(values, device):
        hidden = model.encoder(x, valid)[0, :n, 0]
        logits = model.anomaly_head(hidden)
        margin = logits[:, 1] - logits[:, 0]
        indices = torch.arange(x.shape[1], device=device)
        phase = (indices // model.encoder.patch_size) % 4
        hide = phase[None, :] == torch.arange(4, device=device)[:, None]
        h = model.encoder(apply_input_mask(x.expand(4, -1, -1), hide), valid & ~hide)[phase[:n], indices[:n], 0]
        normal = model.normal_reference_head(h).flatten()
        observed = model.reconstruction_head(h).flatten()
        res_x0 = (x[0, :n, 0] - normal).abs()
        res_diff = (observed - normal).abs()
        result.append(torch.stack([margin, res_x0, res_diff], dim=1).cpu().numpy())
    arr = np.concatenate(result, axis=0).astype(np.float64)
    return arr


def event_stats(y: np.ndarray):
    y = np.asarray(y, dtype=int).reshape(-1)
    density = float(y.mean())
    padded = np.concatenate([[0], y, [0]])
    starts = np.flatnonzero(np.diff(padded) == 1)
    ends = np.flatnonzero(np.diff(padded) == -1)
    mean_len = float(np.mean(ends - starts)) if len(starts) else 0.0
    return mean_len, density


def eval_items(model, fits, items, device: torch.device, tag_name: str):
    rows = []
    for i, (sid, group, values, labels) in enumerate(items, 1):
        y = np.asarray(labels, dtype=int).reshape(-1)
        if not ((y == 1).any() and (y == 0).any()):
            continue
        z = extract_features(model, values, device)
        scores_lr = [expit((z[:, :len(w)] - mean) / scale @ w + bias) for w, bias, mean, scale in fits]
        ap_margin = float(average_precision_score(y, z[:, 0]))
        ap_lr_a = float(average_precision_score(y, scores_lr[0]))
        ap_lr_b = float(average_precision_score(y, scores_lr[1]))
        ap_res_x0 = float(average_precision_score(y, z[:, 1]))
        ap_res_diff = float(average_precision_score(y, z[:, 2]))
        r_m = rankdata(z[:, 0]) / len(y)
        r_x0 = rankdata(z[:, 1]) / len(y)
        ap_rank_50 = float(average_precision_score(y, 0.5 * r_m + 0.5 * r_x0))
        ap_rank_80 = float(average_precision_score(y, 0.8 * r_m + 0.2 * r_x0))
        mean_len, density = event_stats(y)
        rows.append({
            "series_id": sid,
            "group": group,
            "mean_ev_len": mean_len,
            "density": density,
            "ap_margin": ap_margin,
            "ap_lr_a": ap_lr_a,
            "ap_lr_b": ap_lr_b,
            "ap_res_x0": ap_res_x0,
            "ap_res_diff": ap_res_diff,
            "ap_rank_50": ap_rank_50,
            "ap_rank_80": ap_rank_80,
        })
        if i % 100 == 0:
            print(f"[residual_p1c] {tag_name} {i}", flush=True)
    return rows


def summarize(rows: list[dict], pred=lambda r: True):
    sub = [r for r in rows if pred(r)]
    if not sub:
        return {"n": 0}
    keys = ["ap_margin", "ap_lr_a", "ap_lr_b", "ap_res_x0", "ap_res_diff", "ap_rank_50", "ap_rank_80"]
    out = {"n": len(sub)}
    for k in keys:
        out[k] = float(np.mean([r[k] for r in sub]) * 100.0)
    out["delta_lr_b_minus_a"] = out["ap_lr_b"] - out["ap_lr_a"]
    out["delta_rank80_minus_margin"] = out["ap_rank_80"] - out["ap_margin"]
    out["wins_rank80"] = int(sum(r["ap_rank_80"] > r["ap_margin"] + 1e-12 for r in sub))
    out["losses_rank80"] = int(sum(r["ap_rank_80"] < r["ap_margin"] - 1e-12 for r in sub))
    return out


def main() -> None:
    t0 = perf_counter()
    torch.set_num_threads(2)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run = BASE / "runs/p1_clean_official_stable_20261130_1610"
    cfg = json.loads((run / "config.json").read_text())
    model = build_model(cfg)
    payload = torch.load(run / "checkpoints/best.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model = model.requires_grad_(False).eval().to(device)

    data_path = ROOT / cfg["data"]["path"]
    data = load_data(data_path)
    train_ids, valid_ids = load_indices(data_path, cfg["split"]["train_ratio"], cfg["split"]["seed"])
    train_ids, valid_ids = train_ids[:2048], valid_ids[:512]

    parts, labels = [], []
    rng = np.random.default_rng(112)
    for i, sid in enumerate(train_ids, 1):
        sample = data[sid]
        y = np.asarray(sample["labels"]).reshape(-1)
        ix = rng.choice(len(y), min(128, len(y)), replace=False)
        parts.append(extract_features(model, sample["time_series"], device)[ix])
        labels.append(y[ix])
        if i % 512 == 0:
            print(f"[residual_p1c] fit features {i}/{len(train_ids)}", flush=True)
    X_tr = np.concatenate(parts, axis=0)
    y_tr = np.concatenate(labels, axis=0)
    fits = []
    for n_feat in (1, 3):
        scaler = StandardScaler().fit(X_tr[:, :n_feat])
        lr = LogisticRegression(C=1.0, max_iter=200, tol=1e-8).fit(scaler.transform(X_tr[:, :n_feat]), y_tr)
        fits.append((lr.coef_[0], float(lr.intercept_[0]), scaler.mean_, scaler.scale_))

    syn_rows = eval_items(
        model, fits,
        ((sid, "synthetic", data[sid]["time_series"], data[sid]["labels"]) for sid in valid_ids),
        device, "synthetic",
    )
    targets = real_targets(ROOT / PROTOCOL["real_data_dir"])
    real_rows = eval_items(
        model, fits,
        ((path.stem, group, *read_real_series(path)[:2]) for group, path in targets),
        device, "real",
    )

    ref_list = json.loads((OUT.parent / "layer2_norm_probe_20261202/ref_exploded31.json").read_text())
    ref_ids = {item["series_id"] for item in ref_list}

    by_group = {g: summarize(real_rows, lambda r, gg=g: r["group"] == gg) for g in sorted({r["group"] for r in real_rows})}
    group_macro = {
        k: float(np.mean([v[k] for v in by_group.values()]))
        for k in ["ap_margin", "ap_lr_a", "ap_lr_b", "ap_res_x0", "ap_res_diff", "ap_rank_50", "ap_rank_80"]
    }
    summary = {
        "epoch": int(payload["epoch"]),
        "elapsed_seconds": round(perf_counter() - t0, 2),
        "fit_coef_3": fits[1][0].tolist(),
        "synthetic": summarize(syn_rows),
        "real_all": summarize(real_rows),
        "real_group_macro": group_macro,
        "real_non_exp669": summarize(real_rows, lambda r: r["series_id"] not in ref_ids),
        "real_exp31": summarize(real_rows, lambda r: r["series_id"] in ref_ids),
        "real_by_group": by_group,
        "real_by_ev_len": {
            "le_3": summarize(real_rows, lambda r: r["mean_ev_len"] <= 3),
            "3_20": summarize(real_rows, lambda r: 3 < r["mean_ev_len"] <= 20),
            "20_100": summarize(real_rows, lambda r: 20 < r["mean_ev_len"] <= 100),
            "gt_100": summarize(real_rows, lambda r: r["mean_ev_len"] > 100),
        },
        "real_by_density": {
            "le_1pct": summarize(real_rows, lambda r: r["density"] <= 0.01),
            "1_5pct": summarize(real_rows, lambda r: 0.01 < r["density"] <= 0.05),
            "5_15pct": summarize(real_rows, lambda r: 0.05 < r["density"] <= 0.15),
            "gt_15pct": summarize(real_rows, lambda r: r["density"] > 0.15),
        },
    }
    (OUT / "residual_readout_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (OUT / "residual_readout_rows.json").write_text(json.dumps(real_rows) + "\n", encoding="utf-8")
    print("[residual_p1c] DONE elapsed=", summary["elapsed_seconds"], flush=True)
    for k in ("synthetic", "real_all", "real_non_exp669", "real_exp31"):
        s = summary[k]
        print(f"  {k:16s} n={s['n']:3d} margin={s['ap_margin']:5.2f} res_x0={s['ap_res_x0']:5.2f} "
              f"lr_b={s['ap_lr_b']:5.2f} rank80={s['ap_rank_80']:5.2f} (W/L={s['wins_rank80']}/{s['losses_rank80']})")
    print("  group_macro:", {k: round(v, 2) for k, v in group_macro.items()})


if __name__ == "__main__":
    main()
