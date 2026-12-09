#!/usr/bin/env python3
"""Fast (~2 min) GPU-only explosion & AUC-PR/AUC-ROC probe across all 700 TSB-AD-U series."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

ABLATION_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = ABLATION_ROOT.parents[1]
for p in (str(REPO_ROOT), str(ABLATION_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.benchmark_eval import detection_model, load_protocol, read_real_series, real_targets, verify_checkpoint_config
from src.config import load_config
from src.models import anomaly_head_mode, build_model, final_norm_mode, sublayer_norm_mode


def score_with_stats(scorer: torch.nn.Module, values: np.ndarray, protocol: dict, device: torch.device):
    from utils.dataset import TimeRCDDataset

    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    window = min(int(protocol["window_size"]), len(arr))
    dataset = TimeRCDDataset(arr, window_size=window, stride=window, normalize=True)
    loader = DataLoader(dataset, batch_size=int(protocol["inference_batch_size"]), shuffle=False, num_workers=0)

    h_max_abs = 0.0
    h_max_l2 = 0.0
    z7_max_l2 = 0.0

    def _h_hook(_mod, _inp, out):
        nonlocal h_max_abs, h_max_l2
        t = out.detach()
        a = float(t.abs().max().item())
        l2 = float(t.norm(dim=-1).max().item())
        if a > h_max_abs:
            h_max_abs = a
        if l2 > h_max_l2:
            h_max_l2 = l2

    def _z7_hook(_mod, _inp, out):
        nonlocal z7_max_l2
        l2 = float(out.detach().norm(dim=-1).max().item())
        if l2 > z7_max_l2:
            z7_max_l2 = l2

    hook_target = scorer.final_norm if getattr(scorer, "final_norm", None) is not None else scorer.encoder
    handle_h = hook_target.register_forward_hook(_h_hook)
    handle_z7 = scorer.encoder.transformer_encoder.register_forward_hook(_z7_hook)
    margins = []
    try:
        with torch.no_grad():
            for x, valid in loader:
                logits = scorer(x.to(device), valid.to(device))
                margins.append((logits[..., 1] - logits[..., 0]).cpu().numpy().reshape(-1))
    finally:
        handle_h.remove()
        handle_z7.remove()

    margin = np.concatenate(margins)[: len(arr)]
    return margin, h_max_abs, h_max_l2, z7_max_l2


def score_with_h_stats(scorer: torch.nn.Module, values: np.ndarray, protocol: dict, device: torch.device):
    margin, h_max_abs, h_max_l2, _z7 = score_with_stats(scorer, values, protocol, device)
    return margin, h_max_abs, h_max_l2


def summarize_subset(rows: list[dict]) -> dict:
    if not rows:
        return {"count": 0}
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)

    def _mean(vals):
        arr = np.asarray(vals, dtype=float)
        fin = arr[np.isfinite(arr)]
        return float(fin.mean()) if len(fin) else None

    group_ap = {g: _mean([r["auc_pr"] for r in rs]) for g, rs in sorted(by_group.items())}
    group_roc = {g: _mean([r["auc_roc"] for r in rs]) for g, rs in sorted(by_group.items())}
    return {
        "count": len(rows),
        "series_macro_auc_pr": _mean([r["auc_pr"] for r in rows]),
        "series_macro_auc_roc": _mean([r["auc_roc"] for r in rows]),
        "group_macro_auc_pr": _mean(list(group_ap.values())),
        "group_macro_auc_roc": _mean(list(group_roc.values())),
        "group_auc_pr": group_ap,
        "norm_max_gt30": sum(r["norm_max"] > 30.0 for r in rows),
        "norm_max_gt50": sum(r["norm_max"] > 50.0 for r in rows),
        "norm_max_gt100": sum(r["norm_max"] > 100.0 for r in rows),
        "max_logit_gt17": sum(r["max_logit"] > 17.0 for r in rows),
        "mean_y1_logit": _mean([r["mean_y1"] for r in rows]),
        "mean_y0_logit": _mean([r["mean_y0"] for r in rows]),
        "mean_logit_gap": _mean([r["mean_y1"] - r["mean_y0"] for r in rows]),
        "max_h_abs": max(r["h_max_abs"] for r in rows),
        "max_h_l2": max(r["h_max_l2"] for r in rows),
        "p95_h_l2": float(np.percentile([r["h_max_l2"] for r in rows], 95)),
        "h_l2_gt1000": sum(r["h_max_l2"] > 1000.0 for r in rows),
        "h_l2_gt2000": sum(r["h_max_l2"] > 2000.0 for r in rows),
        "max_z7_l2": max(r["z7_max_l2"] for r in rows),
        "p95_z7_l2": float(np.percentile([r["z7_max_l2"] for r in rows], 95)),
        "z7_l2_gt1000": sum(r["z7_max_l2"] > 1000.0 for r in rows),
        "z7_l2_gt2000": sum(r["z7_max_l2"] > 2000.0 for r in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast 700-series GPU explosion & AUC-PR probe")
    parser.add_argument("--run-dir", required=True, help="Training run directory containing config.json and checkpoints/")
    parser.add_argument("--checkpoint", default="checkpoints/best.pth", help="Checkpoint path relative to run-dir or absolute")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ref-exploded", default=str(Path(__file__).resolve().parent / "ref_exploded31.json"))
    parser.add_argument("--output", help="Optional output JSON path")
    parser.add_argument("--limit", type=int, default=None, help="Optional series limit for quick smoke test")
    args = parser.parse_args()

    t0 = perf_counter()
    run_dir = Path(args.run_dir).resolve()
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = run_dir / ckpt_path

    cfg = load_config(run_dir / "config.json").as_dict()
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    verify_checkpoint_config(payload, cfg)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_model(cfg)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device).eval()
    scorer = detection_model(model).to(device).eval()

    protocol = load_protocol()
    targets = real_targets(protocol["real_data_dir"])
    if args.limit is not None:
        targets = targets[: args.limit]

    ref_ids = {item["series_id"] for item in json.loads(Path(args.ref_exploded).read_text(encoding="utf-8"))}

    rows = []
    for idx, (group, path) in enumerate(targets, 1):
        values, labels, _boundary, _full = read_real_series(path)
        margin, h_max_abs, h_max_l2, z7_max_l2 = score_with_stats(scorer, values, protocol, device)
        y = labels.astype(np.int32)
        y0 = margin[y == 0]
        y1 = margin[y == 1]
        ap = float(average_precision_score(y, margin)) if len(y1) and len(y0) else float("nan")
        roc = float(roc_auc_score(y, margin)) if len(y1) and len(y0) else float("nan")
        rows.append(
            {
                "series_id": path.stem,
                "group": group,
                "auc_pr": ap,
                "auc_roc": roc,
                "norm_max": float(y0.max()) if len(y0) else float("nan"),
                "max_logit": float(margin.max()),
                "mean_y1": float(y1.mean()) if len(y1) else float("nan"),
                "mean_y0": float(y0.mean()) if len(y0) else float("nan"),
                "h_max_abs": h_max_abs,
                "h_max_l2": h_max_l2,
                "z7_max_l2": z7_max_l2,
                "in_ref_exploded31": path.stem in ref_ids,
            }
        )
        if idx % 100 == 0 or idx == len(targets):
            print(f"[{idx:3d}/{len(targets)}] elapsed={perf_counter() - t0:.1f}s", flush=True)

    exploded_by_ds = defaultdict(int)
    for r in rows:
        if r["norm_max"] > 50.0:
            exploded_by_ds[r["group"]] += 1

    ref_rows = [r for r in rows if r["in_ref_exploded31"]]
    ok_rows = [r for r in rows if not r["in_ref_exploded31"]]
    report = {
        "run_dir": str(run_dir.name),
        "checkpoint": str(ckpt_path.name),
        "checkpoint_epoch": payload.get("epoch"),
        "experiment_id": cfg["experiment_id"],
        "final_norm": final_norm_mode(cfg),
        "anomaly_head_mode": anomaly_head_mode(cfg),
        "sublayer_norm": sublayer_norm_mode(cfg),
        "max_samples": cfg["split"].get("max_samples"),
        "elapsed_seconds": round(perf_counter() - t0, 2),
        "all": summarize_subset(rows),
        "ref_exploded31": summarize_subset(ref_rows),
        "ref_non_exploded669": summarize_subset(ok_rows),
        "norm_max_gt50_by_group": dict(sorted(exploded_by_ds.items())),
        "top10_norm_max": sorted(
            [{"series_id": r["series_id"], "group": r["group"], "norm_max": round(r["norm_max"], 2), "h_max_l2": round(r["h_max_l2"], 1), "z7_max_l2": round(r["z7_max_l2"], 1), "auc_pr": round(r["auc_pr"] * 100, 2)} for r in rows],
            key=lambda x: -x["norm_max"],
        )[:10],
        "top10_z7_l2": sorted(
            [{"series_id": r["series_id"], "group": r["group"], "z7_max_l2": round(r["z7_max_l2"], 1), "h_max_l2": round(r["h_max_l2"], 1), "norm_max": round(r["norm_max"], 2), "auc_pr": round(r["auc_pr"] * 100, 2)} for r in rows],
            key=lambda x: -x["z7_max_l2"],
        )[:10],
    }

    print("\n=== FAST REAL700 PROBE SUMMARY ===")
    for tag in ("all", "ref_exploded31", "ref_non_exploded669"):
        s = report[tag]
        if not s.get("count"):
            continue
        print(
            f"  {tag:<20} (n={s['count']:3d}): "
            f"grp_AP={s['group_macro_auc_pr']*100:5.2f} ser_AP={s['series_macro_auc_pr']*100:5.2f} "
            f"ser_ROC={s['series_macro_auc_roc']*100:5.2f} | "
            f"norm>50={s['norm_max_gt50']:2d} (>100={s['norm_max_gt100']:2d}) | "
            f"max_h_l2={s['max_h_l2']:7.1f} max_z7_l2={s['max_z7_l2']:7.1f} | "
            f"y0={s['mean_y0_logit']:6.2f} y1={s['mean_y1_logit']:5.2f} gap={s['mean_logit_gap']:5.2f}"
        )
    print("  norm_max>50 by group:", report["norm_max_gt50_by_group"])
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"Saved probe report to {out_p}")


if __name__ == "__main__":
    main()
