#!/usr/bin/env python3
"""Probe official TimeRCD univariate checkpoint on all 700 TSB-AD-U series using exact fast_probe protocol."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = Path(__file__).resolve().parent
ABLATION_ROOT = OUT.parents[1]
REPO_ROOT = ABLATION_ROOT.parents[1]
for p in (str(REPO_ROOT), str(ABLATION_ROOT), str(OUT.parent / "layer2_norm_probe_20261202")):
    if p not in sys.path:
        sys.path.insert(0, p)

from fast_probe_real700 import score_with_stats, summarize_subset
from src.benchmark_eval import load_protocol, read_real_series, real_targets
from time_rcd._core.ts_encoder_bi_bias import TimeSeriesEncoder


class OfficialUniScorer(nn.Module):
    def __init__(self, ts_cfg: dict):
        super().__init__()
        d_proj = int(ts_cfg["d_proj"])
        self.encoder = TimeSeriesEncoder(
            d_model=int(ts_cfg["d_model"]),
            d_proj=d_proj,
            patch_size=int(ts_cfg["patch_size"]),
            num_layers=int(ts_cfg["num_layers"]),
            num_heads=int(ts_cfg["num_heads"]),
            d_ff_dropout=float(ts_cfg.get("d_ff_dropout", 0.1)),
            use_rope=bool(ts_cfg.get("use_rope", True)),
            num_features=int(ts_cfg.get("num_features", 1)),
            activation=str(ts_cfg.get("activation", "gelu")),
        )
        self.anomaly_head = nn.Sequential(
            nn.Linear(d_proj, d_proj // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_proj // 2, 2),
        )
        self.final_norm = None

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x, valid)
        return self.anomaly_head(h).mean(dim=-2)


def load_official_scorer(ckpt_path: Path):
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ts_cfg = payload["config"]["ts_config"]
    scorer = OfficialUniScorer(ts_cfg)
    sd = payload["model_state_dict"]
    mapped = {}
    for k, v in sd.items():
        if k.startswith("ts_encoder."):
            mapped["encoder." + k[len("ts_encoder."):]] = v
        elif k.startswith("anomaly_head."):
            mapped[k] = v
    scorer.load_state_dict(mapped, strict=True)
    return scorer, payload


def main() -> None:
    t0 = perf_counter()
    ckpt_path = REPO_ROOT / "best_model/pretrain_checkpoint_best_uni.pth"
    scorer, payload = load_official_scorer(ckpt_path)
    if "--check-only" in sys.argv:
        print("strict load OK, epoch=", payload.get("epoch"), "loss=", payload.get("loss"))
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    scorer = scorer.to(device).eval()

    protocol = load_protocol()
    targets = real_targets(REPO_ROOT / protocol["real_data_dir"])
    ref_list = json.loads((OUT.parent / "layer2_norm_probe_20261202/ref_exploded31.json").read_text())
    ref_ids = {item["series_id"] for item in ref_list}

    rows = []
    for group, path in targets:
        values, labels, _boundary, _full = read_real_series(path)
        y = np.asarray(labels, dtype=int).reshape(-1)
        margin, h_max_abs, h_max_l2, z7_max_l2 = score_with_stats(scorer, values, protocol, device)
        y1 = margin[y == 1]
        y0 = margin[y == 0]
        ap = float(average_precision_score(y, margin)) if len(y1) and len(y0) else float("nan")
        roc = float(roc_auc_score(y, margin)) if len(y1) and len(y0) else float("nan")
        rows.append({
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
        })

    ref_rows = [r for r in rows if r["series_id"] in ref_ids]
    non_ref_rows = [r for r in rows if r["series_id"] not in ref_ids]
    exploded_by_ds = defaultdict(int)
    for r in rows:
        if r["norm_max"] > 50.0:
            exploded_by_ds[r["group"]] += 1

    opt_state = payload.get("optimizer_state_dict", {}).get("state", {})
    opt_steps = int(next(iter(opt_state.values()))["step"]) if opt_state else None
    report = {
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": int(payload.get("epoch", -1)),
        "optimizer_steps": opt_steps,
        "elapsed_seconds": round(perf_counter() - t0, 2),
        "all": summarize_subset(rows),
        "ref_exploded31": summarize_subset(ref_rows),
        "ref_non_exploded669": summarize_subset(non_ref_rows),
        "norm_max_gt50_by_group": dict(sorted(exploded_by_ds.items())),
        "top10_norm_max": sorted(
            [{"series_id": r["series_id"], "group": r["group"], "norm_max": round(r["norm_max"], 2),
              "h_max_l2": round(r["h_max_l2"], 1), "z7_max_l2": round(r["z7_max_l2"], 1),
              "auc_pr": round(r["auc_pr"] * 100, 2) if np.isfinite(r["auc_pr"]) else None}
             for r in rows],
            key=lambda x: -(x["norm_max"] if np.isfinite(x["norm_max"]) else -1e9),
        )[:10],
        "top10_z7_l2": sorted(
            [{"series_id": r["series_id"], "group": r["group"], "z7_max_l2": round(r["z7_max_l2"], 1),
              "h_max_l2": round(r["h_max_l2"], 1), "norm_max": round(r["norm_max"], 2),
              "auc_pr": round(r["auc_pr"] * 100, 2) if np.isfinite(r["auc_pr"]) else None}
             for r in rows],
            key=lambda x: -x["z7_max_l2"],
        )[:10],
    }
    (OUT / "official_uni_probe.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name in ("all", "ref_exploded31", "ref_non_exploded669"):
        s = report[name]
        print(
            f"[official_uni] {name:20s} n={s['count']:3d} "
            f"grp_AP={s['group_macro_auc_pr']*100:5.2f} ser_AP={s['series_macro_auc_pr']*100:5.2f} "
            f"ser_ROC={s['series_macro_auc_roc']*100:5.2f} | "
            f"norm>30={s['norm_max_gt30']:2d} >50={s['norm_max_gt50']:2d} >100={s['norm_max_gt100']:2d} | "
            f"max_h={s['max_h_l2']:7.1f} max_z7={s['max_z7_l2']:7.1f}"
        )


if __name__ == "__main__":
    main()
