#!/usr/bin/env python3
"""Full 700-series comparison: P0/P1c margin vs P0 |X-X_hat| vs P1c |X-X_hat| vs P1c |X-X0_hat| vs trivial baselines."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import average_precision_score

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
ROOT = BASE.parents[1]
sys.path[:0] = [str(BASE), str(ROOT)]

from src.benchmark_eval import load_protocol, read_real_series, real_targets
from src.data import apply_input_mask
from src.models import build_model
from utils.dataset import TimeRCDDataset


def _load_model(run_name: str, device: torch.device):
    run = BASE / "runs" / run_name
    cfg = json.loads((run / "config.json").read_text())
    m = build_model(cfg)
    st = torch.load(run / "checkpoints/best.pth", map_location="cpu", weights_only=False)
    m.load_state_dict(st["model_state_dict"], strict=True)
    return m.eval().requires_grad_(False).to(device)


def _event_stats(y: np.ndarray):
    density = float(y.mean())
    padded = np.concatenate([[0], y, [0]])
    starts = np.flatnonzero(np.diff(padded) == 1)
    ends = np.flatnonzero(np.diff(padded) == -1)
    mean_len = float(np.mean(ends - starts)) if len(starts) else 0.0
    return mean_len, density


def _worker(args):
    gpu_id, items = args
    torch.set_num_threads(2)
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    protocol = load_protocol()
    m_p0 = _load_model("p0_official_stable_20261117_130401", device)
    m_p1c = _load_model("p1_clean_official_stable_20261130_1610", device)

    rows = []
    with torch.inference_mode():
        for idx, (group, path_str) in enumerate(items, 1):
            path = Path(path_str)
            values, labels, _, _ = read_real_series(path)
            y = labels.reshape(-1).astype(int)
            if not ((y == 1).any() and (y == 0).any()):
                continue
            x_raw = values.reshape(-1).astype(float)
            nbr = np.empty_like(x_raw)
            nbr[1:-1] = 0.5 * (x_raw[:-2] + x_raw[2:])
            nbr[0], nbr[-1] = x_raw[1], x_raw[-2]
            triv_nbr = np.abs(x_raw - nbr)
            kernel = np.ones(31) / 31.0
            rmean = np.convolve(np.pad(x_raw, 15, mode="edge"), kernel, mode="valid")
            triv_roll = np.abs(x_raw - rmean)

            width = min(len(x_raw), int(protocol["window_size"]))
            ds = TimeRCDDataset(values.reshape(-1, 1), width, stride=width, normalize=True)
            p0_m, p1c_m, p0_obs, p1c_obs, p1c_x0 = [], [], [], [], []
            for i in range(len(ds)):
                x, valid = ds[i]
                x, valid = x[None].to(device), valid[None].to(device)
                n = int(valid.sum())
                l0 = m_p0.anomaly_head(m_p0.encoder(x, valid)[0, :n, 0])
                p0_m.append((l0[:, 1] - l0[:, 0]).cpu().numpy())
                l1 = m_p1c.anomaly_head(m_p1c.encoder(x, valid)[0, :n, 0])
                p1c_m.append((l1[:, 1] - l1[:, 0]).cpu().numpy())

                indices = torch.arange(x.shape[1], device=device)
                phase = (indices // m_p1c.encoder.patch_size) % 4
                hide = phase[None, :] == torch.arange(4, device=device)[:, None]
                xm = apply_input_mask(x.expand(4, -1, -1), hide)
                vm = valid & ~hide
                hm0 = m_p0.encoder(xm, vm)[phase[:n], indices[:n], 0]
                p0_obs.append((x[0, :n, 0] - m_p0.reconstruction_head(hm0).flatten()).abs().cpu().numpy())
                hm1 = m_p1c.encoder(xm, vm)[phase[:n], indices[:n], 0]
                p1c_obs.append((x[0, :n, 0] - m_p1c.reconstruction_head(hm1).flatten()).abs().cpu().numpy())
                p1c_x0.append((x[0, :n, 0] - m_p1c.normal_reference_head(hm1).flatten()).abs().cpu().numpy())

            mean_len, density = _event_stats(y)
            rows.append({
                "series_id": path.stem,
                "group": group,
                "mean_ev_len": mean_len,
                "density": density,
                "p0_margin": float(average_precision_score(y, np.concatenate(p0_m))),
                "p1c_margin": float(average_precision_score(y, np.concatenate(p1c_m))),
                "p0_obs": float(average_precision_score(y, np.concatenate(p0_obs))),
                "p1c_obs": float(average_precision_score(y, np.concatenate(p1c_obs))),
                "p1c_x0": float(average_precision_score(y, np.concatenate(p1c_x0))),
                "triv_nbr": float(average_precision_score(y, triv_nbr)),
                "triv_roll": float(average_precision_score(y, triv_roll)),
            })
            if idx % 100 == 0:
                print(f"[gpu{gpu_id}] {idx}/{len(items)}", flush=True)
    return rows


def agg(rows, pred=lambda r: True):
    sub = [r for r in rows if pred(r)]
    keys = ["p0_margin", "p1c_margin", "p0_obs", "p1c_obs", "p1c_x0", "triv_nbr", "triv_roll"]
    out = {"n": len(sub)}
    for k in keys:
        out[k] = float(np.mean([r[k] for r in sub]) * 100.0) if sub else None
    return out


def main():
    t0 = perf_counter()
    protocol = load_protocol()
    targets = [(g, str(p)) for g, p in real_targets(ROOT / protocol["real_data_dir"])]
    shards = [(0, targets[0::2]), (1, targets[1::2])]
    rows = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        for part in ex.map(_worker, shards):
            rows.extend(part)
    rows.sort(key=lambda r: (r["group"], r["series_id"]))

    ref_list = json.loads((OUT.parent / "layer2_norm_probe_20261202/ref_exploded31.json").read_text())
    ref_ids = {item["series_id"] for item in ref_list}

    groups = sorted({r["group"] for r in rows})
    by_group = {g: agg(rows, lambda r, gg=g: r["group"] == gg) for g in groups}
    keys = ["p0_margin", "p1c_margin", "p0_obs", "p1c_obs", "p1c_x0", "triv_nbr", "triv_roll"]
    grp_macro_11 = {k: float(np.mean([by_group[g][k] for g in groups])) for k in keys}
    grp_macro_10_nostock = {k: float(np.mean([by_group[g][k] for g in groups if g != "Stock"])) for k in keys}

    summary = {
        "elapsed_seconds": round(perf_counter() - t0, 2),
        "all694": agg(rows),
        "no_stock674": agg(rows, lambda r: r["group"] != "Stock"),
        "non_exp663": agg(rows, lambda r: r["series_id"] not in ref_ids),
        "exp31": agg(rows, lambda r: r["series_id"] in ref_ids),
        "group_macro_11": grp_macro_11,
        "group_macro_10_no_stock": grp_macro_10_nostock,
        "by_group": by_group,
        "by_ev_len_all": {
            "le_3": agg(rows, lambda r: r["mean_ev_len"] <= 3),
            "3_20": agg(rows, lambda r: 3 < r["mean_ev_len"] <= 20),
            "20_100": agg(rows, lambda r: 20 < r["mean_ev_len"] <= 100),
            "gt_100": agg(rows, lambda r: r["mean_ev_len"] > 100),
        },
        "by_ev_len_no_stock": {
            "le_3": agg(rows, lambda r: r["group"] != "Stock" and r["mean_ev_len"] <= 3),
            "3_20": agg(rows, lambda r: r["group"] != "Stock" and 3 < r["mean_ev_len"] <= 20),
            "20_100": agg(rows, lambda r: r["group"] != "Stock" and 20 < r["mean_ev_len"] <= 100),
            "gt_100": agg(rows, lambda r: r["group"] != "Stock" and r["mean_ev_len"] > 100),
        },
    }
    (OUT / "full700_recon_vs_nref_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (OUT / "full700_recon_vs_nref_rows.json").write_text(json.dumps(rows) + "\n", encoding="utf-8")
    print(f"DONE in {summary['elapsed_seconds']}s")
    for label in ("all694", "no_stock674", "non_exp663", "exp31"):
        s = summary[label]
        print(f"  {label:12s} (n={s['n']:3d}): P0_m={s['p0_margin']:5.2f} P1c_m={s['p1c_margin']:5.2f} | P0_obs={s['p0_obs']:5.2f} P1c_obs={s['p1c_obs']:5.2f} P1c_x0={s['p1c_x0']:5.2f} | nbr={s['triv_nbr']:5.2f} roll={s['triv_roll']:5.2f}")
    print("  11-grp macro:", {k: round(v, 2) for k, v in grp_macro_11.items()})
    print("  10-grp noStk:", {k: round(v, 2) for k, v in grp_macro_10_nostock.items()})
    print("\nBy Group:")
    for g, s in by_group.items():
        print(f"  {g:8s} (n={s['n']:3d}): P0_m={s['p0_margin']:5.2f} P1c_m={s['p1c_margin']:5.2f} | P0_obs={s['p0_obs']:5.2f} P1c_obs={s['p1c_obs']:5.2f} P1c_x0={s['p1c_x0']:5.2f} (x0-P0obs={s['p1c_x0']-s['p0_obs']:+6.2f}, x0-P1cobs={s['p1c_x0']-s['p1c_obs']:+6.2f}) | roll={s['triv_roll']:5.2f}")
    print("\nBy Duration (no Stock):")
    for k, s in summary["by_ev_len_no_stock"].items():
        print(f"  {k:8s} (n={s['n']:3d}): P0_m={s['p0_margin']:5.2f} P1c_m={s['p1c_margin']:5.2f} | P0_obs={s['p0_obs']:5.2f} P1c_obs={s['p1c_obs']:5.2f} P1c_x0={s['p1c_x0']:5.2f} (x0-P0obs={s['p1c_x0']-s['p0_obs']:+6.2f}) | roll={s['triv_roll']:5.2f}")


if __name__ == "__main__":
    main()
