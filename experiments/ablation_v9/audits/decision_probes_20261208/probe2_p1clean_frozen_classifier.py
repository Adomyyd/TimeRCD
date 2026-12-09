#!/usr/bin/env python3
"""Paired frozen-backbone unmasked classifier probe: 400k P0 vs 400k P1-clean (incl. official UCR Recall_T)."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
ROOT = BASE.parents[1]
sys.path[:0] = [str(BASE), str(ROOT)]

from src.benchmark_eval import load_protocol, read_real_series, real_targets
from src.data import load_data, load_indices
from src.metric_worker import OfficialMetricWorker
from src.models import build_model
from utils.dataset import TimeRCDDataset
from utils.slidingWindows import find_length_rank

SEEDS = (127, 128, 129)
RUNS = {
    "p0": BASE / "runs/p0_official_stable_20261117_130401",
    "p1_clean": BASE / "runs/p1_clean_official_stable_20261130_1610",
}
TAGS = ("p0", "p1_clean")
PROTOCOL = load_protocol()


def load_models(device: torch.device):
    models, configs, epochs = {}, [], {}
    for tag in TAGS:
        run = RUNS[tag]
        cfg = json.loads((run / "config.json").read_text())
        model = build_model(cfg)
        payload = torch.load(run / "checkpoints/best.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model_state_dict"], strict=True)
        epochs[tag] = int(payload["epoch"])
        models[tag] = model.requires_grad_(False).eval().to(device)
        configs.append(cfg)
    assert all(configs[0][k] == configs[1][k] for k in ("split", "data"))
    return models, configs[0], epochs


def windows(values: np.ndarray, device: torch.device):
    arr = np.asarray(values, dtype=float).reshape(-1, 1)
    width = min(len(arr), int(PROTOCOL["window_size"]))
    ds = TimeRCDDataset(arr, width, stride=width, normalize=True)
    for i in range(len(ds)):
        x, valid = ds[i]
        yield i * width, x[None].to(device), valid[None].to(device), int(valid.sum())


def cache_train_features(models, data, ids, device: torch.device):
    rng = np.random.default_rng(112)
    feats = {tag: [] for tag in TAGS}
    labels = []
    for count, sid in enumerate(ids, 1):
        sample = data[sid]
        y = np.asarray(sample["labels"]).reshape(-1)
        picked = np.sort(rng.choice(len(y), min(128, len(y)), replace=False))
        labels.append(torch.tensor(y[picked], dtype=torch.float32))
        for offset, x, mask, n in windows(sample["time_series"], device):
            ix = picked[(picked >= offset) & (picked < offset + n)] - offset
            if len(ix):
                with torch.inference_mode():
                    for tag, model in models.items():
                        h = model.encoder(x, mask)[0, :, 0]
                        feats[tag].append(h[ix].cpu())
        if count % 512 == 0:
            print(f"[frozen_cls] cached {count}/{len(ids)}", flush=True)
    return {tag: torch.cat(parts) for tag, parts in feats.items()}, torch.cat(labels)


def train_probes(features, labels, device: torch.device):
    y = labels.to(device)
    probes = {}
    for tag in TAGS:
        x = features.pop(tag).to(device)
        mean, std = x.mean(0), x.std(0).clamp_min(1e-5)
        x.sub_(mean).div_(std)
        heads = {}
        for seed in SEEDS:
            torch.manual_seed(seed)
            head = nn.Sequential(nn.Linear(x.shape[1], 128), nn.GELU(), nn.Linear(128, 1)).to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=1e-5)
            rng = torch.Generator().manual_seed(seed + 1000)
            for _epoch in range(15):
                for batch in torch.randperm(len(y), generator=rng).split(1024):
                    idx = batch.to(device)
                    logits = head(x[idx]).flatten()
                    loss = nn.functional.binary_cross_entropy_with_logits(logits, y[idx])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            assert torch.isfinite(loss)
            heads[str(seed)] = head.eval().requires_grad_(False)
            print(f"[frozen_cls] trained {tag} seed={seed}", flush=True)
        probes[tag] = (mean, std, heads)
    return probes


@torch.inference_mode()
def score_series(models, probes, values: np.ndarray, device: torch.device):
    out = {}
    for _, x, mask, n in windows(values, device):
        for tag, model in models.items():
            h = model.encoder(x, mask)[0, :n, 0]
            orig_logits = model.anomaly_head(h)
            orig_margin = orig_logits[:, 1] - orig_logits[:, 0]
            mean, std, heads = probes[tag]
            z = (h - mean) / std
            out.setdefault((tag, "original"), []).append(orig_margin.cpu().numpy())
            for seed, head in heads.items():
                out.setdefault((tag, seed), []).append(head(z).flatten().cpu().numpy())
    return {k: np.concatenate(v).astype(np.float64) for k, v in out.items()}


def summarize_paired(rows: list[dict], subset_pred, ref_name: str):
    sub = [r for r in rows if subset_pred(r)]
    out = {"subset": ref_name, "seeds": {}}
    rng = np.random.default_rng(72)
    for seed in ("original", *map(str, SEEDS)):
        m0 = {r["series_id"]: r for r in sub if r["tag"] == "p0" and r["seed"] == seed}
        m1 = {r["series_id"]: r for r in sub if r["tag"] == "p1_clean" and r["seed"] == seed}
        sids = sorted(m0.keys())
        ap0, ap1, roc0, roc1 = [], [], [], []
        by_g0, by_g1 = defaultdict(list), defaultdict(list)
        gt50_0, gt50_1 = 0, 0
        for sid in sids:
            r0, r1 = m0[sid], m1[sid]
            if r0["norm_max"] is not None and r0["norm_max"] > 50.0:
                gt50_0 += 1
            if r1["norm_max"] is not None and r1["norm_max"] > 50.0:
                gt50_1 += 1
            if r0["auc_pr"] is not None and r1["auc_pr"] is not None:
                ap0.append(r0["auc_pr"])
                ap1.append(r1["auc_pr"])
                by_g0[r0["group"]].append(r0["auc_pr"])
                by_g1[r1["group"]].append(r1["auc_pr"])
            if r0["auc_roc"] is not None and r1["auc_roc"] is not None:
                roc0.append(r0["auc_roc"])
                roc1.append(r1["auc_roc"])
        ap0, ap1 = np.asarray(ap0) * 100.0, np.asarray(ap1) * 100.0
        roc0, roc1 = np.asarray(roc0) * 100.0, np.asarray(roc1) * 100.0
        d_ap = ap1 - ap0
        ci_ap = np.percentile(rng.choice(d_ap, (2000, len(d_ap)), replace=True).mean(1), [2.5, 97.5]).tolist()
        grp_ap0 = {g: float(np.mean(v) * 100.0) for g, v in sorted(by_g0.items())}
        grp_ap1 = {g: float(np.mean(v) * 100.0) for g, v in sorted(by_g1.items())}
        out["seeds"][seed] = {
            "n_total": len(sids),
            "n_ap": int(len(ap0)),
            "p0_series_ap": float(ap0.mean()),
            "p1c_series_ap": float(ap1.mean()),
            "delta_series_ap": float(d_ap.mean()),
            "delta_series_ap_ci95": ci_ap,
            "p0_group_ap": float(np.mean(list(grp_ap0.values()))),
            "p1c_group_ap": float(np.mean(list(grp_ap1.values()))),
            "delta_group_ap": float(np.mean(list(grp_ap1.values())) - np.mean(list(grp_ap0.values()))),
            "p0_series_roc": float(roc0.mean()),
            "p1c_series_roc": float(roc1.mean()),
            "delta_series_roc": float((roc1 - roc0).mean()),
            "p0_norm_max_gt50": gt50_0,
            "p1c_norm_max_gt50": gt50_1,
            "group_ap_p0": grp_ap0,
            "group_ap_p1c": grp_ap1,
        }
    return out


def main() -> None:
    t0 = perf_counter()
    torch.set_num_threads(2)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    models, cfg, epochs = load_models(device)
    data_path = ROOT / cfg["data"]["path"]
    print("[frozen_cls] loading dataset...", flush=True)
    data = load_data(data_path)
    train_ids, _valid = load_indices(data_path, cfg["split"]["train_ratio"], cfg["split"]["seed"])
    train_ids = train_ids[:2048]
    feats, y = cache_train_features(models, data, train_ids, device)
    probes = train_probes(feats, y, device)

    ref_list = json.loads((OUT.parent / "layer2_norm_probe_20261202/ref_exploded31.json").read_text())
    ref_ids = {item["series_id"] for item in ref_list}

    targets = real_targets(ROOT / PROTOCOL["real_data_dir"])
    rows = []
    ucr_cache = []
    for idx, (group, path) in enumerate(targets, 1):
        values, labels, _boundary, full_values = read_real_series(path)
        sliding_window = int(find_length_rank(full_values, rank=1)) if group == 'UCR' else 1
        y_arr = np.asarray(labels, dtype=int).reshape(-1)
        preds = score_series(models, probes, values, device)
        has_both = bool((y_arr == 1).any() and (y_arr == 0).any())
        for (tag, seed), margin in preds.items():
            ap = float(average_precision_score(y_arr, margin)) if has_both else None
            roc = float(roc_auc_score(y_arr, margin)) if has_both else None
            y0 = margin[y_arr == 0]
            rows.append({
                "series_id": path.stem,
                "group": group,
                "tag": tag,
                "seed": seed,
                "auc_pr": ap,
                "auc_roc": roc,
                "norm_max": float(y0.max()) if len(y0) else None,
            })
        if group == "UCR":
            ucr_cache.append((
                path.stem,
                y_arr,
                int(sliding_window),
                {
                    ("p0", "original"): preds[("p0", "original")],
                    ("p1_clean", "original"): preds[("p1_clean", "original")],
                    ("p0", "127"): preds[("p0", "127")],
                    ("p1_clean", "127"): preds[("p1_clean", "127")],
                },
            ))
        if idx % 100 == 0:
            print(f"[frozen_cls] scored real {idx}/{len(targets)}", flush=True)

    print(f"[frozen_cls] computing official UCR metrics (n={len(ucr_cache)})...", flush=True)
    ucr_official = {k: [] for k in (("p0", "original"), ("p1_clean", "original"), ("p0", "127"), ("p1_clean", "127"))}
    with OfficialMetricWorker(PROTOCOL) as worker:
        for i, (sid, y_arr, sw, score_map) in enumerate(ucr_cache, 1):
            for key, scores in score_map.items():
                m = worker.compute(scores, y_arr, sw)
                ucr_official[key].append({"series_id": sid, **m})
            if i % 50 == 0:
                print(f"[frozen_cls] UCR official {i}/{len(ucr_cache)}", flush=True)

    def _agg_ucr(items, pred):
        sub = [x for x in items if pred(x["series_id"])]
        keys = ["F1_T", "Precision_T", "Recall_T", "Standard-F1", "Standard-Recall", "VUS-PR", "AUC-PR", "AUC-ROC", "PA-F1", "Affiliation-F"]
        res = {"n": len(sub)}
        for k in keys:
            vals = [float(x[k]) for x in sub if k in x and np.isfinite(float(x[k]))]
            res[k] = float(np.mean(vals) * 100.0) if vals else None
        return res

    ucr_summary = {}
    for subset_label, pred in [("UCR_ALL228", lambda sid: True), ("UCR_NON_EXP213", lambda sid: sid not in ref_ids)]:
        ucr_summary[subset_label] = {}
        for seed in ("original", "127"):
            a0 = _agg_ucr(ucr_official[("p0", seed)], pred)
            a1 = _agg_ucr(ucr_official[("p1_clean", seed)], pred)
            delta = {k: (a1[k] - a0[k] if (a0[k] is not None and a1[k] is not None) else None)
                     for k in a0 if k != "n"}
            ucr_summary[subset_label][seed] = {"p0": a0, "p1_clean": a1, "delta": delta}

    summary = {
        "epochs": epochs,
        "elapsed_seconds": round(perf_counter() - t0, 2),
        "ALL700": summarize_paired(rows, lambda r: True, "ALL700"),
        "NON_EXP669": summarize_paired(rows, lambda r: r["series_id"] not in ref_ids, "NON_EXP669"),
        "EXP31": summarize_paired(rows, lambda r: r["series_id"] in ref_ids, "EXP31"),
        "UCR_ALL228": summarize_paired(rows, lambda r: r["group"] == "UCR", "UCR_ALL228"),
        "UCR_NON_EXP213": summarize_paired(rows, lambda r: r["group"] == "UCR" and r["series_id"] not in ref_ids, "UCR_NON_EXP213"),
        "ucr_official_metrics": ucr_summary,
    }
    (OUT / "frozen_classifier_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (OUT / "frozen_classifier_rows.json").write_text(json.dumps(rows) + "\n", encoding="utf-8")
    print("[frozen_cls] DONE elapsed=", summary["elapsed_seconds"], flush=True)
    for sub_name in ("ALL700", "NON_EXP669", "EXP31", "UCR_NON_EXP213"):
        for seed in ("original", "127", "128", "129"):
            s = summary[sub_name]["seeds"][seed]
            print(f"  {sub_name:14s} seed={seed:8s} AP: P0={s['p0_series_ap']:5.2f} P1c={s['p1c_series_ap']:5.2f} d={s['delta_series_ap']:+5.2f} "
                  f"grp_d={s['delta_group_ap']:+5.2f} gt50: {s['p0_norm_max_gt50']}->{s['p1c_norm_max_gt50']}")
    print("  UCR_NON_EXP213 official Recall_T / F1_T / VUS-PR:")
    for seed in ("original", "127"):
        d = ucr_summary["UCR_NON_EXP213"][seed]
        print(f"    seed={seed:8s} Recall_T: P0={d['p0']['Recall_T']:.2f} P1c={d['p1_clean']['Recall_T']:.2f} ({d['delta']['Recall_T']:+.2f}) | "
              f"F1_T: {d['p0']['F1_T']:.2f}->{d['p1_clean']['F1_T']:.2f} ({d['delta']['F1_T']:+.2f}) | "
              f"VUS-PR: {d['p0']['VUS-PR']:.2f}->{d['p1_clean']['VUS-PR']:.2f} ({d['delta']['VUS-PR']:+.2f})")


if __name__ == "__main__":
    main()
