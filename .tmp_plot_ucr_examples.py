from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path("/diskA/YYD/TimeRCD/experiments/ablation_v9")
RUNS = {
    "P0": BASE / "runs/p0_official_stable_20261117_130401_eval_real700_20261121",
    "P1-clean": BASE / "runs/p1_clean_official_stable_20261130_1610_eval_real700",
}
SERIES = [
    "428_UCR_id_126_Medical_tr_7487_1st_27862",
    "325_UCR_id_23_Medical_tr_3000_1st_6168",
    "309_UCR_id_7_Medical_tr_3000_1st_5948",
]

def load_metrics(run):
    out = {}
    with (run / "metrics/per_series.csv").open() as f:
        for row in csv.DictReader(f):
            if row["score_kind"] == "probability":
                out[row["series_id"]] = row
    return out

metrics = {tag: load_metrics(run) for tag, run in RUNS.items()}
fig, axes = plt.subplots(len(SERIES), 2, figsize=(15, 10), constrained_layout=True)

for r, sid in enumerate(SERIES):
    z0 = np.load(RUNS["P0"] / "scores" / f"real_{sid}.npz")
    z1 = np.load(RUNS["P1-clean"] / "scores" / f"real_{sid}.npz")
    values = z0["value"].reshape(-1)
    labels = z0["label"] > 0
    s0 = z0["anomaly_score"].astype(float)
    s1 = z1["anomaly_score"].astype(float)
    idx = np.flatnonzero(labels)
    start, end = int(idx[0]), int(idx[-1] + 1)
    lo, hi = max(0, start - 300), min(len(values), end + 300)
    x = np.arange(lo, hi)

    ax = axes[r, 0]
    ax.plot(x, values[lo:hi], color="#2563eb", linewidth=1.2)
    ax.axvspan(start, end - 1, color="#dc2626", alpha=0.18, label=f"anomaly [{start}, {end})")
    ax.set_title(f"{sid}\nraw series, event length={end-start}")
    ax.set_xlabel("test index")
    ax.set_ylabel("value")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.2)

    ax = axes[r, 1]
    ax.plot(x, s0[lo:hi], color="#111827", linewidth=1.2, label="P0")
    ax.plot(x, s1[lo:hi], color="#dc2626", linewidth=1.2, alpha=0.85, label="P1-clean")
    ax.axvspan(start, end - 1, color="#dc2626", alpha=0.12)
    m0, m1 = metrics["P0"][sid], metrics["P1-clean"][sid]
    ax.set_title(
        f"scores: F1-T {float(m0['F1_T']):.3f} -> {float(m1['F1_T']):.3f}, "
        f"Recall-T {float(m0['Recall_T']):.3f} -> {float(m1['Recall_T']):.3f}"
    )
    ax.set_xlabel("test index")
    ax.set_ylabel("anomaly probability")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.2)

out = Path("/diskA/YYD/TimeRCD/.tmp_ucr_examples.png")
fig.savefig(out, dpi=160)
print(out)
