from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BASE = Path("/diskA/YYD/TimeRCD/experiments/ablation_v9")
ROOT = BASE.parents[1]
sys.path[:0] = [str(BASE), str(ROOT)]

from src.data import PairedTimeSeriesDataset, collate_samples, load_indices, apply_input_mask
from src.models import build_model
from src.train import make_batch_inputs
from torch.utils.data import DataLoader

RUNS = {
    "P0": BASE / "runs/p0_official_stable_20261117_130401",
    "P1": BASE / "runs/p1_official_stable_20261117_130401",
    "P1-clean": BASE / "runs/p1_clean_official_stable_20261130_1610",
}
N_SERIES = 256
BATCH_SIZE = 16


def load_model(run: Path):
    config = json.loads((run / "config.json").read_text())
    model = build_model(config)
    state = torch.load(run / "checkpoints/best.pth", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state_dict"], strict=True)
    return model.eval(), config


def main():
    torch.set_num_threads(2)
    models = {tag: load_model(run) for tag, run in RUNS.items()}
    config = models["P0"][1]
    path = ROOT / config["data"]["path"]
    _, valid = load_indices(path, config["split"]["train_ratio"], config["split"]["seed"])
    dataset = PairedTimeSeriesDataset(path, valid[:N_SERIES])
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate_samples)

    records = {tag: [] for tag in RUNS}
    generator = torch.Generator().manual_seed(int(config["evaluation"]["validation_mask_seed"]))

    with torch.inference_mode():
        for batch in loader:
            mask = None
            x_input, encoder_mask, mask = make_batch_inputs(batch, config, generator)
            x0_input = apply_input_mask(batch["x0"], mask)
            anomaly_masked = mask & (batch["y"] > 0) & batch["valid"]
            for tag, (model, _) in models.items():
                out_x = model(x_input, encoder_mask)
                out_x0 = model(x0_input, encoder_mask)
                h_x, h_x0 = out_x["h"], out_x0["h"]
                margin_x = out_x["logits"][..., 1] - out_x["logits"][..., 0]
                margin_x0 = out_x0["logits"][..., 1] - out_x0["logits"][..., 0]
                for i in range(len(mask)):
                    sel = anomaly_masked[i]
                    if not sel.any():
                        continue
                    hx = h_x[i][sel].float()
                    h0 = h_x0[i][sel].float()
                    dist = torch.linalg.vector_norm(hx - h0, dim=-1)
                    cos = F.cosine_similarity(hx, h0, dim=-1)
                    point_contrast = margin_x[i][sel] - margin_x0[i][sel]
                    window_contrast = (margin_x[i].mean() - margin_x0[i].mean())
                    records[tag].append([
                        dist.mean().item(),
                        cos.mean().item(),
                        point_contrast.mean().item(),
                        window_contrast.item(),
                        int(sel.sum()),
                    ])

    result = {"series_with_masked_anomaly": N_SERIES, "batch_size": BATCH_SIZE, "models": {}, "paired_deltas": {}}
    arrays = {tag: np.asarray(rows, dtype=float) for tag, rows in records.items()}
    for tag, arr in arrays.items():
        result["models"][tag] = {
            "n_series": int(arr.shape[0]),
            "anomaly_normal_h_l2": float(arr[:, 0].mean()),
            "anomaly_normal_h_cosine": float(arr[:, 1].mean()),
            "anomaly_point_margin_contrast": float(arr[:, 2].mean()),
            "window_margin_contrast": float(arr[:, 3].mean()),
            "median_h_l2": float(np.median(arr[:, 0])),
            "median_point_margin_contrast": float(np.median(arr[:, 2])),
        }
    rng = np.random.default_rng(72)
    names = ["anomaly_normal_h_l2", "anomaly_normal_h_cosine", "anomaly_point_margin_contrast", "window_margin_contrast"]
    for tag in ("P1", "P1-clean"):
        delta = arrays[tag][:, :4] - arrays["P0"][:, :4]
        idx = rng.integers(len(delta), size=(2000, len(delta)))
        result["paired_deltas"][f"{tag}-P0"] = {
            name: {
                "mean": float(delta[:, j].mean()),
                "ci95": [float(x) for x in np.percentile(delta[idx, j].mean(axis=1), [2.5, 97.5])],
            }
            for j, name in enumerate(names)
        }
    out = BASE / "audits/layer2_norm_probe_20261202/p1_clean_representation_contrast_probe.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    rows_out = BASE / "audits/layer2_norm_probe_20261202/p1_clean_representation_contrast_probe_rows.json"
    rows_out.write_text(json.dumps({tag: arr.tolist() for tag, arr in arrays.items()}, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
