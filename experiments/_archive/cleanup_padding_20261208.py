from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/diskA/YYD/TimeRCD")
RUNS = ROOT / "experiments/ablation_v9/runs"
ARCHIVE = ROOT / "experiments/_archive"

TRAIN_RUNS = [
    "p0_official_dp_20261111_003608",
    "p0_ignore_dp_20261112_170107",
]
EVAL_RUNS = [
    "p0_official_dp_20261111_003608_eval_20261114_restart2_s200_r700",
    "p0_ignore_dp_20261112_170107_eval_20261114_restart2_s200_r700",
]
CHECKPOINTS = [
    RUNS / TRAIN_RUNS[0] / "checkpoints/best.pth",
    RUNS / TRAIN_RUNS[0] / "checkpoints/epoch_0038.pth",
    RUNS / TRAIN_RUNS[1] / "checkpoints/best.pth",
    RUNS / TRAIN_RUNS[1] / "checkpoints/epoch_0033.pth",
]
SCORE_DIRS = [RUNS / run_id / "scores" for run_id in EVAL_RUNS]
LEDGER_JSON = ARCHIVE / "cleanup_padding_20261208.json"
LEDGER_MD = ARCHIVE / "CLEANUP_PADDING_20261208.md"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path, category: str) -> dict:
    stat = path.stat()
    return {
        "path": str(path.relative_to(ROOT)),
        "category": category,
        "size_bytes": stat.st_size,
        "sha256": sha256(path),
    }


for run_id in TRAIN_RUNS + EVAL_RUNS:
    status_path = RUNS / run_id / "status.json"
    if not status_path.exists():
        raise RuntimeError(f"Missing status file: {status_path}")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("status") != "completed":
        raise RuntimeError(f"Run is not completed: {run_id} status={status.get('status')}")

for path in CHECKPOINTS:
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f"Expected a regular checkpoint file: {path}")
for path in SCORE_DIRS:
    if not path.is_dir() or path.is_symlink():
        raise RuntimeError(f"Expected a regular scores directory: {path}")

score_files = sorted(
    [path for directory in SCORE_DIRS for path in directory.rglob("*") if path.is_file()],
    key=lambda path: str(path),
)
if not score_files:
    raise RuntimeError("No score files found; refusing to record an empty cleanup")

records = [file_record(path, "checkpoint") for path in CHECKPOINTS]
records.extend(file_record(path, "score_npz") for path in score_files)
total_bytes = sum(item["size_bytes"] for item in records)

process_check = subprocess.run(
    ["ps", "-eo", "args"], capture_output=True, text=True, check=True
)
active_matches = [
    line for line in process_check.stdout.splitlines()
    if any(run_id in line for run_id in TRAIN_RUNS + EVAL_RUNS)
    and "cleanup_padding.py" not in line
]
if active_matches:
    raise RuntimeError(f"Active processes reference target runs: {active_matches}")

for path in CHECKPOINTS:
    path.unlink()
for directory in SCORE_DIRS:
    for path in sorted(directory.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        if path.is_file() or path.is_symlink():
            path.unlink()
        elif path.is_dir():
            path.rmdir()
    directory.rmdir()
for run_id in TRAIN_RUNS:
    checkpoint_dir = RUNS / run_id / "checkpoints"
    if checkpoint_dir.exists() and not any(checkpoint_dir.iterdir()):
        checkpoint_dir.rmdir()

ledger = {
    "schema_version": 1,
    "date": "2026-12-08",
    "purpose": "Retire historical P0 padding comparison weights and per-sequence score caches after consolidating the final conclusion in central documentation.",
    "conclusion": "No distinguishable effect of classification padding on final model quality in this single-seed comparison; the best-checkpoint gap is explained by plateau sampling and noise.",
    "deleted_file_count": len(records),
    "deleted_size_bytes": total_bytes,
    "deleted_size_mib": round(total_bytes / 1024**2, 2),
    "preserved": [
        "training and evaluation run metadata, status, config, manifests, logs, and metrics",
        "metrics/eval.json, metrics/per_series.csv, metrics/domain_summary.csv, and related metric tables",
        "registry entries and all central result documents",
        "stable P0/P1/P2 and P1-clean weights and evaluation artifacts",
    ],
    "files": records,
}
LEDGER_JSON.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

md = f"""# 2026-12-08 历史 padding 产物清理

在将 padding 最终结论补入根目录《实验记录》、`experiments/ablation_v9/RESULTS.md` 与稳定训练审计说明后，清理已结案的历史 P0 padding 对照中不再需要的权重和逐序列分数缓存。

## 清理范围

- 删除 `p0_official_dp_20261111_003608` 与 `p0_ignore_dp_20261112_170107` 的全部 4 份 checkpoint。
- 删除两组配对评测 run 的 `scores/*.npz`。
- 共删除 **{len(records)} 个文件**，合计 **{total_bytes / 1024**2:.2f} MiB**。

## 保留

- 两组训练与评测的 `config.json`、`status.json`、manifest、日志和 `metrics/`。
- `eval.json`、`per_series.csv`、`domain_summary.csv` 等全部结果表。
- registry 记录、稳定版 P0/P1/P2 与 P1-clean 的全部权重和评测产物。

逐文件大小与 SHA-256 见 [cleanup_padding_20261208.json](cleanup_padding_20261208.json)。历史数值仍可由保留的指标表复核；如需重新生成逐序列分数，可从原始数据与保留配置重跑评测。
"""
LEDGER_MD.write_text(md, encoding="utf-8")

print(json.dumps({
    "deleted_file_count": len(records),
    "deleted_size_bytes": total_bytes,
    "deleted_size_mib": round(total_bytes / 1024**2, 2),
    "ledger_json": str(LEDGER_JSON),
    "ledger_md": str(LEDGER_MD),
}, ensure_ascii=False))
