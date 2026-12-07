#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-/home/omnisky/anaconda3/envs/time-rcd/bin/python}"
AUDIT_DIR="experiments/ablation_v9/audits/layer2_norm_probe_20261202"
LOG_FILE="$AUDIT_DIR/queue.log"
STAMP="${STAMP:-$(date +%Y%m%d_%H%M)}"
ARM0_ID="p1_clean_fast80k_baseline_${STAMP}"
ARM1_ID="p1_clean_fast80k_rmsnorm_${STAMP}"
MMAP_DIR="experiments/original_400k/data/dataset_400000_samples_Nonelen_1.0ratio_univariate_attr_set.mmap_f32_i8"
CURRENT_RUN_ID=""

export MALLOC_ARENA_MAX=2
export MALLOC_TRIM_THRESHOLD_=131072
export MALLOC_MMAP_THRESHOLD_=131072

log() {
    echo "$(date -Iseconds) $*" | tee -a "$LOG_FILE"
}

on_exit() {
    local code=$?
    if [ "$code" -ne 0 ]; then
        log "queue_aborted exit_code=$code current_run_id=${CURRENT_RUN_ID:-none}"
        if [ -n "$CURRENT_RUN_ID" ]; then
            "$PYTHON_BIN" - "$CURRENT_RUN_ID" "$code" <<'PY' || true
import json, sys
from datetime import datetime, timezone
from pathlib import Path
run_id, code = sys.argv[1], int(sys.argv[2])
st_p = Path("experiments/ablation_v9/runs") / run_id / "status.json"
if st_p.exists():
    d = json.loads(st_p.read_text(encoding="utf-8"))
    if d.get("status") == "running":
        d["status"] = "failed_or_killed"
        d["exit_code"] = code
        d["failed_utc"] = datetime.now(timezone.utc).isoformat()
        st_p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
PY
        fi
    fi
}
trap on_exit EXIT

log "queue_start stamp=$STAMP arm0=$ARM0_ID arm1=$ARM1_ID"
log "warmup_start dir=$MMAP_DIR"
cat "$MMAP_DIR"/*.npy > /dev/null
log "warmup_done"

run_arm() {
    local cfg="$1"
    local run_id="$2"
    CURRENT_RUN_ID="$run_id"
    log "train_start run_id=$run_id cfg=$cfg"
    "$PYTHON_BIN" experiments/ablation_v9/run_experiment.py \
        --config "$cfg" \
        --run-id "$run_id" \
        --mode train \
        --parallel data_parallel \
        --gpu-ids 0 1 \
        --checkpoint-keep-last 2 \
        > "$AUDIT_DIR/${run_id}.stdout.log" 2>&1
    log "train_done run_id=$run_id"
    CURRENT_RUN_ID=""

    log "probe_start run_id=$run_id"
    "$PYTHON_BIN" "$AUDIT_DIR/fast_probe_real700.py" \
        --run-dir "experiments/ablation_v9/runs/${run_id}" \
        --checkpoint checkpoints/best.pth \
        --device cuda:0 \
        --output "$AUDIT_DIR/${run_id}_probe_best.json" \
        > "$AUDIT_DIR/${run_id}_probe_best.log" 2>&1
    log "probe_done run_id=$run_id"
}

run_arm "experiments/ablation_v9/audits/layer2_norm_probe_20261202/p1_clean_fast80k_baseline.json" "$ARM0_ID"
run_arm "experiments/ablation_v9/audits/layer2_norm_probe_20261202/p1_clean_fast80k_rmsnorm.json" "$ARM1_ID"
log "all_done arm0=$ARM0_ID arm1=$ARM1_ID"
