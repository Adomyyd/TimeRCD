#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1
PYTHON_BIN="/home/omnisky/anaconda3/envs/time-rcd/bin/python"
DIR="/diskA/YYD/TimeRCD/experiments/ablation_v9/audits/decision_probes_20261208"
LOG="$DIR/run_gpu1.log"

log() {
    echo "$(date -Iseconds) $*" | tee -a "$LOG"
}

cd /diskA/YYD/TimeRCD

log "gpu1_start CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
log "step2_start probe2_p1clean_frozen_classifier"
"$PYTHON_BIN" "$DIR/probe2_p1clean_frozen_classifier.py" > "$DIR/probe2_p1clean_frozen_classifier.log" 2>&1
log "step2_done probe2_p1clean_frozen_classifier"

log "step3_start probe3_p1clean_residual_readout"
"$PYTHON_BIN" "$DIR/probe3_p1clean_residual_readout.py" > "$DIR/probe3_p1clean_residual_readout.log" 2>&1
log "step3_done probe3_p1clean_residual_readout"

log "all_gpu1_probes_done"
