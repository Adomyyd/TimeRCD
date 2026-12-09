#!/usr/bin/env bash
set -euo pipefail

WAIT_PID="${1:-881094}"
PYTHON_BIN="/home/omnisky/anaconda3/envs/time-rcd/bin/python"
DIR="/diskA/YYD/TimeRCD/experiments/ablation_v9/audits/decision_probes_20261208"
LOG="$DIR/relay.log"

log() {
    echo "$(date -Iseconds) $*" | tee -a "$LOG"
}

log "relay_armed wait_pid=$WAIT_PID"
while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 30
done
log "arm4_exited wait_pid=$WAIT_PID; waiting 10s for GPU release"
sleep 10

cd /diskA/YYD/TimeRCD

log "step1_start probe1_official_uni"
"$PYTHON_BIN" "$DIR/probe1_official_uni.py" > "$DIR/probe1_official_uni.log" 2>&1
log "step1_done probe1_official_uni"

log "step2_start probe2_p1clean_frozen_classifier"
"$PYTHON_BIN" "$DIR/probe2_p1clean_frozen_classifier.py" > "$DIR/probe2_p1clean_frozen_classifier.log" 2>&1
log "step2_done probe2_p1clean_frozen_classifier"

log "step3_start probe3_p1clean_residual_readout"
"$PYTHON_BIN" "$DIR/probe3_p1clean_residual_readout.py" > "$DIR/probe3_p1clean_residual_readout.log" 2>&1
log "step3_done probe3_p1clean_residual_readout"

log "relay_all_done"
