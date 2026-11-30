#!/usr/bin/env bash
set -euo pipefail
cd /diskA/YYD/TimeRCD
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
py="/home/omnisky/anaconda3/envs/time-rcd/bin/python"
v="experiments/ablation_v9"
a="$v/audits/p1_clean_20261130"
run_id="p1_clean_official_stable_20261130_1034"
eval_id="p1_clean_official_stable_20261130_1034_eval_real700"
eval_rc_id="p1_clean_official_stable_20261130_1034_eval_real700_recon_cls"

trap 'rc=$?; printf "%s exit=%s\n" "$(date -Is)" "$rc" >> "$a/queue.log"' EXIT
printf "%s start run_id=%s\n" "$(date -Is)" "$run_id" >> "$a/queue.log"

"$py" "$v/run_experiment.py" \
  --config "/diskA/YYD/TimeRCD/$v/configs/p1_mask_x_normal_clean_official_stable.json" \
  --run-id "$run_id" \
  --parallel data_parallel \
  --gpu-ids 0 1 \
  --batch-size 32 \
  --mode train \
  --checkpoint-keep-last 2 2>&1 | tee "$a/${run_id}.stdout.log"

"$py" "$v/run_experiment.py" \
  --config "/diskA/YYD/TimeRCD/$v/runs/$run_id/config.json" \
  --checkpoint "/diskA/YYD/TimeRCD/$v/runs/$run_id/checkpoints/best.pth" \
  --mode eval \
  --eval-real-only \
  --parallel data_parallel \
  --gpu-ids 0 1 \
  --run-id "$eval_id" > "$a/${eval_id}.log" 2>&1

if "$py" -c "import json, pathlib; m = json.loads(pathlib.Path('$v/runs/$run_id/metrics/train.json').read_text()); raise SystemExit(0 if m.get('best_recon_cls_epoch', -1) >= 0 and m.get('best_recon_cls_epoch') != m.get('best_epoch') else 1)"; then
  "$py" "$v/run_experiment.py" \
    --config "/diskA/YYD/TimeRCD/$v/runs/$run_id/config.json" \
    --checkpoint "/diskA/YYD/TimeRCD/$v/runs/$run_id/checkpoints/best_recon_cls.pth" \
    --mode eval \
    --eval-real-only \
    --parallel data_parallel \
    --gpu-ids 0 1 \
    --run-id "$eval_rc_id" > "$a/${eval_rc_id}.log" 2>&1
fi
