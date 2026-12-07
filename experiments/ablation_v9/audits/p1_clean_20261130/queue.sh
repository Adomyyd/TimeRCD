#!/usr/bin/env bash
set -euo pipefail
cd /diskA/YYD/TimeRCD
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072 MALLOC_MMAP_THRESHOLD_=131072
py="/home/omnisky/anaconda3/envs/time-rcd/bin/python"
v="experiments/ablation_v9"
a="$v/audits/p1_clean_20261130"
mmap_dir="experiments/original_400k/data/dataset_400000_samples_Nonelen_1.0ratio_univariate_attr_set.mmap_f32_i8"
run_id="p1_clean_official_stable_20261130_1610"
eval_id="p1_clean_official_stable_20261130_1610_eval_real700"
eval_rc_id="p1_clean_official_stable_20261130_1610_eval_real700_recon_cls"

on_exit() {
  rc=$?
  printf "%s exit=%s\n" "$(date -Is)" "$rc" >> "$a/queue.log"
  if [ "$rc" -ne 0 ] && [ -f "$v/runs/$run_id/status.json" ]; then
    "$py" - "$v/runs/$run_id/status.json" "$rc" <<'PY' || true
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
rc = int(sys.argv[2])
d = json.loads(p.read_text(encoding="utf-8"))
if d.get("status") == "running":
    d["status"] = "failed_or_killed"
    d["exit_code"] = rc
    p.write_text(json.dumps(d, indent=2) + "\n", encoding="utf-8")
PY
  fi
}
trap on_exit EXIT

printf "%s start run_id=%s\n" "$(date -Is)" "$run_id" >> "$a/queue.log"
if [ -d "$mmap_dir" ]; then
  printf "%s warmup_start dir=%s\n" "$(date -Is)" "$mmap_dir" >> "$a/queue.log"
  cat "$mmap_dir/offsets.npy" "$mmap_dir/x.npy" "$mmap_dir/x0.npy" "$mmap_dir/y.npy" > /dev/null
  printf "%s warmup_done\n" "$(date -Is)" >> "$a/queue.log"
fi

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
