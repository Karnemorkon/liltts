#!/usr/bin/env bash
set -uo pipefail
# Conservative training recipe v2 for 19 voices (Siren, Boyd + 17 new), paired HF replay, real focus & strengths.
# First run: bootstrap from training/acoustic/inference.pt (step reset to 0, all acoustic tensors kept)
#   + --new-voices-from donors. Subsequent chunks: --resume last.pt until STEPS reached or budget deadline near.
# Periodic backups in background every BACKUP_INTERVAL seconds AND after every chunk (local + Google Drive mount).
cd /content
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_XET=1
export HF_TOKEN="$(cat /root/.cache/huggingface/token 2>/dev/null || true)"
export HF_HUB_DISABLE_XET=1

RUN_DIR=/content/runs/holos4_v2
LOG_DIR=/content/logs
mkdir -p "$LOG_DIR"
# NOTE: do NOT create files inside $RUN_DIR before first liltts train (it refuses a non-empty --output).
STEPS="${STEPS:-35000}"
TIME_LIMIT="${TIME_LIMIT:-2700}"
BUDGET_HOURS="${BUDGET_HOURS:-8.0}"
BACKUP_INTERVAL="${BACKUP_INTERVAL:-1200}"
DRIVE_DIR="${DRIVE_DIR:-/content/drive/MyDrive/holos-rvc-backups}"
BUDGET_FILE=/content/budget.json

DONORS="Siren,Siren,Siren,Siren,Boyd,Boyd,Boyd,Siren,Boyd,Siren,Boyd,Siren,Siren,Siren,Boyd,Boyd,Boyd"

# Set budget deadline once (do not reset on resume of this script)
python3 - << PY
import json, time, pathlib
bf = pathlib.Path("$BUDGET_FILE")
hours = float("$BUDGET_HOURS")
if not bf.exists():
    bf.write_text(json.dumps({"deadline": time.time() + hours * 3600}))
print("[train] budget:", json.loads(bf.read_text()), flush=True)
PY

COMMON_ARGS=(
  --train /content/data_v2/annotations/train.jsonl
  --validation /content/data_v2/annotations/validation.jsonl
  --config /content/data_v2/config.json
  --styles /content/data_v2/styles.json
  --focus /content/data_v2/focus.json
  --strengths /content/data_v2/strengths.json
  --output "$RUN_DIR"
  --device cuda
  --frames-per-batch 4000 --batch-rows-limit 16
  --learning-rate 1.5e-4 --warmup-steps 1000 --rate-half-life 100000 --gradient-limit 10
  --adversarial-from 999999999
  --recorded-only-steps 1000 --recorded-fade-steps 3000 --recorded-share-final 0.2
  --validation-rows 32 --seed 42 --bf16 --lazy-checks --max-parameters 6000000
  --loss-weights '{"timing":1,"pause_presence":1,"pitch_contour":2,"pitch_variation":2,"voiced_flag":1,"loudness":1,"loudness_variation":2,"auxiliary_mel":2,"spectrum":2,"mel_bands":10}'
  --steps "$STEPS" --checkpoint-every 1000 --milestone-every 5000 --report-every 50
  --time-limit "$TIME_LIMIT"
  --budget-file "$BUDGET_FILE" --budget-margin 300
)

get_step() {
  python3 - "$RUN_DIR/last.pt" << 'PY'
import sys, pathlib, torch
p = pathlib.Path(sys.argv[1])
if p.exists():
    try:
        print(int(torch.load(str(p), map_location='cpu', weights_only=True)['step']))
        raise SystemExit(0)
    except Exception:
        pass
print(0)
PY
}

do_backup() {
  KEEP_LOCAL=3 KEEP_DRIVE=6 DRIVE_DIR="$DRIVE_DIR" bash /content/scripts/backup_artifacts.sh "$RUN_DIR" /content/backups >> /content/logs/backup.log 2>&1 || true
}

# background periodic backup loop (stops when STOP_FLAG exists)
STOP_FLAG=/content/.stop_backup_loop
rm -f "$STOP_FLAG"
(
  while [ ! -f "$STOP_FLAG" ]; do
    sleep "$BACKUP_INTERVAL"
    [ -f "$STOP_FLAG" ] && break
    if [ -f "$RUN_DIR/last.pt" ]; then
      echo "[bg-backup] $(date -Is) step $(get_step)" >> /content/logs/backup.log
      do_backup
    fi
  done
) &
BG_PID=$!
trap 'touch "$STOP_FLAG"; kill "$BG_PID" 2>/dev/null || true' EXIT

fail_count=0
chunk=0
while true; do
  cur_step="$(get_step)"
  budget_ok="$(python3 - "$BUDGET_FILE" << 'PY'
import json, sys, time
d = json.load(open(sys.argv[1]))['deadline']
print(1 if time.time() < d - 420 else 0)
PY
)"
  if [ "$cur_step" -ge "$STEPS" ]; then
    echo "[train] reached target steps ($cur_step >= $STEPS). Done."
    break
  fi
  if [ "$budget_ok" != "1" ]; then
    echo "[train] budget deadline reached (step $cur_step). Stopping cleanly."
    break
  fi

  chunk=$((chunk + 1))
  CHUNK_LOG="$LOG_DIR/train_chunk_$(printf '%03d' "$chunk").log"
  echo "=== [chunk $chunk] start at step $cur_step / $STEPS -> log $CHUNK_LOG ==="

  if [ -f "$RUN_DIR/last.pt" ]; then
    liltts train "${COMMON_ARGS[@]}" --resume "$RUN_DIR/last.pt" 2>&1 | tee "$CHUNK_LOG"
    rc=${PIPESTATUS[0]}
  else
    if [ ! -f /content/bootstrap_v2.pt ]; then
      python3 /content/scripts/build_bootstrap_v2.py \
        --inference /content/ckpt_src/inference.pt \
        --output /content/bootstrap_v2.pt
    fi
    liltts train "${COMMON_ARGS[@]}" \
      --start-from /content/bootstrap_v2.pt --other-data --new-voices-from "$DONORS" 2>&1 | tee "$CHUNK_LOG"
    rc=${PIPESTATUS[0]}
  fi

  echo "=== [chunk $chunk] exited rc=$rc, now at step $(get_step) ==="
  do_backup

  if [ "$rc" -ne 0 ]; then
    fail_count=$((fail_count + 1))
    if [ "$fail_count" -ge 3 ] || [ ! -f "$RUN_DIR/last.pt" ]; then
      echo "[train] too many consecutive failures ($fail_count) or no last.pt after failure; aborting."
      exit "$rc"
    fi
    echo "[train] failure $fail_count/3; sleeping 20s and resuming from last.pt"
    sleep 20
  else
    fail_count=0
  fi
done

touch "$STOP_FLAG"
kill "$BG_PID" 2>/dev/null || true
do_backup
echo "TRAIN_V2_SCRIPT_DONE step=$(get_step)"
