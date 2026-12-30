#!/usr/bin/env bash
set -euo pipefail
cd /content
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_XET=1
export HF_TOKEN="$(cat /root/.cache/huggingface/token 2>/dev/null || true)"
RUN_DIR=/content/runs/holos4_v2
CKPT="${CKPT:-$RUN_DIR/last.pt}"
OUT_DIR="${OUT_DIR:-/content/export_v2}"
DRIVE_DIR="${DRIVE_DIR:-/content/drive/MyDrive/holos-rvc-backups}"
mkdir -p "$OUT_DIR"

FLOW_PT="/content/training/flow.pt"
VOC_PT="/content/training/vocoder.pt"
if [ ! -f "$FLOW_PT" ] || [ ! -f "$VOC_PT" ]; then
  python3 - << 'PY'
from huggingface_hub import hf_hub_download
for fn in ('training/flow.pt', 'training/vocoder.pt'):
    print(hf_hub_download(repo_id='skypro1111/liltts', filename=fn, local_dir='/content'))
PY
fi
echo "[finish] flow=$FLOW_PT vocoder=$VOC_PT"

# 1) acoustic inference container from CKPT (default last.pt; do NOT touch RUN_DIR/inference.pt)
echo "[finish] checkpoint=$CKPT"
liltts container --checkpoint "$CKPT" --output "$OUT_DIR/acoustic.pt"

# 2) attach SmallFlow + Vocos neural generator
python3 /content/scripts/attach_generator.py \
  --model "$OUT_DIR/acoustic.pt" \
  --flow "$FLOW_PT" \
  --vocoder "$VOC_PT" \
  --output "$OUT_DIR/inference.pt"

# 3) export ONNX on all 19 voices (Siren, Boyd + 17 new) -> model.onnx + model.json
liltts export-onnx --checkpoint "$OUT_DIR/inference.pt" --output "$OUT_DIR/model.onnx"
cp -f "$OUT_DIR/../data_v2/config.json" "$OUT_DIR/config.json" 2>/dev/null || true

ls -lh "$OUT_DIR"

if [ -d /content/drive/MyDrive ]; then
  mkdir -p "$DRIVE_DIR/exported_v2"
  for f in inference.pt model.onnx model.json acoustic.pt config.json; do
    [ -f "$OUT_DIR/$f" ] || continue
    cp "$OUT_DIR/$f" "$DRIVE_DIR/exported_v2/$f.tmp" && mv "$DRIVE_DIR/exported_v2/$f.tmp" "$DRIVE_DIR/exported_v2/$f"
  done
fi
DRIVE_DIR="$DRIVE_DIR" bash /content/scripts/backup_artifacts.sh "$RUN_DIR" /content/backups || true
echo "FINISH_ONNX_V2_DONE"
