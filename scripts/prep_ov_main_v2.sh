#!/usr/bin/env bash
set -euo pipefail
cd /content
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_XET=1
export HF_TOKEN="$(cat /root/.cache/huggingface/token 2>/dev/null || true)"
export HF_HUB_DISABLE_XET=1
mkdir -p /content/logs /content/backups

echo "=== [1/2] Extract OpenVoice SE (17 new voices x 30 clips + src_se) ==="
if [ ! -f /content/holos_refs_v2/se/alt.pth ] || [ ! -f /content/holos_refs_v2/se/src_se.pth ]; then
  python3 /content/scripts/extract_ov_se_v2.py \
    --openvoice-dir /content/OpenVoice \
    --refs /content/test/refs_final \
    --voice-map /content/test/refs_final/voice_map.json \
    --ckpt /content/OpenVoice/ckpt_v2/converter \
    --masters-siren /content/holos4/masters/siren \
    --masters-boyd /content/holos4/masters/boyd \
    --out-se /content/holos_refs_v2/se \
    --manifest-out /content/holos_refs_v2/manifest.json
fi

echo "=== [2/2] Main emotion OpenVoice conversion (195 x 17) + QC ==="
python3 /content/scripts/ov_convert_v2.py \
  --openvoice-dir /content/OpenVoice \
  --plan /content/dataset_holos_v3/masters_plan.jsonl \
  --masters-siren /content/holos4/masters/siren \
  --masters-boyd /content/holos4/masters/boyd \
  --voice-map /content/test/refs_final/voice_map.json \
  --refs-root /content/test/refs_final \
  --ckpt /content/OpenVoice/ckpt_v2/converter \
  --se-dir /content/holos_refs_v2/se \
  --out /content/ov_out_v2 \
  --report /content/ov_report_v2 \
  --tau 0.3

mkdir -p /content/backups/converted
tar -C /content -czf /content/backups/converted/ov_out_v2_main.tar.gz.tmp \
  ov_out_v2 ov_report_v2 holos_refs_v2/se dataset_holos_v3/masters_plan.jsonl
mv /content/backups/converted/ov_out_v2_main.tar.gz.tmp /content/backups/converted/ov_out_v2_main.tar.gz
echo "OV_MAIN_DONE"
