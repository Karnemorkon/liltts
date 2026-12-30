#!/usr/bin/env bash
set -euo pipefail
# Steps 3-6 of prepare_v2_colab.sh (laughter plan/masters/OV -> data_v2 -> liltts prepare/annotate -> focus/strengths).
# Run AFTER prep_ov_main_v2.sh has completed successfully.
cd /content
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_XET=1
export HF_TOKEN="$(cat /root/.cache/huggingface/token 2>/dev/null || true)"

DRIVE_DIR="${DRIVE_DIR:-/content/drive/MyDrive/holos-rvc-backups}"
mkdir -p /content/logs /content/backups

echo "=== [3/6] Written laughter subset: plan -> liltts.pt masters -> OpenVoice convert ==="
python3 /content/scripts/build_laughter_plan.py \
  --metadata /content/hf_emotion/metadata.csv \
  --out /content/dataset_holos_v3/laughter_plan.jsonl \
  --n-total 24 --n-val 3 --n-test 3 --seed 17

python3 /content/scripts/gen_laughter_masters.py \
  --plan /content/dataset_holos_v3/laughter_plan.jsonl \
  --checkpoint /content/liltts.pt \
  --out-root /content/laugh_masters \
  --device cuda

python3 /content/scripts/ov_convert_v2.py \
  --openvoice-dir /content/OpenVoice \
  --plan /content/dataset_holos_v3/laughter_plan.jsonl \
  --masters-siren /content/laugh_masters/siren \
  --masters-boyd /content/laugh_masters/boyd \
  --voice-map /content/test/refs_final/voice_map.json \
  --refs-root /content/test/refs_final \
  --ckpt /content/OpenVoice/ckpt_v2/converter \
  --se-dir /content/holos_refs_v2/se \
  --out /content/ov_laugh_v2 \
  --report /content/ov_laugh_report_v2 \
  --tau 0.3

echo "=== [4/6] Build data_v2 manifests + styles.json (QC filter + balanced replay) ==="
python3 /content/scripts/build_liltts_data_v2.py \
  --plan /content/dataset_holos_v3/masters_plan.jsonl \
  --converted-root /content/ov_out_v2 \
  --extra "/content/dataset_holos_v3/laughter_plan.jsonl:/content/ov_laugh_v2" \
  --voice-map /content/test/refs_final/voice_map.json \
  --refs-root /content/test/refs_final \
  --config-src /content/test/refs_final/data_config.new.json \
  --qc-files "/content/ov_report_v2/qc_rows.jsonl,/content/ov_laugh_report_v2/qc_rows.jsonl" \
  --replay-meta /content/hf_emotion/metadata.csv \
  --replay-audio-root /content/hf_emotion \
  --replay-max-per-text 2 \
  --replay-extra-per-tag 30 \
  --out /content/data_v2

echo "=== [5/6] liltts prepare + annotate ==="
WORKERS="$(nproc)"
[ "$WORKERS" -gt 16 ] && WORKERS=16
for split in train validation test; do
  liltts prepare --inputs /content/data_v2/${split}.jsonl \
    --output /content/data_v2/features --split ${split} \
    --transcript-column text --voice-column voice_id \
    --config /content/data_v2/config.json --workers "$WORKERS" --resume
done

liltts annotate --features /content/data_v2/features --output /content/data_v2/annotations \
  --source-revision holos17-v2 \
  --config /content/data_v2/config.json --device cuda --splits train validation test --resume \
  --lowest-vowel-voicing 0 --longest-sound-frames 160 \
  --lowest-symbol-probability 0.42 --weak-sound-share-limit 0.32 \
  --slowest-sounds-per-second 3.0 --fastest-sounds-per-second 32

echo "=== [6/6] Real focus.json + strengths.json + SpeechDataset smoke test ==="
python3 /content/scripts/build_focus_labels.py \
  --annotations /content/data_v2/annotations --output /content/data_v2/focus.json

python3 /content/scripts/build_style_strengths.py --data /content/data_v2

python3 - << 'PY'
import json
from liltts.config import data_config
from liltts.dataset import SpeechDataset
cfg = data_config('/content/data_v2/config.json')
status = json.load(open('/content/data_v2/annotations/annotations.json'))
print('[smoke] annotations.json complete:', status.get('complete'), 'counts:', status.get('counts'), flush=True)
assert status.get('complete') is True, 'annotations.json complete != True'
total_marked = 0
for s in ('train', 'validation', 'test'):
    ds = SpeechDataset(
        f'/content/data_v2/annotations/{s}.jsonl', cfg,
        style_file='/content/data_v2/styles.json',
        strength_file='/content/data_v2/strengths.json',
        focus_file='/content/data_v2/focus.json',
        keep_in_memory=False,
    )
    ex = ds[0]
    for k in ('symbol_ids', 'stress_ids', 'voice_id', 'waveform', 'mel_frames', 'style_id', 'strength_of_style', 'focus_marks'):
        assert k in ex, f'missing key {k} in {s} example: {list(ex)}'
    marked = sum(1 for m in ds.focus if any(m))
    total_marked += marked
    print(f'[smoke] {s}: rows={len(ds)} focus_marked_rows={marked} styles_nonzero={sum(1 for x in ds.style_ids if x)} strengths={len(ds.strengths)}', flush=True)
assert total_marked > 0, 'focus.json produced zero marked rows across all splits'
print('DATA_V2_READY')
PY

# Archive metadata + annotations manifests + features summary locally (compact, high value for resume/backup)
mkdir -p /content/backups/meta
tar --ignore-failed-read -C /content -czf /content/backups/meta/data_v2_meta.tar.gz.tmp \
  data_v2/config.json data_v2/styles.json data_v2/focus.json \
  data_v2/strengths.json data_v2/strengths-summary.json \
  data_v2/manifest.json data_v2/train.jsonl data_v2/validation.jsonl data_v2/test.jsonl \
  data_v2/annotations/annotations.json data_v2/annotations/phonemes.jsonl \
  data_v2/annotations/train.jsonl data_v2/annotations/validation.jsonl data_v2/annotations/test.jsonl \
  dataset_holos_v3/masters_plan.jsonl dataset_holos_v3/laughter_plan.jsonl || true
mv /content/backups/meta/data_v2_meta.tar.gz.tmp /content/backups/meta/data_v2_meta.tar.gz

if [ -d /content/drive/MyDrive ]; then
  DDIR="$DRIVE_DIR/data_v2_meta"
  mkdir -p "$DDIR"
  cp /content/backups/meta/data_v2_meta.tar.gz "$DDIR/data_v2_meta.tar.gz.tmp" && \
    mv "$DDIR/data_v2_meta.tar.gz.tmp" "$DDIR/data_v2_meta.tar.gz"
fi
ls -la /content/data_v2 /content/data_v2/annotations
echo "PREP_LAUGH_AND_DATA_DONE"
