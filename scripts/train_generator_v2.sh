#!/usr/bin/env bash
# Донавчання генератора liltts v2 (mel head → flow head → Vocos GAN → attach → ONNX)
# за рецептом автора skypro1111/liltts: scripts/two_voices/run_v2.sh.
#
# Призначено для запуску НА COLAB (CPU/GPU Colab VM, де є /content/data_v2 та /content/scripts).
# Особливості цього скрипта:
#   * Ідемпотентність: крок 1 пропускається, якщо $OUT/head/head.pt уже існує й валідний;
#     крок 2 пропускається, якщо $FLOW_PT має step >= FLOW_STEPS і small=True.
#     Якщо $FLOW_PT існує, але не закінчений — скрипт ЗУПИНЯЄТЬСЯ (щоб не стерти прогрес),
#     хіба що явно задано ALLOW_FLOW_RESTART=1.
#   * Крок 3 (Vocos GAN) використовує ПОПЕРЕДНЬО НАВЧЕНІ дискримінатори (--critics) і парний
#     генератор (--vocoder-init = vocoder-pretrained.pt, 1M кроків Vocos) — як у рецепті автора
#     run_v2.sh (VOCODER=runs/vocoder-384x8/vocoder-1000000.pt, CRITICS=runs/vocoder-384x8/last.pt).
#     Без --critics дискримінатори стартували б з випадкових ваг!
#     Фінальний training/vocoder.pt автора (15k кроків GAN) НЕ використовується як init —
#     автор ініціалізує GAN з базового 1M-крокового Vocos (vocoder-pretrained.pt).
#   * --voice і --tags у finetune_generator.py впливають ЛИШЕ на рендер прикладів WAV у clips-*
#     (навчальна вибірка бере ВСІ рядки data_v2/annotations/train.jsonl).
#   * Бекапи робляться на самому Colab у /content/backups/*.tar.gz (їх автоматично стягує
#     локальний демон colab_backup_sync.sh у backups_colab/) і на Google Drive (якщо змонтований).
#     Скрипт виконується всередині Colab і не звертається до локальної машини!
#   * Крок 4 пише в $EXPORT_DIR/inference.pt, крок 5 (`liltts export-onnx`) сам пише
#     $EXPORT_DIR/model.onnx І $EXPORT_DIR/model.json (НЕ config.json). Архітектурний
#     data_v2/config.json копіюється окремо як config.json для сумісності зі структурою експорту.
#
# Запуск на Colab (після завершення кроку 2):
#   nohup bash /content/scripts/train_generator_v2.sh > /content/logs/train_generator_v2.log 2>&1 &
# Або з власною текою виходу, щоб не зачіпати наявні теки:
#   EXPORT_DIR=/content/generator_v2/export_gen GAN_DIR=/content/generator_v2/gan \
#     nohup bash /content/scripts/train_generator_v2.sh > /content/logs/train_generator_v2.log 2>&1 &

set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_XET=1
if [ -f /root/.cache/huggingface/token ]; then
  export HF_TOKEN="$(cat /root/.cache/huggingface/token)"
fi

SCRIPTS=${SCRIPTS:-/content/scripts}
cd "$SCRIPTS"

CHECKPOINT=${CHECKPOINT:-/content/generator_v2/acoustic_load.pt}   # акустика (крок 35000, 19 голосів, source-filter)
DATA=${DATA:-/content/data_v2}
STRENGTHS=${STRENGTHS:-$DATA/strengths.json}
OUT=${OUT:-/content/generator_v2}
HEAD_PT=${HEAD_PT:-$OUT/head/head.pt}
FLOW_PT=${FLOW_PT:-$OUT/flow/flow.pt}
GAN_DIR=${GAN_DIR:-$OUT/gan}
EXPORT_DIR=${EXPORT_DIR:-$OUT/export_gen}

HEAD_STEPS=${HEAD_STEPS:-20000}
FLOW_STEPS=${FLOW_STEPS:-40000}
GAN_STEPS=${GAN_STEPS:-15000}

# Параметри кроку 3 за рецептом run_v2.sh автора (batch/max-batch/ckpt-every можна перевизначити зовні)
GAN_BATCH_FRAMES=${GAN_BATCH_FRAMES:-12000}
GAN_MAX_BATCH=${GAN_MAX_BATCH:-32}
GAN_EVAL_LIMIT=${GAN_EVAL_LIMIT:-200}
GAN_CKPT_EVERY=${GAN_CKPT_EVERY:-2500}   # каденція великих eval/clip-звітів автора
# Повноцінне збереження стану GAN (resume.pt) кожні 250 кроків або <= 300 с у фоновому потоку:
GAN_RESUME_EVERY=${GAN_RESUME_EVERY:-250}
GAN_RESUME_SECONDS=${GAN_RESUME_SECONDS:-300}
GAN_RESUME_BACKUP_DIR=${GAN_RESUME_BACKUP_DIR:-/content/backups/gan_resume}
GAN_RESUME_DRIVE_DIR=${GAN_RESUME_DRIVE_DIR:-/content/drive/MyDrive/holos-rvc-backups/generator_v2/gan_resume}

VOCODER_PRETRAINED=${VOCODER_PRETRAINED:-/content/training/vocoder-pretrained.pt}
VOCODER_CRITICS=${VOCODER_CRITICS:-/content/training/vocoder-critics.pt}
VOCODER_384=${VOCODER_384:-/content/training/vocoder.pt}   # потрібен як --vocoder 384x8 для train_mel_head.py

BACKUP_LOCAL=${BACKUP_LOCAL:-/content/backups}
DRIVE_BACKUP=${DRIVE_BACKUP:-/content/drive/MyDrive/holos-rvc-backups/generator_v2}

mkdir -p "$BACKUP_LOCAL/generator_snapshots" /content/logs
if [ -d /content/drive/MyDrive ]; then
  mkdir -p "$DRIVE_BACKUP"
fi

for f in "$CHECKPOINT" "$STRENGTHS"; do
  if [ ! -s "$f" ]; then
    echo "ERROR: required file missing or empty: $f" >&2
    exit 1
  fi
done

# Перевірка ваг Vocos (якщо їх немає на диску — завантажити з HF skypro1111/liltts у /content)
ensure_training_weights() {
  python3 - <<'PY'
import os, pathlib, torch
from huggingface_hub import hf_hub_download
need = {
    'training/vocoder.pt': '/content/training/vocoder.pt',
    'training/vocoder-pretrained.pt': '/content/training/vocoder-pretrained.pt',
    'training/vocoder-critics.pt': '/content/training/vocoder-critics.pt',
}
for repo_fn, dst in need.items():
    p = pathlib.Path(dst)
    if not p.is_file() or p.stat().st_size == 0:
        print(f'[weights] downloading {repo_fn} -> {dst}', flush=True)
        hf_hub_download(repo_id='skypro1111/liltts', filename=repo_fn, local_dir='/content')
    assert p.is_file() and p.stat().st_size > 0, f'missing {dst}'
    d = torch.load(p, map_location='cpu', weights_only=True)
    assert 'vocoder' in d, f'unexpected keys in {dst}: {list(d)[:5]}'
    if 'critics' in dst:
        assert 'periods' in d and 'resolutions' in d, f'missing discriminators in {dst}'
    print(f'[weights] OK {dst} ({p.stat().st_size:,} bytes)', flush=True)
PY
}
ensure_training_weights

# Атомарне копіювання файлів на Google Drive (через .tmp -> mv)
copy_drive_atomic() {
  local src="$1" dst_dir="$2"
  [ -d /content/drive/MyDrive ] || return 0
  mkdir -p "$dst_dir"
  local base
  base="$(basename "$src")"
  cp "$src" "$dst_dir/$base.tmp" && mv -f "$dst_dir/$base.tmp" "$dst_dir/$base"
}

# Знімок поточного стану чекпоінтів (з перевіркою читабельності torch.load, щоб не заархівувати недописаний файл)
snapshot_checkpoints() {
  local label="$1"
  local ts
  ts="$(date -u +%Y%m%dT%H%M%SZ)"
  local tmpdir
  tmpdir="$(mktemp -d /tmp/gen_snap_XXXXXX)"
  local copied=0
  for item in \
    "head/head.pt:$HEAD_PT" \
    "flow/flow.pt:$FLOW_PT" \
    "gan/vocoder.pt:$GAN_DIR/vocoder.pt" \
    "gan/last.pt:$GAN_DIR/last.pt"; do
    local rel="${item%%:*}" src="${item#*:}"
    if [ -s "$src" ]; then
      mkdir -p "$tmpdir/$(dirname "$rel")"
      cp "$src" "$tmpdir/$rel.tmp" 2>/dev/null && mv "$tmpdir/$rel.tmp" "$tmpdir/$rel" || continue
      copied=$((copied + 1))
    fi
  done
  if [ "$copied" -eq 0 ]; then
    rm -rf "$tmpdir"
    return 0
  fi
  # Валідуємо лише свіжі копії GAN, якщо вони є (head/flow уже перевірені раніше)
  if ! python3 - "$tmpdir" <<'PY'
import sys, pathlib, torch
root = pathlib.Path(sys.argv[1])
for p in sorted(root.rglob('*.pt')):
    try:
        d = torch.load(p, map_location='cpu', weights_only=True)
        assert isinstance(d, dict)
    except Exception as e:
        print(f'snapshot skip: unreadable {p}: {e}', flush=True)
        sys.exit(2)
sys.exit(0)
PY
  then
    rm -rf "$tmpdir"
    return 0
  fi
  echo "$ts label=$label" > "$tmpdir/SNAPSHOT_INFO.txt"
  local archive="$BACKUP_LOCAL/generator_snapshots/${label}-${ts}.tar.gz"
  tar -czf "$archive.tmp" -C "$tmpdir" . && mv -f "$archive.tmp" "$archive"
  rm -rf "$tmpdir"
  if [ -d /content/drive/MyDrive ]; then
    copy_drive_atomic "$archive" "$DRIVE_BACKUP/snapshots"
  fi
  # Прибираємо старі знімки: залишаємо останні 8 локально і на Drive
  ls -1t "$BACKUP_LOCAL/generator_snapshots/"*.tar.gz 2>/dev/null | tail -n +9 | xargs -r rm -f
  if [ -d "$DRIVE_BACKUP/snapshots" ]; then
    ls -1t "$DRIVE_BACKUP/snapshots/"*.tar.gz 2>/dev/null | tail -n +9 | xargs -r rm -f
  fi
  echo "[backup] snapshot ready: $archive ($copied files)"
}

echo "============================================================"
echo "  Донавчання генератора liltts v2 (усунення металевості/дзисцання)"
echo "  Чекпоінт акустики: $CHECKPOINT"
echo "  Дані:              $DATA"
echo "  Вихідна тека:      $OUT"
echo "  Експорт (кроки 4–5): $EXPORT_DIR"
echo "============================================================"

# ── КРОК 1: train_mel_head.py ───────────────────────────────
if python3 - "$HEAD_PT" <<'PY'
import sys, pathlib, torch
p = pathlib.Path(sys.argv[1])
if not p.is_file() or p.stat().st_size == 0:
    sys.exit(1)
try:
    d = torch.load(p, map_location='cpu', weights_only=True)
except Exception:
    sys.exit(1)
sys.exit(0 if isinstance(d, dict) and 'input_projection.weight' in d and len(d) > 10 else 1)
PY
then
  echo "=== КРОК 1/5: ПРОПУЩЕНО — валідний $HEAD_PT уже існує ==="
else
  echo "=== КРОК 1/5: train_mel_head.py (L1 мале-голова, $HEAD_STEPS кроків) ==="
  python3 -u "$SCRIPTS/train_mel_head.py" \
    "$CHECKPOINT" "$DATA" "$OUT/head" \
    --head 256x4 \
    --vocoder "$VOCODER_384" \
    --strengths "$STRENGTHS" \
    --head-prosody own \
    --batch-frames 18000 \
    --max-batch 64 \
    --eval-limit 200 \
    --bf16 --device cuda \
    --steps "$HEAD_STEPS" \
    --seed 42
  cp -f "$HEAD_PT" "$OUT/head/head-step-${HEAD_STEPS}.pt"
  snapshot_checkpoints "after_head"
fi
test -s "$HEAD_PT"

# ── КРОК 2: train_flow_head.py ──────────────────────────────
flow_done() {
  python3 - "$FLOW_PT" "$FLOW_STEPS" <<'PY'
import sys, pathlib, torch
p, want = pathlib.Path(sys.argv[1]), int(sys.argv[2])
if not p.is_file() or p.stat().st_size == 0:
    sys.exit(1)
try:
    d = torch.load(p, map_location='cpu', weights_only=True)
except Exception:
    sys.exit(1)
ok = isinstance(d, dict) and int(d.get('step', 0)) >= want and bool(d.get('small', True))
sys.exit(0 if ok else 1)
PY
}

if flow_done; then
  echo "=== КРОК 2/5: ПРОПУЩЕНО — $FLOW_PT уже має step >= $FLOW_STEPS (small=True) ==="
else
  if [ -f "$FLOW_PT" ] && [ "${ALLOW_FLOW_RESTART:-0}" != "1" ]; then
    echo "ERROR: $FLOW_PT існує, але не закінчений (step < $FLOW_STEPS)." >&2
    echo "train_flow_head.py НЕ має --resume. Щоб не втратити прогрес, скрипт зупинено." >&2
    echo "Дочекайтеся завершення кроку 2 або задайте ALLOW_FLOW_RESTART=1 для свідомого перезапуску з нуля." >&2
    exit 1
  fi
  echo "=== КРОК 2/5: train_flow_head.py (SmallFlowDecoder, $FLOW_STEPS кроків) ==="
  python3 -u "$SCRIPTS/train_flow_head.py" \
    "$CHECKPOINT" "$DATA" "$OUT/flow" \
    --mu "$HEAD_PT" --small \
    --head-prosody own --strengths "$STRENGTHS" \
    --steps "$FLOW_STEPS" --lr 3e-4 --bf16 --device cuda \
    --batch-frames 18000 --max-batch 64 --eval-limit 128 --seed 42
  snapshot_checkpoints "after_flow"
fi
flow_done
snapshot_checkpoints "flow_ready"

# ── КРОК 3: finetune_generator.py (Vocos GAN) ───────────────
gan_done() {
  python3 - "$GAN_DIR/vocoder.pt" "$GAN_STEPS" <<'PY'
import sys, pathlib, torch
p, want = pathlib.Path(sys.argv[1]), int(sys.argv[2])
if not p.is_file() or p.stat().st_size == 0:
    sys.exit(1)
try:
    d = torch.load(p, map_location='cpu', weights_only=True)
except Exception:
    sys.exit(1)
ok = isinstance(d, dict) and int(d.get('step', 0)) >= want and 'vocoder' in d
sys.exit(0 if ok else 1)
PY
}

SNAP_PID=""
stop_snapshotter() {
  if [ -n "$SNAP_PID" ] && kill -0 "$SNAP_PID" 2>/dev/null; then
    kill "$SNAP_PID" 2>/dev/null || true
    wait "$SNAP_PID" 2>/dev/null || true
  fi
  SNAP_PID=""
}
trap stop_snapshotter EXIT

# Ідемпотентна латка finetune_generator.py:
#  1) Vocos waveforms у fp32 (autocast off) — сумісність із torch.polar під torch 2.14;
#  2) --resume / --resume-every / --resume-seconds із фоновим записом повного стану GAN
#     (вокодер + дискримінатори + обидва AdamW + семплер + RNG + крок) на диск, жорсткими
#     лінками в /content/backups/gan_resume і копіями на Google Drive.
PATCHER="$SCRIPTS/patch_finetune_generator_resume.py"
if [ ! -f "$PATCHER" ]; then
  echo "ERROR: missing patcher script: $PATCHER" >&2
  exit 1
fi
python3 "$PATCHER" "$SCRIPTS/finetune_generator.py"

if gan_done; then
  echo "=== КРОК 3/5: ПРОПУЩЕНО — $GAN_DIR/vocoder.pt уже має step >= $GAN_STEPS ==="
else
  echo "=== КРОК 3/5: finetune_generator.py (Vocos $GAN_STEPS кроків, --mrd 0.5 --ssim 0 --gvar 0, pretrained critics) ==="
  mkdir -p "$GAN_DIR"
  # Фоновий знімок чекпоінтів GAN кожні 15 хв (з перевіркою цілісності torch.load)
  (
    while true; do
      sleep 900
      snapshot_checkpoints "gan_live" || true
    done
  ) &
  SNAP_PID=$!

  python3 -u "$SCRIPTS/finetune_generator.py" \
    "$CHECKPOINT" "$DATA" "$GAN_DIR" \
    --flow "$FLOW_PT" \
    --flow-steps 10 \
    --vocoder 384x8 \
    --vocoder-init "$VOCODER_PRETRAINED" \
    --critics "$VOCODER_CRITICS" \
    --strengths "$STRENGTHS" \
    --head-prosody own \
    --batch-frames "$GAN_BATCH_FRAMES" \
    --max-batch "$GAN_MAX_BATCH" \
    --eval-limit "$GAN_EVAL_LIMIT" \
    --mrd 0.5 \
    --ssim 0 \
    --gvar 0 \
    --lr 1e-4 \
    --steps "$GAN_STEPS" \
    --checkpoint-every "$GAN_CKPT_EVERY" \
    --resume "$GAN_DIR/resume.pt" \
    --resume-every "$GAN_RESUME_EVERY" \
    --resume-seconds "$GAN_RESUME_SECONDS" \
    --resume-backup-dir "$GAN_RESUME_BACKUP_DIR" \
    --resume-drive-dir "$GAN_RESUME_DRIVE_DIR" \
    --bf16 \
    --device cuda \
    --voice Siren \
    --tags "" angry whispers laughing \
    --seed 42

  stop_snapshotter
  cp -f "$GAN_DIR/vocoder.pt" "$GAN_DIR/vocoder-step-${GAN_STEPS}.pt"
  snapshot_checkpoints "after_gan"
fi
gan_done

# ── КРОК 4: attach_generator.py ─────────────────────────────
echo ""
echo "=== КРОК 4/5: attach_generator.py (збірка inference.pt) ==="
mkdir -p "$EXPORT_DIR"
python3 -u "$SCRIPTS/attach_generator.py" \
  --model "$CHECKPOINT" \
  --flow "$FLOW_PT" \
  --vocoder "$GAN_DIR/vocoder.pt" \
  --output "$EXPORT_DIR/inference.pt"
test -s "$EXPORT_DIR/inference.pt"

# ── КРОК 5: liltts export-onnx ──────────────────────────────
echo ""
echo "=== КРОК 5/5: liltts export-onnx (пише model.onnx і model.json) ==="
liltts export-onnx --checkpoint "$EXPORT_DIR/inference.pt" --output "$EXPORT_DIR/model.onnx"
test -s "$EXPORT_DIR/model.onnx"
test -s "$EXPORT_DIR/model.json"

# Архітектурний конфіг 19 голосів (data_v2/config.json) — для сумісності зі структурою попереднього експорту.
# Браузерний WASM-конфіг формується окремо з model.json (включно зі свіжим полем version для кеш-бастингу).
cp -f "$DATA/config.json" "$EXPORT_DIR/config.json"
if [ -f "$DATA/styles.json" ]; then
  cp -f "$DATA/styles.json" "$EXPORT_DIR/styles.json"
fi
if [ -f /content/THIRD_PARTY_LICENSES.md ]; then
  cp -f /content/THIRD_PARTY_LICENSES.md "$EXPORT_DIR/THIRD_PARTY_LICENSES.md"
fi

python3 - "$EXPORT_DIR" <<'PY'
import sys, json, pathlib, hashlib
out = pathlib.Path(sys.argv[1])
meta = json.loads((out / 'model.json').read_text(encoding='utf-8'))
assert len(meta['voices']) == 19, f"expected 19 voices, got {len(meta['voices'])}"
lines = []
for name in ('inference.pt', 'model.onnx', 'model.json', 'config.json'):
    p = out / name
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    lines.append(f"{h}  {name}")
(out / 'SHA256SUMS').write_text("\n".join(lines) + "\n", encoding='utf-8')
print('[export] model.json voices:', len(meta['voices']), 'styles:', len(meta.get('styles', [])))
PY

# Фінальний бекап експорту: локально на Colab (.tar.gz стягнеться демоном), на Drive і знімок чекпоінтів
TS="$(date -u +%Y%m%dT%H%M%SZ)"
FINAL_TAR="$BACKUP_LOCAL/generator_v2_export_${TS}.tar.gz"
tar -czf "$FINAL_TAR.tmp" -C "$EXPORT_DIR" \
  inference.pt model.onnx model.json config.json SHA256SUMS
mv -f "$FINAL_TAR.tmp" "$FINAL_TAR"
copy_drive_atomic "$FINAL_TAR" "$DRIVE_BACKUP/exported"
for f in inference.pt model.onnx model.json config.json SHA256SUMS; do
  copy_drive_atomic "$EXPORT_DIR/$f" "$DRIVE_BACKUP/exported_files"
done
snapshot_checkpoints "final"

touch "$EXPORT_DIR/DONE"
echo ""
echo "============================================================"
echo "  ГОТОВО — артефакти нового генератора у $EXPORT_DIR"
echo "  Архів бекапу: $FINAL_TAR"
echo "============================================================"
ls -lh "$EXPORT_DIR"
