#!/usr/bin/env bash
# Відновлення генератора liltts v2 на НОВІЙ Colab GPU VM (наприклад, після 24-годинного ліміту).
#
# Перед запуском потрібно:
#   1) створити нову T4-сесію (`colab new -s <session> --gpu T4`),
#   2) змонтувати Drive (`colab drivemount -s <session> < /dev/null`, неінтерактивно),
#   3) завантажити на VM /content/bootstrap_code_and_env.tar.gz (і опційно
#      /content/bootstrap_resume/resume.pt — найсвіжіший збережений resume.pt).
#
# Скрипт ідемпотентний: безпечно запускати повторно. Математика/гіперпараметри навчання
# не змінюються — train_generator_v2.sh продовжує GAN із --resume $GAN_DIR/resume.pt,
# після 15000 кроків автоматично виконує кроки 4–5 в /content/generator_v2/export_gen.
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1

DRIVE_BOOTSTRAP="/content/drive/MyDrive/holos-rvc-backups/generator_v2/bootstrap"
DRIVE_RESUME="/content/drive/MyDrive/holos-rvc-backups/generator_v2/gan_resume/resume.pt"
CODE_TAR="/content/bootstrap_code_and_env.tar.gz"
EXPECTED_FRONTEND="329a4ba0f66126f2f670b11c5da1e8a9d40589bb47d7dff99c4b2b51d43ab8f9"

mkdir -p /content/logs /content/backups /content/generator_v2/gan /content/bootstrap_resume
cd /content

echo "=== [bootstrap] $(date -u -Is): starting on new VM ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA is not available on this VM!"
print("[bootstrap] torch:", torch.__version__, "GPU:", torch.cuda.get_device_name(0))
PY

# 1. Розпакувати код/ваги/pure-python залежності, якщо ще не розпаковані (або оновити).
if [ -s "$CODE_TAR" ]; then
  echo "[bootstrap] extracting $CODE_TAR -> /content"
  tar -xzf "$CODE_TAR" -C /content
fi

for f in /content/bundle/liltts_pkg.tar.gz /content/scripts/train_generator_v2.sh \
         /content/scripts/patch_finetune_generator_resume.py \
         /content/generator_v2/acoustic_load.pt /content/generator_v2/head/head.pt \
         /content/generator_v2/flow/flow.pt /content/pydeps_site/vocos/__init__.py; do
  if [ ! -s "$f" ]; then
    echo "ERROR: missing required bootstrap file: $f (and $CODE_TAR not available)" >&2
    exit 1
  fi
done

# 2. Встановити liltts у site-packages + CLI-обгортку (як setup_colab_v2.sh).
SITE="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "[bootstrap] installing liltts into $SITE"
rm -rf "$SITE/liltts" "$SITE"/liltts-*.dist-info
tar -C "$SITE" -xzf /content/bundle/liltts_pkg.tar.gz
cat > /usr/local/bin/liltts <<'EOF_LILTTS'
#!/usr/bin/env python3
import sys
from liltts.cli import main
if __name__ == '__main__':
    sys.exit(main())
EOF_LILTTS
chmod +x /usr/local/bin/liltts

# 3. Чисті pure-python пакети (vocos 0.1.0, encodec 0.1.1, einops) з бандла — байт-у-байт ті самі,
#    що й на вихідній VM, без залежностей і без зміни torch.
for item in vocos vocos-0.1.0.dist-info encodec encodec-0.1.1.dist-info einops einops-0.8.2.dist-info; do
  if [ -e "/content/pydeps_site/$item" ]; then
    rm -rf "${SITE:?}/$item"
    cp -a "/content/pydeps_site/$item" "$SITE/$item"
  fi
done

# 4. Python pip-залежності (без stanza! лексичний словник ukrainian-word-stress==2.1.0 --no-deps).
python3 - <<'PY'
import importlib.metadata as md, importlib.util, subprocess, sys

def has(mod):
    return importlib.util.find_spec(mod) is not None

regular = []
for mod, pkg in [
    ("num2words", "num2words"),
    ("soundfile", "soundfile"),
    ("soxr", "soxr"),
    ("librosa", "librosa==0.11.0"),
    ("marisa", "marisa-trie"),
    ("onnx", "onnx"),
    ("onnxruntime", "onnxruntime"),
    ("scipy", "scipy"),
]:
    if not has(mod):
        regular.append(pkg)
try:
    if md.version("librosa") != "0.11.0" and "librosa==0.11.0" not in regular:
        regular.append("librosa==0.11.0")
except Exception:
    if "librosa==0.11.0" not in regular:
        regular.append("librosa==0.11.0")

if regular:
    print("[bootstrap] pip install:", regular, flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-input", "--no-cache-dir"] + regular, check=True)

try:
    if md.version("ukrainian-word-stress") != "2.1.0":
        raise ValueError("wrong version")
    import ukrainian_word_stress  # noqa: F401
except Exception:
    print("[bootstrap] installing ukrainian-word-stress==2.1.0 (--no-deps, no stanza)", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-input", "--no-cache-dir",
                    "--force-reinstall", "--no-deps", "ukrainian-word-stress==2.1.0"], check=True)

import importlib
if importlib.util.find_spec("stanza") is not None:
    print("[bootstrap] WARNING: stanza module present; checking frontend fingerprint anyway", flush=True)
PY

python3 - <<PY
import warnings
warnings.filterwarnings("ignore")
from liltts.text import frontend_fingerprint
from liltts.ukrainian import stress_text
fp = frontend_fingerprint()
print("[bootstrap] frontend_fingerprint:", fp)
print("[bootstrap] stress check:", stress_text("Ну все, з мене годі."))
assert fp == "$EXPECTED_FRONTEND", f"frontend fingerprint mismatch: {fp} != $EXPECTED_FRONTEND"
PY

# 5. Запустити ідемпотентні латки на finetune_generator.py (на випадок чистої копії з архіву).
python3 /content/scripts/patch_finetune_generator_resume.py /content/scripts/finetune_generator.py
python3 -m py_compile /content/scripts/finetune_generator.py /content/scripts/attach_generator.py
bash -n /content/scripts/train_generator_v2.sh

# 6. Відновити data_v2 (3.8 ГБ) із Google Drive, якщо локальної копії ще немає.
DATA_OK_FILE=/content/data_v2/annotations/annotations.json
NEED_DATA=0
if [ ! -s "$DATA_OK_FILE" ] || [ ! -d /content/data_v2/features ] || [ ! -s /content/data_v2/features/features.json ]; then
  NEED_DATA=1
fi
if [ "$NEED_DATA" -eq 0 ]; then
  # Додаткова перевірка: чи існують feature-файли за їхніми реальними відносними шляхами (row['path']).
  if ! python3 - <<'PY'
import json, pathlib
meta = json.load(open("/content/data_v2/annotations/annotations.json"))
root = pathlib.Path(meta["acoustic_root"])
assert root.is_dir(), f"acoustic_root missing: {root}"
rows = [json.loads(line) for line in open("/content/data_v2/annotations/train.jsonl", encoding="utf-8") if line.strip()][:20]
for r in rows:
    p = root / r["path"]
    assert p.is_file() and p.stat().st_size > 0, f"feature file missing: {p}"
print("[bootstrap] sample feature files verified OK, e.g.:", root / rows[0]["path"])
PY
  then
    NEED_DATA=1
  fi
fi

if [ "$NEED_DATA" -eq 1 ]; then
  SRC_TAR="$DRIVE_BOOTSTRAP/data_v2_full.tar.gz"
  SRC_SHA="$DRIVE_BOOTSTRAP/data_v2_full.tar.gz.sha256"
  if [ ! -s "$SRC_TAR" ]; then
    echo "ERROR: Drive bootstrap archive missing: $SRC_TAR (is Drive mounted?)" >&2
    ls -la /content/drive /content/drive/MyDrive 2>&1 || true
    exit 1
  fi
  echo "[bootstrap] verifying SHA-256 of $SRC_TAR ..."
  if [ -s "$SRC_SHA" ]; then
    (cd "$DRIVE_BOOTSTRAP" && sha256sum -c data_v2_full.tar.gz.sha256)
  else
    echo "[bootstrap] WARN: $SRC_SHA missing; skipping sha256 check"
  fi
  echo "[bootstrap] extracting data_v2_full.tar.gz -> /content (this takes ~1-2 min) ..."
  rm -rf /content/data_v2
  tar -xzf "$SRC_TAR" -C /content
  test -s "$DATA_OK_FILE"
fi

# Перевірка, що SpeechDataset реально вантажить маніфест і хоча б один приклад із фічами.
python3 - <<'PY'
import sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from liltts.checkpoint import load_checkpoint
from liltts.dataset import SpeechDataset

model = load_checkpoint(Path("/content/generator_v2/acoustic_load.pt"), "cpu")
c = model.config
data = Path("/content/data_v2")
there = lambda name: data / name if (data / name).exists() else None
opts = dict(force_vowel_voicing=True, style_file=there("styles.json"), focus_file=there("focus.json"), strength_file=there("strengths.json"))
ds = SpeechDataset(data / "annotations" / "train.jsonl", c, keep_in_memory=False, **opts)
item = ds[0]
print(f"[bootstrap] SpeechDataset OK: {len(ds)} train rows, first item waveform shape={tuple(item['waveform'].shape)}")
PY

# 7. Вибрати НАЙСВІЖІШИЙ resume.pt (за збереженим у ньому step) із Drive і локального завантаження.
python3 - <<'PY'
import os, pathlib, shutil, torch

allow_scratch = os.environ.get("ALLOW_GAN_FROM_SCRATCH", "0") == "1"
cands = [
    pathlib.Path("/content/drive/MyDrive/holos-rvc-backups/generator_v2/gan_resume/resume.pt"),
    pathlib.Path("/content/bootstrap_resume/resume.pt"),
    pathlib.Path("/content/backups/gan_resume/resume.pt"),
]
best = None
for p in cands:
    try:
        if not p.is_file() or p.stat().st_size < 1_000_000:
            continue
        d = torch.load(p, map_location="cpu", weights_only=True)
        step = int(d["step"])
        assert "vocoder" in d and "optimizer" in d and "critic_optimizer" in d
        del d
        print(f"[resume] candidate {p}: step={step}", flush=True)
        if best is None or step > best[0]:
            best = (step, p)
    except Exception as exc:
        print(f"[resume] skip unreadable candidate {p}: {exc}", flush=True)

dst = pathlib.Path("/content/generator_v2/gan/resume.pt")
if best is not None:
    step, src = best
    tmp = dst.with_name(f".resume.pt.bootstrap.{os.getpid()}.tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    bdir = pathlib.Path("/content/backups/gan_resume")
    bdir.mkdir(parents=True, exist_ok=True)
    tmp_link = bdir / f".resume.pt.{os.getpid()}.tmp"
    if tmp_link.exists():
        tmp_link.unlink()
    os.link(dst, tmp_link)
    os.replace(tmp_link, bdir / "resume.pt")
    print(f"[resume] installed resume.pt at step={step} (from {src})", flush=True)
elif allow_scratch:
    if dst.exists():
        dst.unlink()
    print("[resume] ALLOW_GAN_FROM_SCRATCH=1 -> starting GAN intentionally from step 1 (no prior resume.pt)", flush=True)
else:
    raise SystemExit("ERROR: no valid resume.pt candidate found; refusing silent start from step 1 (set ALLOW_GAN_FROM_SCRATCH=1 to override)")
PY

# 7b. Заповнити локальний /content/backups нової VM копіями bootstrap-архівів (3 місце бекапів на Colab).
if [ ! -s /content/backups/bootstrap_code_and_env.tar.gz ] && [ -s "$CODE_TAR" ]; then
  cp "$CODE_TAR" /content/backups/bootstrap_code_and_env.tar.gz.tmp && mv -f /content/backups/bootstrap_code_and_env.tar.gz.tmp /content/backups/bootstrap_code_and_env.tar.gz
  cp /content/backups/bootstrap_code_and_env.tar.gz.sha256 /content/backups/ 2>/dev/null || true
fi
if [ -s "$DRIVE_BOOTSTRAP/data_v2_full.tar.gz" ] && [ ! -s /content/backups/data_v2_full.tar.gz ]; then
  echo "[bootstrap] mirroring data_v2_full.tar.gz to local /content/backups on this VM ..."
  cp "$DRIVE_BOOTSTRAP/data_v2_full.tar.gz" /content/backups/data_v2_full.tar.gz.tmp && mv -f /content/backups/data_v2_full.tar.gz.tmp /content/backups/data_v2_full.tar.gz
  cp "$DRIVE_BOOTSTRAP/data_v2_full.tar.gz.sha256" /content/backups/data_v2_full.tar.gz.sha256.tmp 2>/dev/null && mv -f /content/backups/data_v2_full.tar.gz.sha256.tmp /content/backups/data_v2_full.tar.gz.sha256 || true
fi

# 8. Запустити пайплайн кроків 3–5 у фоні (якщо ще не запущений і не завершений).
if [ -f /content/generator_v2/export_gen/DONE ]; then
  echo "[bootstrap] export_gen/DONE already exists — training already finished!"
elif pgrep -f "finetune_generator.py" >/dev/null 2>&1; then
  echo "[bootstrap] finetune_generator.py is already running:"
  pgrep -af "finetune_generator.py"
else
  echo "[bootstrap] launching train_generator_v2.sh in background ..."
  cd /content/scripts
  nohup bash /content/scripts/train_generator_v2.sh > /content/logs/train_generator_v2.log 2>&1 < /dev/null &
  echo "[bootstrap] started wrapper PID $!"
fi

echo "=== [bootstrap] $(date -u -Is): BOOTSTRAP_OK ==="
