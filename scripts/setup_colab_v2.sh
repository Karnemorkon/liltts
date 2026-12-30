#!/usr/bin/env bash
set -euo pipefail
# Environment setup on a fresh Colab GPU VM (runs in /content).
# Expects /content/bundle/liltts_pkg.tar.gz uploaded beforehand (exact locally tested liltts source).
# Never replaces Colab's preinstalled CUDA torch / torchaudio.
cd /content
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_XET=1

mkdir -p /content/logs /content/bundle

# 1) Install exact locally-tested liltts package (pure python) into site-packages
SITE="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "[setup] installing liltts into $SITE"
rm -rf "$SITE/liltts" "$SITE/liltts-0.1.0.dist-info"
tar -C "$SITE" -xzf /content/bundle/liltts_pkg.tar.gz
cat > /usr/local/bin/liltts << 'EOF'
#!/usr/bin/env python3
import sys
from liltts.cli import main
if __name__ == '__main__':
    sys.exit(main())
EOF
chmod +x /usr/local/bin/liltts

# 2) Python dependencies (protect Colab's preinstalled CUDA torch / torchaudio)
python3 - << 'PY'
import importlib.util, subprocess, sys

def has(mod):
    return importlib.util.find_spec(mod) is not None

# regular deps (none of these pull torch)
regular = []
for mod, pkg in [
    ('num2words', 'num2words'),
    ('soundfile', 'soundfile'),
    ('soxr', 'soxr'),
    ('scipy', 'scipy'),
    ('pyarrow', 'pyarrow'),
    ('jiwer', 'jiwer'),
    ('faster_whisper', 'faster-whisper'),
    ('librosa', 'librosa==0.11.0'),
    ('marisa', 'marisa-trie'),
    ('transformers', 'transformers'),
    ('onnx', 'onnx'),
    ('onnxruntime', 'onnxruntime'),
    ('hyperpyyaml', 'hyperpyyaml'),
    ('joblib', 'joblib'),
]:
    if not has(mod):
        regular.append(pkg)
if regular:
    print('[setup] pip install:', regular, flush=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-input'] + regular, check=True)

# ukrainian-word-stress WITHOUT stanza (uses fast marisa dictionary + on_ambiguity='first', matching local env)
if not has('ukrainian_word_stress'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', 'ukrainian-word-stress==2.1.0'], check=True)

# speechbrain via --no-deps (keeps Colab's torch/torchaudio untouched)
if not has('speechbrain'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', 'speechbrain'], check=True)

import torch, liltts.cli
import liltts.trainer, liltts.network, liltts.alignment
print('[setup] torch:', torch.__version__, 'cuda:', torch.cuda.is_available(),
      'device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
print('[setup] liltts path:', liltts.cli.__file__)
import torchaudio.functional as TAF
print('[setup] torchaudio forced_align available:', hasattr(TAF, 'forced_align'))
import librosa, soundfile, num2words, transformers
print('[setup] librosa:', librosa.__version__, 'transformers:', transformers.__version__)
PY

# 3) Ukrainian stress dictionary check (marisa trie, no Stanza)
python3 -c "
import warnings
warnings.filterwarnings('ignore')
from liltts.ukrainian import stress_text
print('[setup] stress check:', stress_text('Ну все, з мене годі.'))
from liltts.text import frontend_fingerprint
print('[setup] frontend fingerprint:', frontend_fingerprint())
assert frontend_fingerprint() == '329a4ba0f66126f2f670b11c5da1e8a9d40589bb47d7dff99c4b2b51d43ab8f9'
"

# 4) OpenVoice repo + V2 converter checkpoint (pure-python import via sys.path; never pip-install its setup.py)
if [ ! -d /content/OpenVoice/openvoice ]; then
  git clone --depth 1 https://github.com/myshell-ai/OpenVoice.git /content/OpenVoice
fi
python3 - << 'PY'
import pathlib
from huggingface_hub import hf_hub_download
for fn in ('converter/config.json', 'converter/checkpoint.pth'):
    dest = pathlib.Path('/content/OpenVoice/ckpt_v2') / fn
    if not dest.exists():
        p = hf_hub_download(repo_id='myshell-ai/OpenVoiceV2', filename=fn, local_dir='/content/OpenVoice/ckpt_v2')
        print('[setup] downloaded', p)
PY
python3 -c "
import sys; sys.path.insert(0, '/content/OpenVoice')
from openvoice.models import SynthesizerTrn
from openvoice import utils
from openvoice.mel_processing import spectrogram_torch
print('[setup] OpenVoice SynthesizerTrn import OK')
"

# 5) Author models + wav2vec2 recogniser in default HF cache (local_files_only=True!) + HF replay dataset
python3 - << 'PY'
from huggingface_hub import hf_hub_download, snapshot_download
import os
# recogniser MUST be in default HF hub cache because liltts.recogniser uses local_files_only=True
print('[setup] downloading wav2vec2 recogniser to default HF cache...', flush=True)
snap = snapshot_download(repo_id='facebook/wav2vec2-lv-60-espeak-cv-ft')
print('[setup] recogniser snapshot:', snap, flush=True)
# liltts.pt into HF cache too (for load_checkpoint on Colab if needed)
hf_hub_download(repo_id='skypro1111/liltts', filename='liltts.pt')
PY
python3 - << 'PY'
from huggingface_hub import hf_hub_download, snapshot_download
import pathlib
for fn in ('liltts.pt', 'training/flow.pt', 'training/vocoder.pt'):
    p = hf_hub_download(repo_id='skypro1111/liltts', filename=fn, local_dir='/content')
    print('[setup] hf model file:', p, flush=True)
if not pathlib.Path('/content/hf_emotion/metadata.csv').exists():
    d = snapshot_download(repo_id='skypro1111/ukrainian_emotional_dataset', repo_type='dataset',
                          local_dir='/content/hf_emotion')
    print('[setup] hf dataset snapshot:', d, flush=True)
else:
    print('[setup] hf dataset already present', flush=True)
PY

df -h /content
echo "SETUP_V2_OK"
