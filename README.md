# liltts — 19-voice Ukrainian emotional TTS (fork)

[![CI](https://github.com/Karnemorkon/liltts/actions/workflows/ci.yml/badge.svg)](https://github.com/Karnemorkon/liltts/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Karnemorkon/liltts?label=release)](https://github.com/Karnemorkon/liltts/releases)
[![License: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue)](LICENSE)
[![Weights: MIT](https://img.shields.io/badge/weights-MIT-green)](THIRD_PARTY_LICENSES.md)
[![Hugging Face Model](https://img.shields.io/badge/HF%20Model-19%20voices-yellow)](https://huggingface.co/Morkon/liltts-19-voices-emotional-tts)
[![WASM Demo](https://img.shields.io/badge/WASM%20Demo-live-orange)](https://huggingface.co/spaces/Morkon/liltts-19-voices-emotional-tts-static)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)

[Українська документація](README.uk.md) · [Changelog](CHANGELOG.md) · [Upstream liltts README](docs/README.upstream.md)

This is **[Karnemorkon/liltts](https://github.com/Karnemorkon/liltts)**, a fork of
[skypro1111/liltts](https://github.com/skypro1111/liltts) at commit
`d8733ce1f804728e520334f62e468b21a3ba8883`. The upstream core (`src/liltts/`, 29 files) is
**unchanged**; the fork adds the full reproducible recipe for a 19-voice Ukrainian emotional
model (recipe v2: Looped Transformer acoustics with `style_film` and `prosody_focus`,
`SmallFlowDecoder` + GAN-finetuned **Vocos `384x8`** vocoder, 24 kHz, ~16.82M parameters).

- **Trained weights:** [HF Model `Morkon/liltts-19-voices-emotional-tts`](https://huggingface.co/Morkon/liltts-19-voices-emotional-tts)
- **Browser demo (WASM, no server):** [HF Static Space](https://huggingface.co/spaces/Morkon/liltts-19-voices-emotional-tts-static)

Weights and datasets are hosted on Hugging Face and are **not** committed to this git repository.
See [README.uk.md](README.uk.md) for the full Ukrainian documentation (voice table, emotions,
installation, Python examples, ONNX/PyTorch/WASM feature matrix, checksums and attribution).

## What the fork adds

| Area | Files |
|---|---|
| Resumable GAN fine-tuning | `scripts/finetune_generator.py` (V3 patch inlined: bf16 autocast fix + `--resume`, `--resume-every`, `--resume-seconds`, atomic background `resume.pt`, hardlink + Drive mirror; math/LR/seed unchanged), `tools/patch_finetune_generator_resume.py` |
| 19-voice generator assembly | `scripts/attach_generator.py`, `scripts/two_voices/run_v2.sh` (unchanged author recipe) |
| Data & timbre transfer | `scripts/build_liltts_data_v2.py`, `scripts/ov_convert_v2.py`, `scripts/extract_ov_se_v2.py`, `scripts/gen_laughter_masters.py`, `scripts/build_laughter_plan.py` |
| Colab T4 pipeline | `scripts/train_generator_v2.sh`, `scripts/bootstrap_new_colab.sh`, `scripts/{setup,prepare,prep_ov_main,prep_laugh_and_data,train}_v2_colab.sh`, `scripts/finish_onnx_v2.sh`, `scripts/backup_artifacts.sh` |
| Inference & UI | `tts_engine.py`, `test_tts_web.py`, `tts_cli.py`, `verify_project.py`, `tools/gradio_app.py` |
| Static WASM demo | `web/index.html`, `web/worker.js`, `web/style.css`, `web/model/config.json` (19 voices, 12 emotion mixes) |
| Verification & attribution | `tools/smoke_export_gen.py`, `tests/test_fork_19voices.py`, `SHA256SUMS`, `THIRD_PARTY_LICENSES.md`, `NOTICE` |

## Voices (19, fixed order)

`Siren`, `Boyd`, `alt`, `mezzo_warm`, `mezzo_sharp`, `soprano_bright`, `bass_deep`,
`tenor_drama`, `tenor_bright`, `girl`, `boy`, `child_young`, `child_older`, `female_young`,
`female_mature`, `female_old`, `male_young`, `male_mature`, `male_old`.

`Siren` and `Boyd` come from `skypro1111/ukrainian_emotional_dataset` (**CC BY 4.0**) and the
base `liltts` weights (**MIT**). The 17 additional timbres were produced by **OpenVoice V2**
(**MIT**, `tau=0.3`, watermark disabled) timbre transfer from `tgt_se` vectors averaged over
30 reference clips onto emotional renders of `Siren`/`Boyd`; the timbre references were
prepared from [Mozilla Common Voice 27.0 — Ukrainian](https://commonvoice.mozilla.org/)
(**CC0-1.0**, 2026-09-11). Full provenance is in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

## Quick start

```bash
pip install "torch>=2.5" --index-url https://download.pytorch.org/whl/cpu
pip install --no-deps "git+https://github.com/Karnemorkon/liltts.git@main"
pip install numpy soundfile num2words "ukrainian-word-stress>=2.1" "onnxruntime>=1.17"
git lfs install && git clone https://huggingface.co/Morkon/liltts-19-voices-emotional-tts
cp liltts-19-voices-emotional-tts/{inference.pt,model.onnx,model.json,config.json,SHA256SUMS} .
sha256sum -c SHA256SUMS

python test_tts_web.py    # Gradio UI at http://0.0.0.0:7860
```

```python
import soundfile as sf
from tts_engine import TTSEngine, BACKEND_ONNX

engine = TTSEngine()
sr, audio = engine.synthesize(
    BACKEND_ONNX, "Привіт! Я так рада тебе бачити!",
    voice="mezzo_warm", style={"happy": 0.8, "excited": 0.3}, style_strength=1.2,
)
sf.write("hello.wav", audio, sr)
```

## Tests

```bash
python -m pytest -q                     # upstream suite + tests/test_fork_19voices.py
(cd web && node --test tests/*.test.js) # 19-voice browser frontend
python tools/check_js_frontend.py texts/ukrainian.txt
tools/smoke_export_gen.py --dir <folder with inference.pt and model.onnx>
```

## Known acoustic limitations

On some long or emotionally dense phrases, episodic amplitude modulation ("chorus") and an
English-like `/р/` (rolled/trilled `r`) can occur. This is a property of the current trained
weights, not of the frontend or deployment: the 116-symbol table and
`frontend_fingerprint=329a4ba0…` match between Python and JS, and ONNX and PyTorch produce
bit-identical output.

## Licence

The code of this fork remains under **Apache-2.0** (`LICENSE`, `NOTICE`), as upstream.
Trained weights are distributed separately under **MIT**; the Siren/Boyd recordings and
emotional prompts under **CC BY 4.0** (`skypro1111`), and the timbre references under
**CC0-1.0** (Mozilla Common Voice 27.0 UA). See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
