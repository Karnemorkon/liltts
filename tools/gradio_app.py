#!/usr/bin/env python3
"""Hugging Face Space (Gradio): 19-голосний емоційний TTS на базі liltts.

Тонка обгортка над робочим інтерфейсом `test_tts_web.build_interface()` (як на локальному сервері).
Уся логіка синтезу — у `tts_engine.py` (ONNX `model.onnx` і PyTorch `inference.pt`).
Примітка: файл залишається як робочий Gradio-варіант; безкоштовний план HF зараз не дає
створити новий Gradio Space (квота 402), тому основне хмарне демо — статичний WASM Space.
"""

import os
from pathlib import Path

SPACE_DIR = Path(__file__).resolve().parent

# Виставляємо шляхи ДО імпорту test_tts_web (він створює глобальний engine = TTSEngine()).
def _first_existing(*cands):
    for c in cands:
        if Path(c).is_file():
            return str(c)
    return str(cands[0])

os.environ.setdefault("LILTTS_CKPT", _first_existing(SPACE_DIR / "inference.pt", SPACE_DIR / "model/inference.pt"))
os.environ.setdefault("LILTTS_ONNX", _first_existing(SPACE_DIR / "model.onnx", SPACE_DIR / "model/model.onnx"))
os.environ.setdefault("STANZA_RESOURCES_DIR", str(SPACE_DIR / "stanza_resources"))

from test_tts_web import build_interface, _warmup_default_backend  # noqa: E402

demo = build_interface()


if __name__ == "__main__":
    import threading
    threading.Thread(target=_warmup_default_backend, daemon=True).start()
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")), share=False)
