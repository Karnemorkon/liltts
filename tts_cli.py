#!/usr/bin/env python3
"""CLI інтерфейс для тестування емоційної моделі liltts (19 голосів, v2).

Використання:
  python tts_cli.py "<текст>" [голос] [емоція|мікс] [сила=1.0] [темп=1.0] [рушій=onnx|pytorch] [focus_strength]

Приклади:
  python tts_cli.py "Привіт, як справи?" Siren happy
  python tts_cli.py "Я так рада, але трохи нервую" alt "happy:0.7,whispers:0.5,excited:-0.3" 1.3 1.0
  LILTTS_CKPT=runs/holos4_v2/inference.pt python tts_cli.py "Ти *справді* це сказав?" bass_deep neutral 1.0 1.0 pytorch
"""

import os
import sys
import time
from pathlib import Path

PROJECT_DIR = str(Path(__file__).resolve().parent)
STANZA_DIR = os.environ.get("STANZA_RESOURCES_DIR")
if not STANZA_DIR:
    local_stanza = Path(PROJECT_DIR) / "stanza_resources"
    fallback = Path.home() / "stanza_resources"
    STANZA_DIR = str(local_stanza if local_stanza.exists() else fallback)
os.environ["STANZA_RESOURCES_DIR"] = STANZA_DIR

import soundfile as sf

from tts_engine import BACKEND_ONNX, BACKEND_PT, MIX_STYLES, VOICES, TTSEngine
from liltts.speak import parse_style

OUT_DIR = os.path.join(PROJECT_DIR, "test_output/cli")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        print(f"Голоси ({len(VOICES)}): {', '.join(VOICES)}")
        print("Емоції: нейтральна (neutral), " + ", ".join(MIX_STYLES))
        sys.exit(0 if len(sys.argv) >= 2 else 1)

    text = sys.argv[1]
    voice = sys.argv[2] if len(sys.argv) > 2 else "Siren"
    style = sys.argv[3] if len(sys.argv) > 3 else None
    strength = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    speed = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    backend_raw = (sys.argv[6] if len(sys.argv) > 6 else os.environ.get("LILTTS_BACKEND", "onnx")).lower()
    focus_strength = float(sys.argv[7]) if len(sys.argv) > 7 and sys.argv[7].lower() not in ("auto", "none") else None

    if style in ("нейтральна", "neutral"):
        style = None

    if voice not in VOICES:
        print(f"Невірний голос. Доступні ({len(VOICES)}): {', '.join(VOICES)}")
        sys.exit(1)

    parsed = parse_style(style)
    if isinstance(parsed, dict):
        bad = set(parsed) - set(MIX_STYLES)
        if bad:
            print(f"Невірні емоції в міксі: {', '.join(sorted(bad))}. Доступні: {', '.join(MIX_STYLES)}")
            sys.exit(1)
        if not parsed:
            parsed = None
    elif parsed is not None and parsed not in MIX_STYLES:
        print(f"Невірна емоція. Доступні: нейтральна, {', '.join(MIX_STYLES)}")
        sys.exit(1)

    backend = BACKEND_ONNX if backend_raw.startswith("onnx") else BACKEND_PT
    engine = TTSEngine()

    t0 = time.time()
    sr, samples = engine.synthesize(
        backend, text, voice,
        style=parsed, style_strength=strength, speed=speed, focus_strength=focus_strength,
    )
    wall = time.time() - t0

    if isinstance(parsed, dict):
        style_label = ", ".join(f"{k}:{v:+.1f}" for k, v in parsed.items())
        tag = ("mix_" + "_".join(f"{k}{v:+.1f}" for k, v in parsed.items()))[:60]
    else:
        style_label = parsed or "нейтральна"
        tag = parsed or "neutral"
    safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in text[:24])
    out = os.path.join(OUT_DIR, f"tts_{voice}_{tag}_{safe}_{int(time.time())}.wav")
    sf.write(out, samples, sr)

    print(f"Збережено: {out}")
    print(f"   Рушій: {backend}")
    print(f"   Голос: {voice}")
    print(f"   Емоція: {style_label}")
    fs_s = "авто" if focus_strength is None else f"{focus_strength:.2f}"
    print(f"   Сила={strength:.2f}, темп={speed:.2f}, focus_strength={fs_s}, "
          f"тривалість: {len(samples)/sr:.2f} с (синтез {wall:.2f} с)")


if __name__ == "__main__":
    main()
