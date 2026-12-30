#!/usr/bin/env python3
"""Локальний CPU smoke-тест експорту генератора v2 (ONNX + PyTorch).

Використання:
  python tools/smoke_export_gen.py --dir <тека з inference.pt, model.onnx, model.json>
  python tools/smoke_export_gen.py --dir export_gen --compare export_v2
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
from tts_engine import (
    BACKEND_ONNX, BACKEND_PT, MIX_PRESETS, MIX_STYLES, VOICES, TTSEngine,
)

TEXT = "Привіт! Я так рада тебе бачити, ха-ха-ха!"
TEXT_SHORT = "Добрий день, це тестовий синтез голосу."


def stats(audio, sr):
    a = np.asarray(audio, dtype=np.float64)
    assert np.isfinite(a).all(), "NaN/Inf у аудіо"
    assert len(a) > sr * 0.2, f"занадто короткий запис: {len(a)/sr:.3f} с"
    rms = float(np.sqrt(np.mean(a * a)))
    peak = float(np.max(np.abs(a)))
    assert rms > 1e-4, f"тихий/порожній запис: rms={rms}"
    assert peak <= 1.001, f"перевантаження: peak={peak}"
    # Спектральна частка у 4–8 кГц (орієнтир для «металевості»/дзисцання)
    spec = np.abs(np.fft.rfft(a))
    freqs = np.fft.rfftfreq(len(a), 1.0 / sr)
    hi = float(np.sum(spec[(freqs >= 4000) & (freqs <= 8000)] ** 2))
    tot = float(np.sum(spec ** 2)) + 1e-12
    return dict(dur=round(len(a) / sr, 3), rms=round(rms, 4), peak=round(peak, 4),
                hi_4_8k=round(hi / tot, 5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(PROJECT_DIR / "export_gen"))
    ap.add_argument("--compare", default=None, help="каталог зі старим model.onnx для A/B")
    ap.add_argument("--save-wav", default=None, help="тека для збереження прикладів WAV")
    args = ap.parse_args()

    root = Path(args.dir)
    ckpt, onnx = root / "inference.pt", root / "model.onnx"
    meta = json.loads((root / "model.json").read_text(encoding="utf-8"))
    assert meta["voices"] == VOICES, "порядок/список 19 голосів не збігається"
    assert len(meta["styles"]) == 12 and len(meta["inputs"]) == 9
    print(f"[meta] step={meta['step']} voices={len(meta['voices'])} styles={len(meta['styles'])} "
          f"frontend={meta['frontend_fingerprint'][:12]} inputs={meta['inputs']}", flush=True)

    eng = TTSEngine(ckpt=str(ckpt), onnx_path=str(onnx))
    assert set(eng.available_backends()) == {BACKEND_ONNX, BACKEND_PT}
    assert eng.voices_for(BACKEND_ONNX) == VOICES
    assert eng.voices_for(BACKEND_PT) == VOICES
    t0 = time.time()

    print("\n=== 1) ONNX: усі 19 голосів (нейтральна) ===", flush=True)
    for v in VOICES:
        sr, a = eng.synthesize(BACKEND_ONNX, TEXT_SHORT, v)
        print(f"  {v:16s} sr={sr} {stats(a, sr)}", flush=True)

    print("\n=== 2) ONNX: 12 окремих емоцій (Siren) ===", flush=True)
    for st in MIX_STYLES:
        sr, a = eng.synthesize(BACKEND_ONNX, TEXT, "Siren", style=st, style_strength=1.2)
        print(f"  {st:12s} {stats(a, sr)}", flush=True)

    print("\n=== 3) ONNX: 7 мікс-пресетів ===", flush=True)
    for name, mix in MIX_PRESETS.items():
        sr, a = eng.synthesize(BACKEND_ONNX, TEXT, "Boyd", style=mix, style_strength=1.0)
        print(f"  {name:20s} {stats(a, sr)}", flush=True)

    print("\n=== 4) ONNX: швидкість і style_strength ===", flush=True)
    durs = []
    for sp in (1.5, 1.0, 0.75):
        sr, a = eng.synthesize(BACKEND_ONNX, TEXT_SHORT, "Siren", speed=sp)
        s = stats(a, sr)
        durs.append(s["dur"])
        print(f"  speed={sp}: {s}", flush=True)
    assert durs[0] < durs[1] < durs[2], f"speed не впливає на тривалість: {durs}"
    _, a_soft = eng.synthesize(BACKEND_ONNX, TEXT, "Siren", style={"angry": 0.9}, style_strength=0.5)
    _, a_strong = eng.synthesize(BACKEND_ONNX, TEXT, "Siren", style={"angry": 0.9}, style_strength=2.5)
    n = min(len(a_soft), len(a_strong))
    diff = float(np.sqrt(np.mean((a_soft[:n] - a_strong[:n]) ** 2)))
    print(f"  style_strength 0.5 vs 2.5: RMS різниці={diff:.4f}", flush=True)
    assert diff > 0.001, "style_strength не впливає на звук"

    print("\n=== 5) ONNX: розмітка *наголос* і [speed=…] ===", flush=True)
    sr, a = eng.synthesize(BACKEND_ONNX, "Ти *справді* [speed=0.8]думаєш[/speed], що я це зроблю?!",
                           "mezzo_sharp", style={"sarcastic": 0.7, "angry": -0.3})
    print(f"  markup OK: {stats(a, sr)}", flush=True)

    print("\n=== 6) PyTorch (inference.pt): seed, focus_strength, розмітка ===", flush=True)
    for v, st in (("Siren", {"happy": 0.8, "laughing": 0.3}), ("female_old", None)):
        sr, a = eng.synthesize(BACKEND_PT, TEXT, v, style=st, seed=42, focus_strength=1.5)
        print(f"  PT {v:12s} {stats(a, sr)}", flush=True)

    if args.compare:
        old = Path(args.compare)
        old_eng = TTSEngine(ckpt=str(old / "inference.pt"), onnx_path=str(old / "model.onnx"))
        sr1, a1 = eng.synthesize(BACKEND_ONNX, TEXT, "Siren", style="happy", style_strength=1.2)
        sr2, a2 = old_eng.synthesize(BACKEND_ONNX, TEXT, "Siren", style="happy", style_strength=1.2)
        n = min(len(a1), len(a2))
        delta = float(np.sqrt(np.mean((a1[:n] - a2[:n]) ** 2)))
        print(f"\n=== 7) A/B новий vs старий ONNX (Siren, happy) ===", flush=True)
        print(f"  NEW: {stats(a1, sr1)}", flush=True)
        print(f"  OLD: {stats(a2, sr2)}", flush=True)
        print(f"  RMS різниці новий↔старий: {delta:.5f}", flush=True)
        assert delta > 0.005, "новий ONNX майже не відрізняється від старого — можливо, ваги не оновились"

    if args.save_wav:
        import soundfile as sf
        out = Path(args.save_wav)
        out.mkdir(parents=True, exist_ok=True)
        for v in ("Siren", "Boyd", "mezzo_warm", "female_old", "male_old"):
            sr, a = eng.synthesize(BACKEND_ONNX, TEXT, v, style="happy", style_strength=1.0)
            sf.write(out / f"new_{v}_happy.wav", a, sr)
        print(f"\n[wav] приклади збережено в {out}", flush=True)

    print(f"\nSMOKE_TEST_OK за {time.time()-t0:.1f} с", flush=True)


if __name__ == "__main__":
    main()
