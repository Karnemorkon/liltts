#!/usr/bin/env python3
"""Перевірка цілісності проєкту liltts v2 (19 голосів, ONNX + PyTorch, мікс емоцій, side-файли)."""

import json
import os
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
STANZA_DIR = os.environ.get("STANZA_RESOURCES_DIR")
if not STANZA_DIR:
    local_stanza = PROJECT_DIR / "stanza_resources"
    fallback = Path.home() / "stanza_resources"
    STANZA_DIR = str(local_stanza if local_stanza.exists() else fallback)
os.environ["STANZA_RESOURCES_DIR"] = STANZA_DIR

import numpy as np

from tts_engine import BACKEND_ONNX, BACKEND_PT, MIX_STYLES, VOICES, TTSEngine


def check(cond, message, errors):
    if not cond:
        errors.append(message)
        print(f"  FAIL {message}")
        return False
    return True


def main():
    errors = []
    eng = TTSEngine(
        ckpt=os.environ.get("LILTTS_CKPT"),
        onnx_path=os.environ.get("LILTTS_ONNX"),
    )

    print("=== Артефакти моделі ===")
    ckpt_p, onnx_p = Path(eng.ckpt), Path(eng.onnx_path)
    has_onnx = check(onnx_p.is_file() and onnx_p.stat().st_size > 1_000_000,
                     f"відсутній або порожній ONNX: {onnx_p}", errors)
    if has_onnx:
        print(f"  OK  {onnx_p} ({onnx_p.stat().st_size / 1e6:.2f} MB)")
    meta_p = onnx_p.with_suffix(".json")
    meta = None
    if has_onnx and meta_p.is_file():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        voices = meta.get("voices", [])
        check(voices == VOICES, f"ONNX voices ({len(voices)}) != очікувані 19: {voices}", errors)
        check(set(meta.get("styles") or []) == set(MIX_STYLES),
              f"ONNX styles не збігаються з 12 тегами: {meta.get('styles')}", errors)
        print(f"  OK  {meta_p}: {len(voices)} голосів, {len(meta.get('styles', []))} стилів, step={meta.get('step')}")

    has_pt = ckpt_p.is_file() and ckpt_p.stat().st_size > 1_000_000
    if has_pt:
        print(f"  OK  {ckpt_p} ({ckpt_p.stat().st_size / 1e6:.2f} MB)")
    else:
        print(f"  INFO PyTorch чекпоінт не знайдено ({ckpt_p}) — пропускаю PyTorch-перевірки")

    print("=== Side-файли датасету (якщо завантажені локально) ===")
    data_dir = Path(os.environ.get("LILTTS_DATA", str(PROJECT_DIR / "data_v2")))
    if (data_dir / "config.json").is_file():
        cfg = json.loads((data_dir / "config.json").read_text(encoding="utf-8"))
        check(cfg.get("voice_names") == VOICES, f"data_v2 config voice_names != 19: {cfg.get('voice_names')}", errors)
        style_names = cfg.get("style_names", [])
        check(len(style_names) == 12 and "whispers" in cfg.get("voiceless_style_names", []),
              "style_names або voiceless_style_names некоректні", errors)

        ids_by_split = {}
        hashes_by_split = {}
        for s in ("train", "validation", "test"):
            p = data_dir / "annotations" / f"{s}.jsonl"
            if not p.is_file():
                p = data_dir / f"{s}.jsonl"
            if p.is_file():
                rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
                ids_by_split[s] = {r["id"] for r in rows}
                hashes_by_split[s] = {r["text"].strip() for r in rows}
                check(all(r.get("voice_id") or r.get("speaker") for r in rows), f"{s}: порожній voice", errors)
                print(f"  OK  {s}: {len(rows)} рядків")

        if hashes_by_split:
            s_tr = hashes_by_split.get("train", set())
            s_va = hashes_by_split.get("validation", set())
            s_te = hashes_by_split.get("test", set())
            check(not (s_tr & s_va or s_tr & s_te or s_va & s_te),
                  "перетин текстів між сплітами (train/validation/test)", errors)
            print("  OK  text-disjoint спліти (за точним рядком text)")

        all_ids = set().union(*ids_by_split.values()) if ids_by_split else None
        for name in ("styles.json", "focus.json", "strengths.json"):
            p = data_dir / name
            if not check(p.is_file(), f"відсутній {p}", errors):
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            if all_ids is not None:
                check(set(d) <= all_ids, f"{name} містить id поза маніфестами", errors)
            if name == "styles.json":
                check(set(d.values()) <= set(style_names), "styles.json має невідомий тег стилю", errors)
            elif name == "strengths.json":
                check(all(0 < float(v) <= 4.0 for v in d.values()), "strengths.json поза межами (0, 4]", errors)
            print(f"  OK  {name}: {len(d)} записів")
    else:
        print(f"  INFO {data_dir} не завантажено — пропускаю перевірку маніфестів")

    print("=== Синтез: усі 19 голосів ===")
    backends = []
    if has_onnx:
        backends.append(BACKEND_ONNX)
    if has_pt:
        backends.append(BACKEND_PT)

    for backend in backends:
        m_voices = eng.voices_for(backend)
        check(m_voices == VOICES, f"{backend}: voice_names моделі != 19 очікуваних ({len(m_voices)})", errors)
        failures = 0
        for v in VOICES:
            try:
                sr, audio = eng.synthesize(backend, "Привіт! Це перевірка голосу.", v)
                ok = sr == 24000 and len(audio) > 5000 and np.isfinite(audio).all() and float(np.abs(audio).max()) < 1.5
                if not ok:
                    failures += 1
            except Exception as exc:
                failures += 1
                print(f"    {backend} {v}: ПОМИЛКА {type(exc).__name__}: {exc}")
        check(failures == 0, f"{backend}: {failures} голосів не змогли синтезувати", errors)
        print(f"  OK  {backend}: перевірено {len(VOICES)} голосів, помилок={failures}")

        for style, label in [
            ("happy", "одна емоція"),
            ({"whispers": 0.8, "angry": 0.3, "happy": -0.4}, "мікс із від'ємною вагою"),
            ({"happy": 0.7, "sad": -0.5}, "мікс радість−сум"),
        ]:
            try:
                sr, audio = eng.synthesize(backend, "Говори тихіше, будь ласка, це важливо.", "mezzo_warm",
                                           style=style, style_strength=1.2, speed=0.95)
                check(len(audio) > 5000 and np.isfinite(audio).all(), f"{backend} {label}: порожнє аудіо", errors)
                print(f"  OK  {backend} {label}: {len(audio)/sr:.2f} с, пік {float(np.abs(audio).max()):.3f}")
            except Exception as exc:
                check(False, f"{backend} {label}: {type(exc).__name__}: {exc}", errors)

    print("\n" + "=" * 50)
    if errors:
        print(f"ЗНАЙДЕНО ПРОБЛЕМ ({len(errors)}):")
        for e in errors:
            print(" -", e)
        sys.exit(1)
    print("ПРОЄКТ ПЕРЕВІРЕНО: усі перевірки пройдені успішно.")


if __name__ == "__main__":
    main()
