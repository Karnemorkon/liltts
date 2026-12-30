#!/usr/bin/env python3
"""Спільний рушій синтезу для liltts (19 голосів, v2): PyTorch (`inference.pt`) і ONNX (`model.onnx`).

Підтримує одну емоцію (`style="happy"`) або мікс емоцій (`style={"happy": 0.8, "sad": 0.3}`, ваги -1..1,
від'ємні прибирають риси емоції), `style_strength`, `speed`, `pitch_shift`, `pitch_range`.
У PyTorch-режимі також працюють `seed`, `focus_strength` і розмітка в тексті `*слово*` (логічний наголос) та
`[speed=0.8]…[/speed]`. У ONNX через цей клас `seed` і `focus_strength` ігноруються (шум графа фіксований,
вхід `focus` відсутній), а теги `[speed=…]` знімаються без локальної зміни темпу (темп = параметр `speed`).
У браузерному WASM-демо (`web/`) теги `[speed=…]` працюють через вектор `speed` (`speed_per_symbol`).
Метод `synthesize` повертає кортеж `(sample_rate, np.ndarray)`.
"""

import json
import os
import threading
from pathlib import Path

# Має бути встановлено ДО імпорту liltts.ukrainian / ukrainian_word_stress (який використовує Stanza).
PROJECT_DIR = str(Path(__file__).resolve().parent)
STANZA_DIR = os.environ.get("STANZA_RESOURCES_DIR")
if not STANZA_DIR:
    local_stanza = Path(PROJECT_DIR) / "stanza_resources"
    # Стандартна тека Stanza — ~/stanza_resources (НЕ ~/.cache/stanza).
    STANZA_DIR = str(local_stanza if local_stanza.is_dir() else (Path.home() / "stanza_resources"))
os.environ["STANZA_RESOURCES_DIR"] = STANZA_DIR

VOICES = [
    "Siren", "Boyd", "alt", "mezzo_warm", "mezzo_sharp", "soprano_bright",
    "bass_deep", "tenor_drama", "tenor_bright", "girl", "boy",
    "child_young", "child_older", "female_young", "female_mature", "female_old",
    "male_young", "male_mature", "male_old",
]

GENDER_MAP = {
    "Siren": "ж", "Boyd": "ч",
    "alt": "ж", "mezzo_warm": "ж", "mezzo_sharp": "ж", "soprano_bright": "ж",
    "bass_deep": "ч", "tenor_drama": "ч", "tenor_bright": "ч",
    "girl": "ж", "boy": "ч", "child_young": "ж", "child_older": "ч",
    "female_young": "ж", "female_mature": "ж", "female_old": "ж",
    "male_young": "ч", "male_mature": "ч", "male_old": "ч",
}

VOICE_DESC = {
    "Siren": "майстер-голос (базовий, емоційний)",
    "Boyd": "майстер-голос (базовий, емоційний)",
    "alt": "альт — глибокий, владний, стриманий",
    "mezzo_warm": "мецо-сопрано — теплий, фактурний (оповідачка, мати)",
    "mezzo_sharp": "мецо-сопрано — чіткий, рішучий (героїня, детективка)",
    "soprano_bright": "сопрано — яскравий, дзвінкий, жвавий",
    "bass_deep": "бас — глибокий, владний, резонансний",
    "tenor_drama": "тенор — напружений, драматичний",
    "tenor_bright": "тенор — яскравий, дзвінкий, жвавий",
    "girl": "дівчинка (9–11 років), дзвінка",
    "boy": "хлопчик (9–11 років), живий",
    "child_young": "дитячий молодший (7–9), жіночий",
    "child_older": "дитячий старший (11–13), чоловічий",
    "female_young": "жіночий, молодий (20–28)",
    "female_mature": "жіночий, зрілий (38–50)",
    "female_old": "жіночий, старший (60–75)",
    "male_young": "чоловічий, молодий (22–28)",
    "male_mature": "чоловічий, зрілий (35–48)",
    "male_old": "чоловічий, старший (60–72)",
}

# Порядок і підписи як на https://huggingface.co/spaces/skypro1111/liltts
STYLE_LABELS = {
    "happy": "радість",
    "excited": "захват",
    "laughing": "сміх",
    "surprised": "подив",
    "curious": "цікавість",
    "thoughtful": "задума",
    "sad": "сум",
    "annoyed": "роздратування",
    "angry": "злість",
    "shouting": "крик",
    "sarcastic": "сарказм",
    "whispers": "шепіт",
}
MIX_STYLES = list(STYLE_LABELS)
STYLES = ["нейтральна"] + MIX_STYLES

MIX_PRESETS = {
    "злість + шепіт": {"angry": 0.9, "whispers": 0.9},
    "ніжний шепіт": {"happy": 0.7, "whispers": 0.6},
    "іронічний сум": {"sarcastic": 0.8, "sad": 0.5},
    "спокійна радість": {"happy": 0.9, "excited": -0.5},
    "радісний подив": {"happy": 0.8, "surprised": 0.7, "laughing": 0.3},
    "задума з сумом": {"thoughtful": 0.8, "sad": 0.4},
    "жартівливий сміх": {"laughing": 0.7, "happy": 0.6, "sarcastic": 0.3},
}

EXAMPLE_TEXTS = [
    "Привіт! Я так рада тебе бачити, ха-ха-ха!",
    "Ти *справді* думаєш, що я це зроблю?! Ну тоді тримайся!",
    "Тсс… говори тихіше, *ніхто* не повинен нас почути.",
    "Ну звісно, ти завжди так робиш… просто *чудово*.",
    "Слухай, а пиріг вийшов навіть кращий, ніж у мами, ти тільки їй не кажи!",
    "Мені трохи сумно сьогодні… але хочеться вірити, що все буде добре.",
    "Уявляєш, наша Соломійка сама зав'язала шнурки, і всім показує свої черевички!",
]

BACKEND_ONNX = "ONNX (швидше на CPU)"
BACKEND_PT = "PyTorch (inference.pt)"


def default_ckpt():
    env = os.environ.get("LILTTS_CKPT")
    if env:
        return env
    root = Path(PROJECT_DIR)
    for cand in (
        root / "inference.pt",
        root / "runs/holos4_v2/inference.pt",
        root / "export_v2/inference.pt",
    ):
        if cand.is_file():
            return str(cand)
    # Стару 6-голосну runs/holos4 свідомо не підставляємо як дефолт для 19-голосного коду.
    return str(root / "inference.pt")


def default_onnx(ckpt=None):
    env = os.environ.get("LILTTS_ONNX")
    if env:
        return env
    p = Path(ckpt or default_ckpt())
    cand = p.with_name("model.onnx")
    if cand.is_file():
        return str(cand)
    # fallback for older layout runs/holos4/model.onnx
    root = Path(PROJECT_DIR)
    for alt in (root / "model.onnx", root / "runs/holos4_v2/model.onnx", root / "export_v2/model.onnx"):
        if alt.is_file():
            return str(alt)
    return str(cand)


def voice_label(v):
    g = GENDER_MAP.get(v, "?")
    desc = VOICE_DESC.get(v, "")
    return f"{v} [{g}] — {desc}" if desc else v


class TTSEngine:
    """Ледаче потокобезпечне завантаження моделей і серіалізований синтез на CPU."""

    def __init__(self, ckpt=None, onnx_path=None):
        self.ckpt = ckpt or default_ckpt()
        self.onnx_path = onnx_path or default_onnx(self.ckpt)
        self._pt = None
        self._sess = None
        self._meta = None
        self._lock = threading.RLock()

    def available_backends(self):
        out = []
        if Path(self.onnx_path).is_file():
            out.append(BACKEND_ONNX)
        if Path(self.ckpt).is_file():
            out.append(BACKEND_PT)
        return out or [BACKEND_PT, BACKEND_ONNX]

    def _load_pt(self):
        if self._pt is None:
            from liltts.checkpoint import load_checkpoint
            print(f"[tts_engine] завантаження PyTorch: {self.ckpt}", flush=True)
            self._pt = load_checkpoint(self.ckpt, device="cpu")
        return self._pt

    def _load_onnx(self):
        if self._sess is None:
            import onnxruntime
            print(f"[tts_engine] завантаження ONNX: {self.onnx_path}", flush=True)
            opts = onnxruntime.SessionOptions()
            threads = int(os.environ.get("OMP_NUM_THREADS", "4"))
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            self._sess = onnxruntime.InferenceSession(
                self.onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
            )
            meta_path = Path(self.onnx_path).with_suffix(".json")
            self._meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return self._sess, self._meta

    def voices_for(self, backend):
        try:
            if backend == BACKEND_ONNX:
                _, meta = self._load_onnx()
                return list(meta["voices"])
            return list(self._load_pt().config.voice_names)
        except Exception as exc:
            print(f"[tts_engine] не вдалося прочитати список голосів ({backend}): {exc}", flush=True)
            return list(VOICES)

    def _run_onnx(self, sess, ids, stress, vi, style_id, style_strength, speed, pitch_shift, pitch_range, sw):
        import numpy as np
        feed = {
            "tokens": np.array([list(ids)], dtype=np.int64),
            "stress": np.array([list(stress)], dtype=np.int64),
            "voice": np.array([vi], dtype=np.int64),
            "speed": np.array([float(speed)], dtype=np.float32),
            "pitch_shift": np.array([float(pitch_shift)], dtype=np.float32),
            "pitch_range": np.array([float(pitch_range)], dtype=np.float32),
            "style": np.array([int(style_id)], dtype=np.int64),
            "style_strength": np.array([float(style_strength)], dtype=np.float32),
            "style_weights": sw,
        }
        wanted = [i.name for i in sess.get_inputs()]
        out = sess.run(["audio"], {k: feed[k] for k in wanted if k in feed})[0]
        return out[0].astype("float32", copy=False)

    def _synth_onnx(self, text, voice, style, style_strength, speed, pitch_shift, pitch_range):
        import numpy as np
        from liltts.speak import (
            add_final_mark, cut_piece, limit_peak, phonemize_with_focus, read_speed_tags, split_sentences,
        )

        sess, meta = self._load_onnx()
        styles = list(meta.get("styles") or [])
        voices = list(meta["voices"])
        if voice not in voices:
            raise ValueError(f"голос '{voice}' відсутній у цій моделі. Доступні: {', '.join(voices)}")
        vi = voices.index(voice)

        sw = np.zeros((1, len(styles) + 1), dtype=np.float32)
        style_id = 0
        if isinstance(style, dict):
            for tag, w in style.items():
                w = float(w)
                if not w:
                    continue
                if tag not in styles:
                    raise ValueError(f"невідомий тег стилю: {tag}")
                sw[0, styles.index(tag) + 1] += w
        elif isinstance(style, str) and style and style not in ("neutral", "нейтральна"):
            if style not in styles:
                raise ValueError(f"невідома емоція: {style}")
            style_id = styles.index(style) + 1

        if not (0.0 <= float(style_strength) <= 4.0):
            raise ValueError("style_strength має бути в межах 0..4")
        if not (0.25 <= float(speed) <= 4.0):
            raise ValueError("speed має бути в межах 0.25..4.0")

        plain_text, _ = read_speed_tags(text)
        plain_text = add_final_mark(plain_text)
        max_tokens = int(meta.get("max_tokens") or 512) - 32

        waves = []

        def say(piece):
            try:
                ph2, _ = phonemize_with_focus(piece)
            except Exception:
                return
            if len(ph2) and len(ph2) <= max_tokens:
                try:
                    waves.append(self._run_onnx(
                        sess, ph2.ids, ph2.stress, vi, style_id,
                        style_strength, speed, pitch_shift, pitch_range, sw,
                    ))
                    return
                except Exception:
                    # e.g. predicted frames exceed max_frames (3000): cut smaller like speak() on TooManyFrames
                    if len(piece.split()) < 2:
                        raise
            for part in cut_piece(piece):
                say(part)

        for sentence in split_sentences(plain_text):
            say(sentence)
        if not waves:
            raise ValueError("немає тексту для озвучення (підтримується український текст)")
        audio = limit_peak(np.concatenate(waves), peak=0.99)
        return int(meta.get("sample_rate") or 24000), audio

    def synthesize(self, backend, text, voice, style=None, style_strength=1.0, speed=1.0,
                   focus_strength=None, seed=0, pitch_shift=0.0, pitch_range=1.0):
        if not text or not text.strip():
            raise ValueError("порожній текст")
        with self._lock:
            if backend == BACKEND_ONNX:
                return self._synth_onnx(
                    text.strip(), voice, style, float(style_strength), float(speed),
                    float(pitch_shift), float(pitch_range),
                )
            m = self._load_pt()
            if voice not in m.config.voice_names:
                raise ValueError(f"голос '{voice}' відсутній у моделі. Доступні: {', '.join(m.config.voice_names)}")
            controls = dict(
                style=style, style_strength=float(style_strength), speed=float(speed),
                seed=int(seed), pitch_shift=float(pitch_shift), pitch_range=float(pitch_range),
            )
            if focus_strength is not None:
                controls["focus_strength"] = float(focus_strength)
            from liltts.speak import speak
            audio, _ = speak(m, text.strip(), voice, **controls)
            return int(m.config.sampling_rate_hz), audio
