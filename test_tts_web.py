#!/usr/bin/env python3
"""Веб-інтерфейс для навченої емоційної моделі liltts (19 голосів, v2).

Режими: одна емоція або мікс 12 емоцій з вагами [-1, 1] (як на HF Space skypro1111/liltts).
Рушії: ONNX (`model.onnx`, швидко на CPU; seed/focus_strength/теги [speed=…] у ньому ігноруються)
і PyTorch (`inference.pt`, повна розмітка `*слово*`, теги [speed=…], seed, focus_strength).
Шляхи можна перевизначити змінними середовища `LILTTS_CKPT` і `LILTTS_ONNX`.
"""

import os
import time
from pathlib import Path

PROJECT_DIR = str(Path(__file__).resolve().parent)
STANZA_DIR = os.environ.get("STANZA_RESOURCES_DIR")
if not STANZA_DIR:
    local_stanza = Path(PROJECT_DIR) / "stanza_resources"
    fallback = Path.home() / "stanza_resources"
    STANZA_DIR = str(local_stanza if local_stanza.is_dir() else fallback)
os.environ["STANZA_RESOURCES_DIR"] = STANZA_DIR

import gradio as gr
import soundfile as sf

from tts_engine import (
    BACKEND_ONNX, BACKEND_PT, EXAMPLE_TEXTS, MIX_PRESETS, MIX_STYLES, STYLES, STYLE_LABELS,
    TTSEngine, voice_label,
)

OUT_DIR = os.environ.get("LILTTS_WEB_OUT", os.path.join(PROJECT_DIR, "test_output/web"))
try:
    os.makedirs(OUT_DIR, exist_ok=True)
except OSError:
    OUT_DIR = "/tmp/liltts_web_output"
    os.makedirs(OUT_DIR, exist_ok=True)

MODE_SINGLE = "Одна емоція"
MODE_MIX = "Мікс емоцій"

engine = TTSEngine()


def format_weight(value):
    return f"+{value:.1f}" if value >= 0 else f"−{abs(value):.1f}"


def apply_preset(name):
    weights = MIX_PRESETS.get(name, {})
    return [gr.Slider(value=float(weights.get(tag, 0.0))) for tag in MIX_STYLES]


def clear_mix():
    return [gr.Slider(value=0.0) for _ in MIX_STYLES]


def switch_mode(mode):
    return (
        gr.Group(visible=mode == MODE_SINGLE),
        gr.Group(visible=mode == MODE_MIX),
    )


def backend_choices():
    avail = engine.available_backends()
    default = avail[0]
    return gr.Dropdown(choices=avail, value=default), default


def update_voices(backend, current_voice=None):
    voices = engine.voices_for(backend)
    value = current_voice if current_voice in voices else ("Siren" if "Siren" in voices else (voices[0] if voices else None))
    return gr.Dropdown(choices=[(voice_label(v), v) for v in voices], value=value)


def synthesize(text, voice, backend, mode, single_style, strength, speed, focus_strength, seed, *mix_values):
    if not text or not text.strip():
        return None, "Будь ласка, введіть текст."
    if not voice:
        return None, "Оберіть голос."
    if single_style != "нейтральна" and single_style not in STYLE_LABELS:
        return None, f"Невірна емоція: {single_style}"

    mix = {
        tag: round(float(value), 2)
        for tag, value in zip(MIX_STYLES, mix_values)
        if value is not None and abs(float(value)) > 1e-6
    }
    try:
        if mode == MODE_MIX:
            style_arg = mix if mix else None
            style_text = (
                ", ".join(f"{STYLE_LABELS[tag]} {format_weight(w)}" for tag, w in mix.items())
                if mix else "без емоції (усі ваги нульові)"
            )
            tag_for_name = ("mix_" + "_".join(f"{k}{w:+.1f}" for k, w in mix.items()))[:60] if mix else "neutral"
        else:
            style_arg = None if single_style == "нейтральна" else single_style
            style_text = f"{STYLE_LABELS[single_style]} ({single_style})" if style_arg else "без емоції (нейтральна)"
            tag_for_name = style_arg or "neutral"

        fs = None if focus_strength is None or focus_strength == "" else float(focus_strength)
        seed_i = int(seed or 0)
        t0 = time.time()
        sr, samples = engine.synthesize(
            backend, text.strip(), voice,
            style=style_arg,
            style_strength=float(strength),
            speed=float(speed),
            focus_strength=fs,
            seed=seed_i,
        )
        wall = time.time() - t0
        dur = len(samples) / sr

        safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in text.strip()[:24])
        stamp = time.strftime("%H%M%S")
        out = os.path.join(OUT_DIR, f"tts_{voice}_{tag_for_name}_{safe_name}_{stamp}.wav")
        sf.write(out, samples, sr)

        fs_text = "авто" if fs is None else f"{fs:.1f}"
        info = (
            f"Готово за {wall:.2f} с (аудіо {dur:.2f} с, {sr} Гц)\n"
            f"Рушій: {backend}\n"
            f"Голос: {voice_label(voice)}\n"
            f"Емоція: {style_text}\n"
            f"Параметри: style_strength={strength:.1f}, speed={speed:.2f}, focus_strength={fs_text}, seed={seed_i}\n"
            f"Файл: {out}"
        )
        return (sr, samples), info
    except Exception as e:
        return None, f"Помилка синтезу: {type(e).__name__}: {e}"


def build_interface():
    avail = engine.available_backends()
    default_backend = avail[0]

    with gr.Blocks(title="Liltts Emotional TTS — 19 голосів") as demo:
        gr.Markdown("# Liltts Emotional TTS — 19 голосів, 12 емоцій і мікс")
        gr.Markdown(
            "2 майстер-голоси (`Siren`, `Boyd`) + 17 нових тембрів. "
            "Одна емоція або **мікс емоцій** з вагами від −1 до +1 (від'ємна вага прибирає риси емоції). "
            "У тексті можна писати сміх `ха-ха-ха`, а в PyTorch-режимі — `*слово*` для логічного наголосу "
            "й `[speed=0.8]повільніше[/speed]`."
        )

        with gr.Row():
            with gr.Column(scale=2):
                text_input = gr.Textbox(
                    label="Текст для озвучки",
                    placeholder="Наприклад: Привіт! Я так рада тебе бачити!",
                    lines=3,
                    value="Привіт! Я так рада тебе бачити, ха-ха-ха!",
                )
                with gr.Row():
                    example_dd = gr.Dropdown(
                        choices=EXAMPLE_TEXTS, value=None,
                        label="Приклади тексту (оберіть, щоб підставити)", scale=4,
                    )
                    clear_text = gr.Button("Очистити текст", scale=1)

                with gr.Row():
                    voice_dropdown = gr.Dropdown(
                        choices=[(voice_label(v), v) for v in engine.voices_for(default_backend)],
                        value="Siren",
                        label="Голос (19)",
                        scale=3,
                    )
                    backend_dd = gr.Dropdown(
                        choices=avail, value=default_backend,
                        label="Рушій синтезу", scale=2,
                    )

                mode_radio = gr.Radio([MODE_SINGLE, MODE_MIX], value=MODE_SINGLE, label="Режим емоції")
                single_row = gr.Group(visible=True)
                with single_row:
                    single_style = gr.Dropdown(
                        choices=[(f"{STYLE_LABELS[s]} ({s})" if s in STYLE_LABELS else s, s) for s in STYLES],
                        value="нейтральна",
                        label="Емоція",
                    )

                mix_panel = gr.Group(visible=False)
                with mix_panel:
                    gr.Markdown(
                        "**Мікс емоцій:** комбінуйте кілька емоцій вагами від −1 до +1. "
                        "Приклад: `радість +0.9`, `захват −0.5` дає спокійну радість."
                    )
                    with gr.Row():
                        preset = gr.Dropdown(
                            choices=["— готові мікси —"] + list(MIX_PRESETS),
                            value="— готові мікси —",
                            label="Готовий мікс (пресет)", scale=3,
                        )
                        clear_btn = gr.Button("Скинути ваги", scale=1)
                    mix_sliders = []
                    for start in range(0, len(MIX_STYLES), 4):
                        with gr.Row():
                            for tag in MIX_STYLES[start:start + 4]:
                                mix_sliders.append(
                                    gr.Slider(
                                        minimum=-1.0, maximum=1.0, step=0.1, value=0.0,
                                        label=f"{STYLE_LABELS[tag]} ({tag})",
                                    )
                                )

                with gr.Row():
                    strength = gr.Slider(
                        minimum=0.0, maximum=3.0, step=0.1, value=1.0,
                        label="Сила емоції (style_strength)",
                    )
                    speed = gr.Slider(
                        minimum=0.5, maximum=2.0, step=0.05, value=1.0,
                        label="Темп (speed)",
                    )
                with gr.Row():
                    focus_strength = gr.Number(
                        value=None, minimum=0.0, maximum=3.0,
                        label="Сила наголосу (focus_strength, порожньо = авто)",
                    )
                    seed = gr.Number(value=0, precision=0, label="Seed (PyTorch)")

                btn = gr.Button("Озвучити", variant="primary", size="lg")

            with gr.Column(scale=1):
                audio_output = gr.Audio(label="Результат", type="numpy")
                status_output = gr.Textbox(label="Статус", lines=11)

        example_dd.change(fn=lambda t: gr.Textbox(value=t), inputs=example_dd, outputs=text_input)
        clear_text.click(fn=lambda: gr.Textbox(value=""), outputs=text_input)
        mode_radio.change(fn=switch_mode, inputs=mode_radio, outputs=[single_row, mix_panel])
        preset.change(fn=apply_preset, inputs=preset, outputs=mix_sliders)
        clear_btn.click(fn=clear_mix, outputs=mix_sliders)
        backend_dd.change(fn=update_voices, inputs=[backend_dd, voice_dropdown], outputs=voice_dropdown)

        btn.click(
            fn=synthesize,
            inputs=[text_input, voice_dropdown, backend_dd, mode_radio, single_style,
                    strength, speed, focus_strength, seed] + mix_sliders,
            outputs=[audio_output, status_output],
        )

        gr.Markdown("""
### Довідка
- **19 голосів:** `Siren`, `Boyd` (базові емоційні) + `alt`, `mezzo_warm`, `mezzo_sharp`, `soprano_bright`,
  `bass_deep`, `tenor_drama`, `tenor_bright`, `girl`, `boy`, `child_young`, `child_older`,
  `female_young`, `female_mature`, `female_old`, `male_young`, `male_mature`, `male_old`.
- **12 емоцій:** радість, захват, сміх, подив, цікавість, задума, сум, роздратування, злість, крик, сарказм, шепіт
  (+ нейтральний стан).
- **ONNX vs PyTorch:** ONNX (`model.onnx`) працює через `onnxruntime` і швидко синтезує на CPU; PyTorch
  (`inference.pt`) додатково враховує ручні `*слово*` і локальні теги `[speed=…]`.
- Ліцензії й атрибуція: `THIRD_PARTY_LICENSES.md` (Siren/Boyd і `ukrainian_emotional_dataset` — CC BY 4.0,
  OpenVoice V2 — MIT, liltts код — Apache-2.0, ваги — MIT).
        """)

    return demo


def _warmup_default_backend():
    try:
        avail = engine.available_backends()
        engine.synthesize(avail[0], "Добрий день.", "Siren")
        print("[warmup] рушій прогрітий і готовий до першого запиту", flush=True)
    except Exception as exc:
        print(f"[warmup] попередження: {exc}", flush=True)


if __name__ == "__main__":
    import threading
    threading.Thread(target=_warmup_default_backend, daemon=True).start()
    demo = build_interface()
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")), share=False)
