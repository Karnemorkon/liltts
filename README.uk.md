# liltts 19-voice emotional TTS (Ukrainian) — `liltts` рецепт v2

[![CI](https://github.com/Karnemorkon/liltts/actions/workflows/ci.yml/badge.svg)](https://github.com/Karnemorkon/liltts/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Karnemorkon/liltts?label=release)](https://github.com/Karnemorkon/liltts/releases)
[![Ліцензія коду: Apache-2.0](https://img.shields.io/badge/код-Apache--2.0-blue)](LICENSE)
[![Ліцензія ваг: MIT](https://img.shields.io/badge/ваги-MIT-green)](THIRD_PARTY_LICENSES.md)
[![HF Model](https://img.shields.io/badge/HF%20Model-19%20голосів-yellow)](https://huggingface.co/Morkon/liltts-19-voices-emotional-tts)
[![WASM-демо](https://img.shields.io/badge/WASM--демо-online-orange)](https://huggingface.co/spaces/Morkon/liltts-19-voices-emotional-tts-static)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)

[English](README.md) · [Історія змін](CHANGELOG.md) · [Вихідний README liltts](docs/README.upstream.uk.md)

Це репозиторій-форк **[Karnemorkon/liltts](https://github.com/Karnemorkon/liltts)** від [skypro1111/liltts](https://github.com/skypro1111/liltts) (пінований коміт `d8733ce1f804728e520334f62e468b21a3ba8883`): ядро `src/liltts` лишилося незмінним, а додано повний відтворюваний пайплайн 19-голосної української емоційної моделі — від підготовки даних і GAN-донавчання з `--resume` до ONNX-експорту, Gradio-інтерфейсу та статичного WASM-демо.

Модель — нейронний генератор мовлення **SmallFlow + Vocos** (рецепт v2: Looped Transformer акустика з `style_film` і `prosody_focus`, `SmallFlowDecoder` + GAN-донавчений вокодер **Vocos `384x8`**, 24 кГц, ~16.82M параметрів у повній `inference.pt`).

**Ваги й демо:** [HF Model `Morkon/liltts-19-voices-emotional-tts`](https://huggingface.co/Morkon/liltts-19-voices-emotional-tts) · [HF Static WASM Space](https://huggingface.co/spaces/Morkon/liltts-19-voices-emotional-tts-static). Ваги та датасети **не лежать у цьому git-репозиторії**.

**19 голосів** у фіксованому порядку:
- **2 базові емоційні голоси** `Siren` (ж) і `Boyd` (ч) — з датасету [skypro1111/ukrainian_emotional_dataset](https://huggingface.co/datasets/skypro1111/ukrainian_emotional_dataset) (**CC BY 4.0**) і ваг `skypro1111/liltts` (**MIT**), донавчені на емоційних міксах та логічному наголосі;
- **17 нових тембрів** — отримані перенесенням тембру **OpenVoice V2 (MIT, `tau = 0.3`, watermark вимкнено)** з вектора `tgt_se` (середнє по 30 кліпах референсу) на емоційні майстер-рендери `Siren` або `Boyd`. Референси тембру підготовлені з дикторських записів [Mozilla Common Voice 27.0 — Ukrainian](https://commonvoice.mozilla.org/) (**CC0-1.0**, реліз 2026-09-11) через очищення `ffmpeg` і клонування голосів у **HolosTTS** з озвученням текстів фраз із `ukrainian_emotional_dataset` (**CC BY 4.0**). Аудіо HolosTTS слугувало **виключно референсами тембру** — воно **не входить у навчальні аудіоцілі** моделі. Детальний ланцюг — у [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md).

Демо, яке працює прямо у браузері (без сервера): **[Morkon/liltts-19-voices-emotional-tts-static](https://huggingface.co/spaces/Morkon/liltts-19-voices-emotional-tts-static)**.

## Голоси (19)

`Siren`, `Boyd`, `alt`, `mezzo_warm`, `mezzo_sharp`, `soprano_bright`, `bass_deep`, `tenor_drama`, `tenor_bright`, `girl`, `boy`, `child_young`, `child_older`, `female_young`, `female_mature`, `female_old`, `male_young`, `male_mature`, `male_old`.

| Голос | Стать | Опис тембру | Майстер просодії (OpenVoice) |
|---|---|---|---|
| `Siren` | ж | базовий майстер-голос liltts (емоційний) | майстер Siren |
| `Boyd` | ч | базовий майстер-голос liltts (емоційний) | майстер Boyd |
| `alt` | ж | альт — глибокий, владний, стриманий | Siren |
| `mezzo_warm` | ж | мецо-сопрано — теплий, фактурний (оповідачка, мати) | Siren |
| `mezzo_sharp` | ж | мецо-сопрано — чіткий, рішучий (героїня, детективка) | Siren |
| `soprano_bright` | ж | сопрано — яскравий, дзвінкий, жвавий | Siren |
| `bass_deep` | ч | бас — глибокий, владний, резонансний | Boyd |
| `tenor_drama` | ч | тенор — напружений, драматичний | Boyd |
| `tenor_bright` | ч | тенор — яскравий, дзвінкий, жвавий | Boyd |
| `girl` | ж | дівчинка (9–11 років), дзвінка | Siren |
| `boy` | ч | хлопчик (9–11 років), живий | Boyd |
| `child_young` | ж | дитячий молодший (7–9), жіночий | Siren |
| `child_older` | ч | дитячий старший (11–13), чоловічий | Boyd |
| `female_young` | ж | жіночий, молодий (20–28) | Siren |
| `female_mature` | ж | жіночий, зрілий (38–50) | Siren |
| `female_old` | ж | жіночий старший (60–75) | Siren |
| `male_young` | ч | чоловічий, молодий (22–28) | Boyd |
| `male_mature` | ч | чоловічий, зрілий (35–48) | Boyd |
| `male_old` | ч | чоловічий старший (60–72) | Boyd |

## Емоції (12 тегів + нейтральна, мікс вагами `[-1, 1]`)

Теги: `excited` (захват), `angry` (злість), `happy` (радість), `annoyed` (роздратування), `sad` (сум), `surprised` (подив), `thoughtful` (задума), `curious` (цікавість), `whispers` (шепіт), `shouting` (крик), `sarcastic` (сарказм), `laughing` (сміх).

- Одна емоція: `style="happy"` (`нейтральна`/`neutral` — без емоційного тега).
- Мікс: `style={"happy": 0.7, "whispers": 0.6, "excited": -0.4}` — додатні ваги додають риси емоції, від'ємні (`-1..0`) їх прибирають. Працює і в PyTorch, і в ONNX (`style_weights`).
- Пресети міксів у `tts_engine.MIX_PRESETS`: `злість + шепіт`, `ніжний шепіт`, `іронічний сум`, `спокійна радість`, `радісний подив`, `задума з сумом`, `жартівливий сміх`.

## Артефакти репозиторію

- `inference.pt` — повний inference-чекпоінт PyTorch із нейронним генератором (`waveform_method: "neural"`, `flow_head: true`, `flow_small: true`, ~16.82M параметрів: акустика + SmallFlow + Vocos GAN). Призначений для синтезу й ONNX-експорту.
- `model.onnx` — експортований ONNX-граф повної моделі (`opset 17`, ~74 МБ) для швидкого синтезу на CPU та WASM.
- `model.json` — метадані ONNX-графа, які автоматично створює `liltts export-onnx` (`voices`, `styles`, `symbols`, `sample_rate`, `max_tokens`, `max_frames`, `inputs`, `outputs`, `speed_per_symbol`, `frontend_fingerprint`). Файл обов'язково тримайте поруч із `model.onnx` — його читає `tts_engine.py` і браузерний рушій.
- `tts_engine.py` — готовий потокобезпечний рушій-обгортка (`TTSEngine`) для синтезу в PyTorch і ONNX однаковим API.
- `config.json` — архітектурний конфіг тренування `liltts` (`liltts.config.Config` для `data_v2`, 19 голосів, 12 стилів). Це **не** браузерний конфіг статичного WASM-демо (браузерний лежить у Space `liltts-19-voices-emotional-tts-static` як `model/config.json`).
- `acoustic.pt` — акустичний контейнер **source-filter** (створений командою `liltts container`, ~4.81M параметрів). У ньому **немає** нейронних SmallFlow/Vocos стадій: це проміжний контейнер для донавчання акустики чи подальшої збірки через `scripts/attach_generator.py`, а **не** готовий файл для `load_checkpoint` + `speak` чи ONNX-синтезу. Для звичайного синтезу використовуйте `inference.pt` або `model.onnx`.
- `THIRD_PARTY_LICENSES.md` — повна таблиця сторонніх компонентів, ліцензій і обов'язкової атрибуції.

## Встановлення (Linux, Python 3.10+ / 3.13)

Код `liltts` встановлюється з GitHub (публічного пакета на PyPI немає). Ядро модель тренувалася на коміті `d8733ce1f804728e520334f62e468b21a3ba8883`; цей форк зберігає його незмінним і додає інструменти v2. Файл `tts_engine.py` імпортує пакет `liltts` — сам по собі склонований репозиторій без встановленого `liltts` не запуститься.

> **Примітка про PyTorch:** у `pyproject.toml` коміту `d8733ce1` зазначено `torch>=2.9`, водночас ця модель перевірена на практиці на CPU також із `torch 2.5.1+cpu`. Щоб `pip` не перевстановлював вам вже встановлений PyTorch на велику CUDA-збірку, пакет `liltts` встановлюється з прапорцем `--no-deps`, а його реальні залежності встановлюються окремо.

```bash
# 1) PyTorch для CPU (або встановіть свою CUDA-збірку з pytorch.org)
pip install "torch>=2.5" --index-url https://download.pytorch.org/whl/cpu

# 2) Код цього форку (ядро = d8733ce), без автоматичного перевстановлення torch
pip install --no-deps "git+https://github.com/Karnemorkon/liltts.git@main"

# 3) Залежності фронтенду та інференсу (залежно від потреб)
pip install numpy soundfile num2words "ukrainian-word-stress>=2.1" "onnxruntime>=1.17"
# (лише для `test_tts_web.py` додатково `pip install "gradio>=6.0"`; якщо самостійно експортуватимете ONNX із .pt — `pip install onnx`)

# 4) Скачати ваги моделі з HF і покласти поруч із tts_engine.py
git lfs install
git clone https://huggingface.co/Morkon/liltts-19-voices-emotional-tts
cp liltts-19-voices-emotional-tts/{inference.pt,model.onnx,model.json,config.json,SHA256SUMS} .
```

### Наголоси: Stanza чи чистий словник (важливо при першому запуску)

`liltts` автоматично ставить наголоси через `ukrainian-word-stress` (2.1.0, **MIT**). Цей пакет має залежності `stanza` (код **Apache-2.0**) і `marisa-trie`. Поведінка залежить від того, чи встановлений `stanza`:

1. **Якщо `stanza` встановлена** (типово — ставиться разом із `ukrainian-word-stress`): `liltts` створює `Stressifier(stress_symbol="ˈ", on_ambiguity="first")` з типовим `disambiguation=Auto`, тобто використовує `stanza.Pipeline('uk', processors='tokenize,pos,mwt', download_method=REUSE_RESOURCES)`. Через `REUSE_RESOURCES` Stanza **не скачує моделі сама** — їх треба один раз підготувати на машині з інтернетом:
   ```bash
   python -c "import stanza; stanza.download('uk', processors='tokenize,pos,mwt')"
   ```
   Моделі ляжуть у `~/stanza_resources` (стандартна тека Stanza). Для власного шляху задайте змінну середовища `STANZA_RESOURCES_DIR` (і на машині завантаження, і при інференсі). `tts_engine.py` автоматично бере `STANZA_RESOURCES_DIR` із середовища, або локальну теку `stanza_resources/` поруч із `tts_engine.py`, або `~/stanza_resources`.
2. **Без Stanza (словниковий режим, як у браузері):** видаліть пакет `stanza` (`pip uninstall -y stanza`). Тоді `ukrainian-word-stress` автоматично переходить у чисто словниковий режим (`marisa-trie`, без NLP-пайплайна): 98.7% форм мають одне наголошення, а для омонімів (`за́мок` / `замо́к`) береться перше словникове значення (`on_ambiguity="first"`).
3. У будь-якому режимі можна писати наголоси вручну прямо в тексті. Найпростіше — поставити комбінований акут U+0301 (або знак `´`) **одразу після наголошеної голосної**: `за́мок` (з наголосом на `а` — засувка, замок-скоба) проти `замо́к` (з наголосом на `о` — будівля, castle). Також працює символ `ˈ` (U+02C8) безпосередньо перед наголошеною голосною (`заˈмок`) або одразу після неї (`замоˈк`) — усі ці варіанти перевірені на фактичному виході фронтенду `liltts`. Задані в тексті наголоси автоматика не змінює.

## Швидкий старт — Python (через `tts_engine.py`)

```python
import soundfile as sf
from tts_engine import TTSEngine, BACKEND_ONNX, BACKEND_PT, MIX_PRESETS

# ckpt — PyTorch inference.pt; onnx_path — model.onnx (model.json підхоплюється поруч автоматично)
# Якщо inference.pt, model.onnx і model.json лежать поруч із tts_engine.py, можна просто TTSEngine()
engine = TTSEngine(ckpt="inference.pt", onnx_path="model.onnx")
print("Доступні рушії:", engine.available_backends())

# 1) Швидкий синтез через ONNX на CPU, одна емоція
sr, audio = engine.synthesize(
    BACKEND_ONNX,
    "Привіт! Я так рада тебе бачити!",
    voice="mezzo_warm",
    style="happy",
    style_strength=1.2,
    speed=1.0,
)
sf.write("hello_onnx.wav", audio, sr)

# 2) Мікс емоцій (працює і в ONNX, і в PyTorch; ваги від -1 до +1)
sr, audio = engine.synthesize(
    BACKEND_ONNX,
    "Ну звісно, ти завжди так робиш… просто чудово.",
    voice="mezzo_sharp",
    style={"sarcastic": 0.9, "annoyed": 0.5, "happy": -0.3},
    style_strength=1.3,
    speed=1.0,
)
sf.write("mix_onnx.wav", audio, sr)

# 3) PyTorch (inference.pt): логічний наголос *слово*, темп у тегах, seed і focus_strength
sr, audio = engine.synthesize(
    BACKEND_PT,
    "Ти *справді* думаєш, що я це зроблю?! [speed=0.85]Ну тоді тримайся.[/speed]",
    voice="bass_deep",
    style={"angry": 0.9, "shouting": 0.4},
    style_strength=1.4,
    speed=1.0,
    focus_strength=None,  # авто: 1.5 при наявності *слово*, 1.0 без нього; або число 0.0–3.0
    seed=42,              # відтворюваний семпл шуму flow у PyTorch
    pitch_shift=0.0,      # у півтонах (відносно бази голосу; діапазон залежить від export/speak)
    pitch_range=1.0,      # широта інтонації
)
sf.write("drama_pt.wav", audio, sr)
```

`synthesize(...)` повертає кортеж `(sample_rate, np.ndarray)` (`sample_rate` = 24000 Гц, `audio` — `float32` одновимірний масив піків до ~0.99). Параметри `voice` за замовчуванням беруться зі списку моделі (`Siren`, `mezzo_warm`, …); повний список можна отримати через `engine.voices_for(BACKEND_ONNX)`.

### Що працює в ONNX, а що лише в PyTorch

| Можливість | PyTorch (`inference.pt`) | ONNX (`model.onnx` через `tts_engine.py`) | Браузерне WASM-демо (`Static Space`) |
|---|---|---|---|
| Одна емоція (`"happy"` / `"нейтральна"`) | Так | Так | Так |
| Мікс емоцій вагами `-1..1` (`{tag: weight}`) | Так (`style` словником чи рядком `"angry:0.9,whispers:0.9"`) | Так (`style` словником → `style_weights`) | Так (кнопки емоцій / повзунки міксу → `style_weights`) |
| `style_strength`, `speed`, `pitch_shift`, `pitch_range` | Так | Так | `style_strength`, `speed` (pitch фіксований 0/1 в UI) |
| Сміх `ха-ха-ха` у тексті | Так | Так | Так |
| Ручні наголоси `ˈ` / `´` у тексті | Так | Так (через фронтенд `liltts.ukrainian`) | Так (кнопка «´ наголос» / знак акценту після голосної) |
| Ручні теги `[speed=0.8]…[/speed]` | Так | У `tts_engine.py` знімаються без зміни локального темпу (темп = параметр `speed`) | Так — передаються покадровим вектором `speed` (`speed_per_symbol: true`) |
| Ручний логічний наголос `*слово*` і `focus_strength` | Так (`prosody_focus` / focus scorer) | Ні (ONNX-граф не має входу `focus`; `tts_engine.py` ігнорує `focus_strength`) | Ні |
| `seed` (повторюваність випадкового шуму flow) | Так | Не впливає: у графі шум генерується з фіксованим насінням `mel_stage.seed` (синтез детермінований) | Аналогічно — фіксований генератор у графі |

Якщо потрібен прямий виклик `liltts` без обгортки `tts_engine.py` (PyTorch):

```python
import soundfile as sf
from liltts.checkpoint import load_checkpoint
from liltts.speak import speak

model = load_checkpoint("inference.pt", device="cpu")
audio, _ = speak(
    model, "Привіт, це тест української мови.", "Boyd",
    style={"thoughtful": 0.6, "sad": 0.2}, style_strength=1.1, speed=1.0, seed=7,
)
sf.write("direct_liltts.wav", audio, model.config.sampling_rate_hz)
```

## Запуск веб-інтерфейсу (Gradio, локально)

Скрипт `test_tts_web.py` (доданий у цей репозиторій поруч із `tts_engine.py`) підіймає веб-інтерфейс із вибором 19 голосів, 12 повзунками міксу з пресетами, вибором рушія ONNX/PyTorch, `style_strength`, `speed`, `focus_strength` і `seed`:

```bash
pip install "gradio>=6.0"
export LILTTS_CKPT="$PWD/inference.pt"
export LILTTS_ONNX="$PWD/model.onnx"
python test_tts_web.py   # відкриє http://0.0.0.0:7860
```

Для інтерактивного браузерного демо без Python-сервера відкрийте [HF Static Space](https://huggingface.co/spaces/Morkon/liltts-19-voices-emotional-tts-static): модель виконується 100% локально у вашому браузері через ONNX Runtime Web (WASM), текст нікуди не надсилається.

## Перевірка цілісності артефактів (SHA-256)

У репозиторії лежить файл `SHA256SUMS` з хешами всіх артефактів. Перевірити завантажені файли:

```bash
git lfs install
git clone https://huggingface.co/Morkon/liltts-19-voices-emotional-tts
cd liltts-19-voices-emotional-tts
sha256sum -c SHA256SUMS
```

Очікувані хеши (на момент релізу крок-3 моделі):

```
aabe6c15821d1fb94ad7ca4bef7bfe87d4872f2108ae5a38e9883397f404945b  inference.pt
0b0090ab52e87744e623c0a9cbe4cf4c2a68f6c3f919d94e76ca0942c02a5a98  model.onnx
56f144c67ccab7fc9071eafea8643e7217821d791f22c25473dc49ab9d1b589f  model.json
ed3f8e1bb7e3259f69c7019cff0343b82b6ada337bdb57f1efd6e0aec06d95a4  config.json
```

## Етап 3: донавчання генератора (усунення металевості/дзисцання)

Після етапів 1–2 (голова `head.pt` + SmallFlow `flow.pt`, крок 40000) проведено донавчання vocoder-генератора за рецептом автора `skypro1111/liltts` (`scripts/two_voices/run_v2.sh`, коміт `d8733ce1`):

- Крок 3 (Vocos GAN `384x8`): 15 000 кроків, `--mrd 0.5 --ssim 0 --gvar 0 --lr 1e-4 --bf16`, попередньо навчені дискримінатори `--critics` і ініціалізація `--vocoder-init` із базового Vocos (1М кроків).
- Додано повноцінне `--resume` (збереження стану кожні 250 кроків / 300 с у фоні, жорсткі лінки + дзеркало на Google Drive) через `scripts/patch_finetune_generator_resume.py` — навчання продовжується після перезапуску Colab-VM без втрати кроку.
- Фінальний крок: `held_out_mel = 0.6074` (перевірка на 200 утриманих кліпах), що вказує на покращення якості мел-спектра початкового 0.6180.
- Загальний крок моделі `step = 35000` (записаний у `model.json`).
- Кроки 4–5: `attach_generator.py` (збирання `inference.pt` з усіма 19 голосами одразу) + `liltts export-onnx` (`model.onnx`, `model.json`, `config.json`, `SHA256SUMS`).
- Всі ваги, артефакти й бекапи зберігаються в трьох місцях: Colab `/content/backups/`, Google Drive `holos-rvc-backups/`, локально `backups_colab/`.

## Структура форку та відтворення рецепту v2

| Шлях | Призначення |
|---|---|
| `src/liltts/`, `tests/`, `web/uk-frontend.js`, `web/player.js`, `tools/check_js_frontend.py` | Незмінене ядро апстріму `d8733ce` |
| `scripts/two_voices/run_v2.sh` | Авторський рецепт кроку 3 GAN (не змінювався) |
| `scripts/finetune_generator.py` | Той самий скрипт із втіленою латкою V3: виправлення `autocast(bfloat16)` для `vocoder.waveforms` на PyTorch 2.14 + `--resume`, `--resume-every`, `--resume-seconds`, фоновий атомарний `resume.pt`, hardlink і дзеркало на Drive. Математика/LR/seed не змінені; початковий патч зберігається в `tools/patch_finetune_generator_resume.py` |
| `scripts/attach_generator.py` | Збірка `inference.pt` із усіма 19 голосами одразу (`--flow`, `--head`, `flow_small`) |
| `scripts/build_liltts_data_v2.py`, `scripts/ov_convert_v2.py`, `scripts/extract_ov_se_v2.py`, `scripts/gen_laughter_masters.py`, `scripts/build_laughter_plan.py` | Підготовка `data_v2`, перенесення тембру OpenVoice V2, майстер-рендери сміху |
| `scripts/train_generator_v2.sh`, `scripts/bootstrap_new_colab.sh`, `scripts/{setup,prepare,prep_ov_main,prep_laugh_and_data,train}_v2_colab.sh`, `scripts/finish_onnx_v2.sh`, `scripts/backup_artifacts.sh` | Покроковий пайплайн Colab T4 (кроки 1–5), відновлення нової VM із бекапів, експорт ONNX |
| `tts_engine.py`, `test_tts_web.py`, `tts_cli.py`, `verify_project.py` | 19-голосний рушій синтезу PyTorch/ONNX, Gradio UI, CLI, перевірка проєкту |
| `web/index.html`, `web/worker.js`, `web/style.css`, `web/model/config.json` | Статичний WASM-демо на 19 голосів (браузерний конфіг `version: 35000-0b0090ab52e8`) |
| `tools/gradio_app.py` | Обгортка для запуску `build_interface()` на Hugging Face Space |
| `tools/smoke_export_gen.py` | Відтворюваний ONNX/PyTorch smoke-тест на завантажених артефактах |
| `SHA256SUMS`, `THIRD_PARTY_LICENSES.md` | Контрольні суми фінального експорту та повна атрибуція |

Порядок відтворення: `scripts/setup_colab_v2.sh` → `scripts/prepare_v2_colab.sh` → `scripts/prep_ov_main_v2.sh` → `scripts/build_liltts_data_v2.py` → `scripts/train_generator_v2.sh` (кроки 1–5; крок 3 викликає `scripts/two_voices/run_v2.sh` із латкою V3). Після експорту перевірте `sha256sum -c SHA256SUMS` і `tools/smoke_export_gen.py --dir <тека з артефактами>`.

### Тести

```bash
python -m pytest -q                              # апстрімний набір + tests/test_fork_19voices.py
(cd web && node --test tests/*.test.js)          # фронтенд (19 голосів)
python tools/check_js_frontend.py texts/...      # збіжність JS і Python фонемізаторів
```

## Відомі акустичні обмеження

- На окремих довгих або емоційно насичених фразах можуть з'являтися епізодична амплітудна модуляція (ефект «хорусу») і наближена до англійської вимова `/р/` (картавлення). Це особливість поточних навчених ваг (успадкована від акустичних навчальних рендерів), а не помилка фронтенду чи розгортання: набір із 116 символів і `frontend_fingerprint=329a4ba0…` збігаються між Python і JS, а ONNX і PyTorch дають побітово ідентичний сигнал.

## Ліцензії та атрибуція

- Код цього GitHub-форку — **Apache-2.0** (`LICENSE`, `NOTICE`), як і код `skypro1111/liltts`. У HF Model окреме поле `license: mit` стосується **ваг** моделі (похідної від ваг `skypro1111/liltts`, MIT). Навчання й походження голосів використовують матеріали під **CC BY 4.0**, тому для похідних записів, датасету й атрибуції діють вимоги **CC BY 4.0**.

| Компонент | Ліцензія | Атрибуція / джерело |
|-----------|----------|---------------------|
| Код `liltts` | Apache-2.0 | [skypro1111/liltts](https://github.com/skypro1111/liltts) |
| Базові ваги `liltts` і похідні ваги моделі (`inference.pt`, `model.onnx`) | MIT (ваги) | Похідна від [skypro1111/liltts](https://huggingface.co/skypro1111/liltts) |
| Голоси Siren/Boyd, записи й емоційні тексти `ukrainian_emotional_dataset` (а також тексти фраз для референсів) | **CC BY 4.0** | **Ukrainian Emotional Dataset (`skypro1111/ukrainian_emotional_dataset`), автор `skypro1111`**, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Матеріали змінено: донавчання, перенесення тембру OpenVoice V2, експорт ONNX |
| OpenVoice V2 (перенесення тембру 17 нових голосів) | MIT | [myshell-ai/OpenVoice](https://github.com/myshell-ai/OpenVoice), [OpenVoiceV2](https://huggingface.co/myshell-ai/OpenVoiceV2) |
| Вихідні дикторські записи для референсів тембру 17 нових голосів | **CC0-1.0** | [Mozilla Common Voice Scripted Speech 27.0 — Ukrainian](https://commonvoice.mozilla.org/) (реліз 2026-09-11, Public Domain Dedication). Змінено: очищення/нормалізація `ffmpeg`, клонування для референсів у HolosTTS (`holos-tts-core 0.9.2`), перенесення тембру OpenVoice V2 |
| Інструмент проміжного клонування референсів HolosTTS (`holos-tts-core 0.9.2`) | Інструмент клонування; його код і ваги не входять у модель і не поширюються з нею | Використовувався лише для створення проміжних референсів тембру; аудіо HolosTTS не є навчальними цілями моделі |
| Текстовий фронтенд: `ukrainian-word-stress` 2.1.0 | MIT | [lang-uk/ukrainian-word-stress](https://github.com/lang-uk/ukrainian-word-stress) (словник `stress.bin.gz` у Static Space — його похідний у MIT) |
| `marisa-trie` 1.4.2 (залежність словника) | MIT AND (BSD-2-Clause OR LGPL-2.1-or-later) | [pytries/marisa-trie](https://github.com/pytries/marisa-trie) |
| Stanza (залежність `ukrainian-word-stress` для розрізнення омонімів на Python; у браузері не використовується) | Код Apache-2.0 (моделі Stanza — за ліцензіями авторів моделей Stanza) | [stanfordnlp/stanza](https://github.com/stanfordnlp/stanza); моделі й код у ваги TTS не входять |
| ONNX Runtime (`model.onnx`, рантайм) | MIT | [onnxruntime](https://github.com/microsoft/onnxruntime) |

Повна довідка з усіма компонентами контролю якості, фронтенду та правилами атрибуції — у файлі [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md).
