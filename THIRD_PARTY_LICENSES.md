# Third-party licenses / Ліцензії компонентів (liltts v2 — 19 голосів)

## Основні компоненти моделі й даних

| Компонент | Джерело | Ліцензія | Обов’язки при поширенні / атрибуція |
|-----------|---------|----------|-------------------------------------|
| Код `liltts` (модель, фронтенд, тренер, ONNX-експорт, CLI) | https://github.com/skypro1111/liltts | **Apache-2.0** | Включити копію LICENSE, зберегти copyright/NOTICE. Ліцензія: https://github.com/skypro1111/liltts/blob/main/LICENSE |
| Ваги `skypro1111/liltts` (`liltts.pt`, `training/acoustic/inference.pt`, `training/flow.pt`, `training/head.pt`, `training/vocoder.pt`, `training/vocoder-pretrained.pt`, `training/vocoder-critics.pt`) і похідні натреновані ваги цієї моделі | https://huggingface.co/skypro1111/liltts | **MIT** (ваги `liltts`); записи й тексти датасету, на яких навчалися вихідні голоси, — **CC BY 4.0** | Зберегти copyright-нотацію й текст ліцензії MIT авторів `skypro1111/liltts`; для матеріалів із датасету та похідних від нього записів — атрибуція **CC BY 4.0** (див. нижче) |
| Емоційні тексти `texts/emotion.tsv` (план `masters_plan.jsonl`) | https://github.com/skypro1111/liltts/blob/main/texts/emotion.tsv | **Apache-2.0** | Вказати джерело `skypro1111/liltts` |
| Емоційний датасет (`ukrainian_emotional_dataset`) — записи голосів **Siren** та **Boyd**, емоційні тексти, `stressed_text` (replay Siren/Boyd і тексти фраз для референсів тембру) | https://huggingface.co/datasets/skypro1111/ukrainian_emotional_dataset | **CC BY 4.0** | **Атрибуція:** *Ukrainian Emotional Dataset (`skypro1111/ukrainian_emotional_dataset`), автор `skypro1111`, ліцензія CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).* Вказати, що матеріали були змінені/відібрані (відбір кліпів, озвучення клонованими голосами, перенесення тембру, навчання моделі) |
| Записи й майстер-рендери базових голосів **Siren / Boyd** (`liltts.pt` на текстах датасету, живі записи датасету, OpenVoice-конверсії цих рендерів) | `skypro1111/liltts` + `skypro1111/ukrainian_emotional_dataset` | Записи й тексти датасету: **CC BY 4.0**; ваги `liltts.pt`: **MIT** | Повна атрибуція `skypro1111` (CC BY 4.0, з посиланням на ліцензію й зазначенням змін) і зазначення використання ваг `skypro1111/liltts` (MIT) |
| **OpenVoice V2** (код і ваги `converter` — перенесення тембру на 17 нових голосів і сміх) | https://github.com/myshell-ai/OpenVoice , https://huggingface.co/myshell-ai/OpenVoiceV2 | **MIT** («Free Commercial Use») | Зберегти copyright-нотацію MyShell.ai (MIT). Watermark у цьому пайплайні вимкнено (`enable_watermark=False`) |
| **Референси тембру 17 нових голосів** (проміжні озвучення `test/*.wav` і по 30 кліпів на тембр у `test/refs_final/`) | Вихідні дикторські записи: **Mozilla Common Voice Scripted Speech 27.0 — Ukrainian** (реліз 2026-09-11, https://commonvoice.mozilla.org/ , https://huggingface.co/datasets/mozilla-foundation/common_voice_27_0). Тексти фраз для озвучення: **skypro1111/ukrainian_emotional_dataset** | Вихідні записи дикторів: **CC0-1.0** (CC0 1.0 Universal, Public Domain Dedication). Тексти фраз: **CC BY 4.0** | Багатоетапне походження (див. розділ «Походження тембрів» нижче): відбір записів Common Voice (CC0-1.0) за тембром і якістю → очищення від шуму та нормалізація через `ffmpeg` → повторний слуховий відбір → клонування голосів у HolosTTS і синтез фраз із текстів `ukrainian_emotional_dataset` → повторне очищення й нормалізація → `test/refs_final/` (по 30 кліпів; пресет `bass_gravel` виключено, використано 17 тембрів). Атрибуція: *Mozilla Common Voice 27.0 — Ukrainian (CC0-1.0)* та *Ukrainian Emotional Dataset `skypro1111/ukrainian_emotional_dataset` (CC BY 4.0)* |
| Інструмент проміжного клонування голосів **HolosTTS** (`holos-tts-core 0.9.2`) | Застосунок HolosTTS (`holos-tts-core 0.9.2`, локальне середовище підготовки референсів) | Інструмент клонування (версія `holos-tts-core 0.9.2`), код і ваги якого **не входять** у модель і **не поширюються** разом із нею | Використовувався виключно для клонування й синтезу проміжних референсів тембру; його код і ваги не є частиною моделі, а згенеровані ним аудіо **не є навчальними аудіоцілями** (`data_v2`) |
| `ukrainian-word-stress` **2.1.0** (словник наголосів 2.9M словоформ для текстового фронтенду) | https://github.com/lang-uk/ukrainian-word-stress (lang-uk, Oleksiy Syvokon). Перевірено за метаданими встановленого пакета (`License-Expression: MIT`) | **MIT** | Не входить у ваги моделі; виконується на етапі текстового фронтенду при синтезі. Похідний словник для браузера `model/stress.bin.gz` (статичний WASM-демо у `web/`) також походить із цього словника (**MIT**). Зберегти LICENSE пакета (`MIT`) при поширенні оточення чи похідного словника |
| `marisa-trie` **1.4.2** (C++ trie та Python-обгортка для словника `ukrainian-word-stress`) | https://github.com/pytries/marisa-trie | **`MIT AND (BSD-2-Clause OR LGPL-2.1-or-later)`** (дослівно з `License-Expression` пакета 1.4.2) | Залежність `ukrainian-word-stress` на етапі фронтенду Python; у браузерному WASM використовується чистий JS/Python-формат `stress.bin.gz` без нативної бібліотеки marisa |
| Stanza **1.15.1** (залежність `ukrainian-word-stress >= 2.1`, `Requires: stanza>=1.7.0`) | https://github.com/stanfordnlp/stanza , https://stanfordnlp.github.io/stanza/ | Код: **Apache-2.0** (перевірено в метаданих `stanza 1.15.1`). Ліцензії завантажуваних NLP-моделей Stanza визначаються окремо автором моделей — див. https://stanfordnlp.github.io/stanza/ | Код і моделі Stanza **не входять** у ваги TTS-моделі чи ONNX-граф. Коли пакет `stanza` встановлений, `liltts` ініціалізує `Stressifier(stress_symbol=STRESS, on_ambiguity="first")` із типовим `disambiguation=Auto`, тобто використовує `stanza.Pipeline('uk', processors='tokenize,pos,mwt', download_method=REUSE_RESOURCES)`. У браузерному WASM--demо (`web/`) Stanza **не використовується** — там працює словниковий режим із `model/stress.bin.gz` (`on_ambiguity="first"`) |

### Інші залежності Python-рантайму (встановлюються у середовище користувача, у ваги моделі не входять)

- **PyTorch** (`torch`, https://pytorch.org/) — **BSD-3-Clause**; **ONNX Runtime** (`onnxruntime`, https://onnxruntime.ai/) — **MIT**; **ONNX** (`onnx`, https://onnx.ai/) — **Apache-2.0**.
- **NumPy** (`numpy`) — **BSD-3-Clause** (із компонентами 0BSD/MIT/Zlib/CC0-1.0 за метаданими пакета); **SoundFile** (`soundfile`, https://python-soundfile.readthedocs.io/) — **BSD-3-Clause** (libsndfile — LGPL-2.1+).
- **`num2words`** (вимовляння числівників українською у фронтенді) — **LGPL** (https://github.com/savoirfairelinux/num2words); **`regex`** — Apache-2.0 / CNRI-Python (див. LICENSE пакета).
- **Gradio** (веб-інтерфейс `test_tts_web.py`, https://gradio.app/) — **Apache-2.0**; **FastAPI** — **MIT**; **`huggingface_hub`** — **Apache-2.0**.

## Компоненти контролю якості й попередньої обробки (не входять у ваги TTS-моделі)

- **Faster-Whisper** (код MIT) і ваги **Systran/faster-whisper-small** (MIT, https://huggingface.co/Systran/faster-whisper-small) — обчислення Character Error Rate (CER) синтезованих конверсій для відбору якості.
- **SpeechBrain** (Apache-2.0) і **ECAPA-TDNN `speechbrain/spkrec-ecapa-voxceleb`** (Apache-2.0, https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) — косинусна схожість тембрів (ECAPA cosine) для контролю якості тембру.
- **ffmpeg** (LGPL-2.1+ / GPL-2.0+ залежно від збірки — https://ffmpeg.org/license.html) — очищення від шуму, обрізка, фільтрація та нормалізація гучності референсних аудіо при підготовці тембрів. Виконується як зовнішній інструмент під час підготовки даних; його код у модель не входить.
- **librosa / pyin** (ISC) — трекінг тону (F0) при вилученні акустичних ознак `liltts prepare`.
- **soxr** (LGPL-2.1) — високоякісний ресемплінг сигналів у 24 кГц.

## Список 19 голосів і походження тембрів

- **Базові голоси (2):**
  - `Siren` (ж) — майстер-голос `skypro1111/liltts` (записи `skypro1111/ukrainian_emotional_dataset`: **CC BY 4.0**, ваги `liltts`: **MIT**).
  - `Boyd` (ч) — майстер-голос `skypro1111/liltts` (записи `skypro1111/ukrainian_emotional_dataset`: **CC BY 4.0**, ваги `liltts`: **MIT**).
- **Нові голоси (17):** отримані методом перенесення тембру через **OpenVoice V2 (MIT, `tau = 0.3`, `enable_watermark=False`)**. Для кожного тембру вектор мовця `tgt_se` обчислений як середнє ембеддінгів `ref_enc` по **30 кліпах** із `test/refs_final/<id>/` (скрипт `scripts/extract_ov_se_v2.py`).
  Повний багатоетапний ланцюг створення цих 30 кліпів на кожен тембр:
  1. **Вихідні записи дикторів:** Mozilla Common Voice Scripted Speech **27.0 — Ukrainian** (реліз **2026-09-11**, ліцензія **CC0-1.0**).
  2. **Відбір і первинна обробка референсів (агент OpenCode + `ffmpeg`):** AI-агент OpenCode відбирав близькі за тоном і менш засмічені дикторські записи, проводилося прослуховування та слуховий відбір; через **`ffmpeg`** виконано нормалізацію, прибирання шумів тощо; після чого проведено повторне прослуховування й остаточний відбір чистих референсів.
  3. **Клонування й синтез у HolosTTS:** із отриманих очищених референсів у **HolosTTS (`holos-tts-core 0.9.2`)** клоновано голоси та озвучено ними фрази з набору текстів датасету автора `liltts` (`test/тексти для аудіо.txt`, 100 рядків; фрази з `skypro1111/ukrainian_emotional_dataset`, **CC BY 4.0**).
  4. **Повторне очищення й відбір кліпів:** отримані 18 довгих файлів `test/*.wav` знову очищено та нормалізовано, після чого з них відібрано по **30 кліпах** на тембр у `test/refs_final/<id>/` (`test/refs_final/voice_map.json`).
  5. **Перенесення на майстер-рендери Siren/Boyd:** ці 30 кліпів слугували виключно референсами тембру (`tgt_se`). Просодія, емоційне забарвлення й вихідний аудіосигнал для конвертації OpenVoice V2 надходять від майстер-рендерів `Siren` (для 9 жіночих тембрів) або `Boyd` (для 8 чоловічих тембрів), згенерованих `liltts.pt` на основі `ukrainian_emotional_dataset` (**CC BY 4.0**) і текстів `emotion.tsv` (**Apache-2.0**).
  - Жіночі (9): `alt`, `mezzo_warm`, `mezzo_sharp`, `soprano_bright`, `girl`, `child_young`, `female_young`, `female_mature`, `female_old`
  - Чоловічі (8): `bass_deep`, `tenor_drama`, `tenor_bright`, `boy`, `child_older`, `male_young`, `male_mature`, `male_old`
  - Повний опис кожного тембру, медіанний F0 референсів і кількість відібраних кліпів (`selected: 30`) — у `test/refs_final/voice_map.json`.
  - Референси Siren/Boyd для OpenVoice (`src_se`) і цільові `tgt_se` збережені в `holos_refs_v2/se/`.

### Роль HolosTTS і межі використання його результатів

HolosTTS — це **інструмент клонування (версія `holos-tts-core 0.9.2`), код і ваги якого не входять у модель і не поширюються разом із нею**.

Аудіо, згенеровані HolosTTS (`test/*.wav` і нарізані з них `test/refs_final/**/*.wav`), використовувалися **виключно як проміжні референси тембру** для обчислення вектора мовця `tgt_se` у OpenVoice V2. Вони **не входять у навчальні аудіоцілі моделі (`data_v2`)** і не поширюються як навчальний корпус цієї моделі.

Навчальні аудіоцілі у `data_v2` складаються лише з:
- **конвертованих через OpenVoice V2 майстер-рендерів Siren/Boyd** (`origin`: `'OpenVoice V2 conversion of liltts masters'` — 2614 train, `'OpenVoice V2 written-laughter conversion'` — 306 train), які мають тембр цільового голосу й просодію/емоцію вихідного майстра Siren або Boyd;
- **прямих replay-записів `skypro1111/ukrainian_emotional_dataset`** (`origin`: `'skypro1111/ukrainian_emotional_dataset (replay)'` — 991 train; **CC BY 4.0**).

Старі ідентифікатори експериментальних голосів попереднього прогону (`v00`, `v04`, `v07`, `v14`) як окремі голоси у фінальну модель **не входять** (`bass_gravel` також виключено — `include: false` у `voice_map.json`).

## Відбір даних і походження у маніфестах

- Походження кожного кліпу збережено в полях `origin`, `source_id`, `source_license`, `source_voice_tag`, `reference_audio` у `data_v2/{train,validation,test}.jsonl` і `data_v2/{features,annotations}/*.jsonl` (поле `provenance.source_license` анотацій `liltts annotate`).
- Поле `reference_audio` вказує на репрезентативний перший кліп набору референсів (`test/refs_final/<id>/0000.wav`); фактичний вектор `tgt_se` обчислено як середнє по всіх **30 кліпах** відповідної папки `test/refs_final/<id>/`.
- У полі `source_license` для конвертованих OpenVoice V2 рядків записано точний рядок:
  `'Siren/Boyd & prompts CC BY 4.0; timbre refs Common Voice 27.0 UA CC0-1.0 (HolosTTS clone renders)'`
  а для replay-рядків — `'CC BY 4.0'` (з `origin: 'skypro1111/ukrainian_emotional_dataset (replay)'`).
- У `source_id` конвертованих рядків зазначено майстер-джерело просодії (`Siren` або `Boyd`).

## Обов'язкова атрибуція при поширенні моделі й результатів

При поширенні ваг моделі, ONNX-графа, демо-інтерфейсів або згенерованих цими вагами матеріалів, для яких застосовуються вимоги CC BY 4.0, зберігайте таку атрибуцію й посилання:

> Модель є похідною від [skypro1111/liltts](https://huggingface.co/skypro1111/liltts) (код Apache-2.0, ваги MIT) і використовує матеріали датасету [Ukrainian Emotional Dataset (`skypro1111/ukrainian_emotional_dataset`)](https://huggingface.co/datasets/skypro1111/ukrainian_emotional_dataset) автора **skypro1111** за ліцензією [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (матеріали змінено: відбір, донавчання, перенесення тембру OpenVoice V2, експорт у ONNX). Референси тембру 17 додаткових голосів підготовлено з дикторських записів [Mozilla Common Voice Scripted Speech 27.0 — Ukrainian](https://commonvoice.mozilla.org/) (**CC0-1.0**, змінено очищенням через ffmpeg, клонуванням у HolosTTS `holos-tts-core 0.9.2` і перенесенням тембру OpenVoice V2 MIT) з використанням текстів фраз із `ukrainian_emotional_dataset` (**CC BY 4.0**).

## Нотатка щодо відповідальності

Це технічна довідка про використані компоненти й атрибуцію, а не юридична консультація. Код `liltts` (**Apache-2.0**), ваги `liltts` та OpenVoice V2 (**MIT**) дозволяють комерційне використання за умови збереження відповідних ліцензійних нотаток. Вихідні дикторські записи для референсів тембру походять із **Mozilla Common Voice Scripted Speech 27.0 — Ukrainian** під **CC0 1.0 Universal** — публічне відмовлення від авторських прав (Public Domain Dedication) із резервною ліцензією, що не накладає обмежень на поширення чи комерційне використання. Записи датасету `ukrainian_emotional_dataset` (Siren/Boyd), тексти фраз із цього датасету та похідні від них матеріали поширюються з дотриманням **CC BY 4.0** (обов'язкова атрибуція `skypro1111`, посилання на https://creativecommons.org/licenses/by/4.0/ і зазначення внесених змін).
