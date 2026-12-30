# Changelog / Історія змін

> Форк: [Karnemorkon/liltts](https://github.com/Karnemorkon/liltts) · база: `skypro1111/liltts@d8733ce1f804728e520334f62e468b21a3ba8883`

## [v2.0.0] — 2026-12-30

Перший реліз форку: 19-голосна емоційна українська TTS за рецептом v2. Ядро `src/liltts/` (29 файлів) **незмінне** щодо апстріму; код форку лишається **Apache-2.0**, ваги — **MIT**.

### Додано поверх апстріму
- **Пайплайн v2 (Colab T4, кроки 1–5)** з відтворюваним рецептом: підготовка даних, перенесення тембрів OpenVoice V2, GAN-донавчання Vocos, збірка 19 голосів, ONNX-експорт (`scripts/*.sh`, `scripts/*.py`, `tools/patch_finetune_generator_resume.py`).
- **Відновлюваний GAN**: у `scripts/finetune_generator.py` втілено V3-патч (`--resume`, `--resume-every`, `--resume-seconds`, fp32 `autocast("cuda", enabled=False)` для `vocoder.waveforms`, атомарний фоновий запис `gan/resume.pt`, hardlink і дзеркало на Drive); математика, LR і seed не змінено.
- **Інференс і UI**: 19-голосний `tts_engine.py` (PyTorch/ONNX, 12 емоцій-міксів `[-1,1]`, пресети, `style_strength`, `speed`, `focus_strength`, `seed`), `tts_cli.py`, `test_tts_web.py`, `tools/gradio_app.py`, `verify_project.py`.
- **Статичний WASM-демо** `web/` із `web/model/config.json` (`35000-0b0090ab52e8`, 19 голосів, 12 стилів, 116 символів, 24 кГц) та адаптованими `web/tests/`.
- **Перевірки й атрибуція**: `SHA256SUMS`, `tools/smoke_export_gen.py`, `tests/test_fork_19voices.py`, `THIRD_PARTY_LICENSES.md`, `NOTICE`; оригінальні README збережено як `docs/README.upstream.md` і `docs/README.upstream.uk.md`; власні `README.md`/`README.uk.md` переписано під форк.
- **CI**: `.github/workflows/ci.yml` (швидкі перевірки форку, синтаксис Python/Shell, `node --test web/tests/*.test.js`).

### Ваги й демо (окремо від git)
- [HF Model `Morkon/liltts-19-voices-emotional-tts`](https://huggingface.co/Morkon/liltts-19-voices-emotional-tts)
- [HF Static Space `Morkon/liltts-19-voices-emotional-tts-static`](https://huggingface.co/spaces/Morkon/liltts-19-voices-emotional-tts-static)

### Контрольні суми фінального експорту
```
aabe6c15821d1fb94ad7ca4bef7bfe87d4872f2108ae5a38e9883397f404945b  inference.pt
0b0090ab52e87744e623c0a9cbe4cf4c2a68f6c3f919d94e76ca0942c02a5a98  model.onnx
56f144c67ccab7fc9071eafea8643e7217821d791f22c25473dc49ab9d1b589f  model.json
ed3f8e1bb7e3259f69c7019cff0343b82b6ada337bdb57f1efd6e0aec06d95a4  config.json
```

### Відомі обмеження
Епізодичний хорус/модуляція та вимова «р» цієї моделі є властивістю ваг, а не фронтенду; рішення власника — залишити поточну модель. Деталі й мінімальне репро — в [issue #1](https://github.com/Karnemorkon/liltts/issues/1) та `README.uk.md`.
