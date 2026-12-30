"""Fork-level checks for the 19-voice Ukrainian emotional recipe (v2).

No model weights are needed: these tests verify the shipped configuration,
documentation, resumable GAN patch and attribution.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VOICES = [
    "Siren", "Boyd", "alt", "mezzo_warm", "mezzo_sharp", "soprano_bright",
    "bass_deep", "tenor_drama", "tenor_bright", "girl", "boy",
    "child_young", "child_older", "female_young", "female_mature", "female_old",
    "male_young", "male_mature", "male_old",
]
STYLES = ["happy", "excited", "laughing", "surprised", "curious", "thoughtful",
          "sad", "annoyed", "angry", "shouting", "sarcastic", "whispers"]


def test_engine_voice_order_and_styles():
    from tts_engine import GENDER_MAP, MIX_PRESETS, MIX_STYLES, VOICES as ENGINE_VOICES, VOICE_DESC

    assert ENGINE_VOICES == VOICES
    assert set(GENDER_MAP) == set(VOICES)
    assert set(VOICE_DESC) == set(VOICES)
    assert list(MIX_STYLES) == STYLES
    assert MIX_PRESETS and all(isinstance(weights, dict) for weights in MIX_PRESETS.values())


def test_browser_config_matches_fork():
    config = json.loads((ROOT / "web/model/config.json").read_text(encoding="utf-8"))
    assert config["voices"] == VOICES
    assert config["sample_rate"] == 24000
    assert len(config["symbols"]) == 116
    assert {"version", "inputs", "files", "symbols"} <= set(config)
    assert config["version"].startswith("35000-0b0090ab52e8")


def test_html_declares_same_voices():
    html = (ROOT / "web/index.html").read_text(encoding="utf-8")
    for voice in VOICES:
        assert f'["{voice}",' in html
    assert "bass_gravel" not in html


def test_checksums_cover_final_export():
    sums = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    assert [line.split()[1] for line in sums] == ["inference.pt", "model.onnx", "model.json", "config.json"]
    assert all(len(line.split()[0]) == 64 for line in sums)


def test_resumable_gan_patch_inlined():
    script = (ROOT / "scripts/finetune_generator.py").read_text(encoding="utf-8")
    patch = (ROOT / "tools/patch_finetune_generator_resume.py").read_text(encoding="utf-8")
    assert "# [LILTTS_RESUME_PATCH_V3]" in script
    for flag in ("--resume", "--resume-every", "--resume-seconds", "resume.pt", "enabled=False"):
        assert flag in script
        assert flag in patch


def test_docs_and_attribution():
    readme = (ROOT / "README.uk.md").read_text(encoding="utf-8")
    assert "Karnemorkon/liltts" in readme
    assert "d8733ce1f804728e520334f62e468b21a3ba8883" in readme
    assert "Mozilla Common Voice 27.0" in readme
    assert "OpenVoice V2" in readme
    assert "CC BY 4.0" in readme
    for name in VOICES:
        assert name in readme

    licenses = (ROOT / "THIRD_PARTY_LICENSES.md").read_text(encoding="utf-8")
    for required in ("Apache", "MIT", "CC BY 4.0", "CC0-1.0", "OpenVoice", "Common Voice"):
        assert required in licenses

    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "Karnemorkon/liltts" in notice
    assert "Apache License 2.0" in notice
    assert (ROOT / "docs/README.upstream.md").is_file()
    assert (ROOT / "docs/README.upstream.uk.md").is_file()


def test_no_private_paths_in_scripts():
    home = str(Path.home())
    private_lan = re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or ".git" in path.parts or "__pycache__" in path.parts:
            continue
        if path.suffix not in {".py", ".sh", ".js", ".html", ".md"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert home not in text, path
        assert private_lan.search(text) is None, path
        assert "id_ed25519" not in text, path
        assert "root@" not in text, path
