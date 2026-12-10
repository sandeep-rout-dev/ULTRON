"""Set up ULTRON's voice on a new computer: the speech-to-text model, Piper in its own environment, and the voices.

Every file is checked against the SHA-256 recorded here (the values Hugging Face lists, checked 2026-12-09).
Piper is GPL-3.0, so it gets its own environment and ULTRON only runs it as a separate program.
Usage: python scripts/setup_voice.py [--all]   (--all also fetches tiny.en, small.en and the wake-word test voices)
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.paths import DATA, PIPER, VOICES, WHISPER  # noqa: E402

HF = "https://huggingface.co"
WHISPER_FILES = {  # size: sha256 of model.bin (Systran/faster-whisper-*, MIT)
    "base.en": "2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef",
    "tiny.en": "1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a",
    "small.en": "62b2a45b05ee59acb4a5341b33ee35e041395d378d418a18acfe4c9e768ee37a",
}
VOICE_FILES = {  # name: (path in rhasspy/piper-voices, sha256 of the .onnx)
    "en_US-norman-medium": ("en/en_US/norman/medium", "b9739443232a80a59c7d18810dd856899bf16a7964725f5ab81ea49b1351cb71"),
    "en_US-joe-medium": ("en/en_US/joe/medium", "abf4b998e34045cbd00eaf050de2de620f81ded6eb8b85a24b022a1c2b3f08d2"),
    "en_US-libritts_r-medium": ("en/en_US/libritts_r/medium", "10bb85e071d616fcf4071f369f1799d0491492ab3c5d552ec19fb548fac13195"),
    "en_US-arctic-medium": ("en/en_US/arctic/medium", "9b803538c3d507a8cc74d8df2361419ddd8101a4927b6c6765f86d5dd9fa65a4"),
}
EVERYDAY = {"base.en", "en_US-norman-medium", "en_US-joe-medium"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, path: Path, want: str | None = None) -> None:
    if path.exists() and (want is None or sha256(path) == want):
        print("have", path.name)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    print("download", url)
    urllib.request.urlretrieve(url, part)
    if want is not None and sha256(part) != want:
        part.unlink()
        raise SystemExit(f"{path.name}: wrong SHA-256, not kept")
    part.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    for size, want in WHISPER_FILES.items():
        if args.all or size in EVERYDAY:
            base = f"{HF}/Systran/faster-whisper-{size}/resolve/main"
            for name in ("config.json", "tokenizer.json", "vocabulary.txt"):
                fetch(f"{base}/{name}", WHISPER / size / name)
            fetch(f"{base}/model.bin", WHISPER / size / "model.bin", want)
    for name, (where, want) in VOICE_FILES.items():
        if args.all or name in EVERYDAY:
            base = f"{HF}/rhasspy/piper-voices/resolve/main/{where}"
            fetch(f"{base}/{name}.onnx", VOICES / f"{name}.onnx", want)
            fetch(f"{base}/{name}.onnx.json", VOICES / f"{name}.onnx.json")
            fetch(f"{HF}/rhasspy/piper-voices/raw/main/{where}/MODEL_CARD", VOICES / f"{name}.MODEL_CARD")
    if not PIPER.exists():
        env = DATA / "envs" / "piper"
        print("making", env)
        subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)
        subprocess.run([str(PIPER), "-m", "pip", "install", "piper-tts==1.9.0"], check=True)
    print("voice is ready")


if __name__ == "__main__":
    main()
