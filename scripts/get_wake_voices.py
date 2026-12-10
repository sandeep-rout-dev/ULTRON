"""Download the extra Piper voices used for wake-word v2 practice, checked against Hugging Face's SHA-256.

Only voices whose model cards give a license that allows any use were chosen (checked 2026-12-11).
None of them is a voice of the frozen wake-word test (Windows voices, CMU arctic, held-out libritts_r).
Usage: python scripts/get_wake_voices.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.paths import VOICES  # noqa: E402

HF = "https://huggingface.co/rhasspy/piper-voices"
WAKE_VOICES = {   # name: (path, license from its model card)
    "en_GB-vctk-medium": ("en/en_GB/vctk/medium", "CC BY 4.0, 109 speakers"),
    "en_GB-aru-medium": ("en/en_GB/aru/medium", "CC BY 4.0, 12 speakers"),
    "en_GB-alba-medium": ("en/en_GB/alba/medium", "CC BY 4.0"),
    "en_GB-cori-medium": ("en/en_GB/cori/medium", "CC BY 4.0"),
    "en_GB-northern_english_male-medium": ("en/en_GB/northern_english_male/medium", "CC BY-SA 4.0"),
    "en_GB-southern_english_female-low": ("en/en_GB/southern_english_female/low", "CC BY-SA 4.0"),
    "en_US-john-medium": ("en/en_US/john/medium", "public domain"),
    "en_US-bryce-medium": ("en/en_US/bryce/medium", "public domain"),
    "en_US-kristin-medium": ("en/en_US/kristin/medium", "public domain"),
    "en_US-kathleen-low": ("en/en_US/kathleen/low", "CC0"),
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    for name, (where, lic) in WAKE_VOICES.items():
        tree = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/models/rhasspy/piper-voices/tree/main/{where}").read())
        want = next(x["lfs"]["oid"] for x in tree if x["path"].endswith(f"{name}.onnx"))
        onnx = VOICES / f"{name}.onnx"
        if not onnx.exists() or sha256(onnx) != want:
            urllib.request.urlretrieve(f"{HF}/resolve/main/{where}/{name}.onnx", onnx)
            if sha256(onnx) != want:
                onnx.unlink()
                raise SystemExit(f"{name}: wrong SHA-256")
        for suffix, url in ((".onnx.json", f"{HF}/resolve/main/{where}/{name}.onnx.json"),
                            (".MODEL_CARD", f"{HF}/raw/main/{where}/MODEL_CARD")):
            if not (VOICES / f"{name}{suffix}").exists():
                urllib.request.urlretrieve(url, VOICES / f"{name}{suffix}")
        speakers = json.loads((VOICES / f"{name}.onnx.json").read_text(encoding="utf-8")).get("num_speakers", 1)
        print(f"{name}: ok, {speakers} speaker(s), {lic}, sha256 {want[:8]}", flush=True)


if __name__ == "__main__":
    main()
