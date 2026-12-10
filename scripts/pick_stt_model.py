"""Pick the speech-to-text model size on LibriSpeech dev-clean (never on the frozen test-clean sample).

Rule (PHASE10_PLAN.md): the smallest of tiny.en, base.en, small.en with WER <= 5% and median real-time factor <= 0.3.
Usage: python scripts/pick_stt_model.py [--n 200] [--out documentation/benchmarks/stt_dev_pick.json]
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_voice_tests import librispeech  # noqa: E402
from ultron.paths import LIBRISPEECH  # noqa: E402
from ultron.voice.audio import load  # noqa: E402
from ultron.voice.speech_to_text import Transcriber  # noqa: E402
from ultron.voice.text_norm import normalize, wer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--sizes", default="tiny.en,base.en,small.en")
    ap.add_argument("--out", default=str(ROOT / "documentation" / "benchmarks" / "stt_dev_pick.json"))
    args = ap.parse_args()
    items = random.Random(97531).sample(librispeech("dev-clean"), args.n)
    audio = [load(LIBRISPEECH / it["path"]) for it in items]
    report = {"set": "LibriSpeech dev-clean", "n": args.n, "seed": 97531, "sizes": {}}
    for size in args.sizes.split(","):
        stt = Transcriber(size)
        stt(audio[0])                                   # warm up
        heard = [stt(a) for a in audio]
        score = wer((it["text"], h.text) for it, h in zip(items, heard))
        rtf = statistics.median(h.rtf for h in heard)
        worst = sorted(((normalize(it["text"]), normalize(h.text)) for it, h in zip(items, heard)
                        if normalize(it["text"]) != normalize(h.text)), key=lambda p: -abs(len(p[0]) - len(p[1])))[:15]
        report["sizes"][size] = {"wer": round(score, 2), "median_rtf": round(rtf, 3), "differences": worst}
        print(f"{size:9s} WER {score:5.2f}%  median RTF {rtf:.3f}", flush=True)
    ok = [s for s in args.sizes.split(",") if report["sizes"][s]["wer"] <= 5.0 and report["sizes"][s]["median_rtf"] <= 0.3]
    report["picked"] = ok[0] if ok else None
    print("picked:", report["picked"])
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
