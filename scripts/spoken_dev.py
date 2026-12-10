"""Dev set for spoken commands: agent *practice* requests (never the frozen test), said by Windows voices and
written down by ULTRON's speech model. Used to work out how to tidy transcripts (ultron/voice/tidy.py).

Usage: python scripts/spoken_dev.py [--n 200] [--show 40]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.paths import DATA  # noqa: E402
from ultron.training.instruction_tuning import agent_tasks  # noqa: E402
from ultron.voice.audio import resample  # noqa: E402
from ultron.voice.speech_to_text import Transcriber  # noqa: E402
from ultron.voice.text_to_speech import WindowsVoice  # noqa: E402
from ultron.voice.tidy import tidy  # noqa: E402

CACHE = DATA / "datasets" / "spoken_dev_cache.json"   # heard text only, no audio


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--show", type=int, default=40)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    if CACHE.exists() and not args.fresh:
        pairs = json.loads(CACHE.read_text(encoding="utf-8"))
    else:
        seen, typed = set(), []
        for ex in agent_tasks.train_examples(seed=11):
            q = ex.messages[-1]["content"]
            if q not in seen:
                seen.add(q)
                typed.append(q)
        typed = random.Random(5).sample(typed, args.n)
        stt, pairs = Transcriber(), []
        for voice in ["Microsoft David", "Microsoft Ravi"]:
            clips = []
            for i in range(0, len(typed), 50):
                clips += WindowsVoice(voice).synth_many(typed[i:i + 50])
            pairs += [[voice, t, stt(resample(a, r)).text] for t, (a, r) in zip(typed, clips)]
        CACHE.write_text(json.dumps(pairs, indent=1, ensure_ascii=False), encoding="utf-8")
    same_raw = sum(t == h for _, t, h in pairs)
    same_tidy = sum(t == tidy(h) for _, t, h in pairs)
    print(f"{len(pairs)} spoken practice requests: exactly as typed {same_raw} raw, {same_tidy} after tidying")
    for _, t, h in [p for p in pairs if p[1] != tidy(p[2])][: args.show]:
        print(f"  typed: {t}\n  heard: {h}\n  tidy:  {tidy(h)}\n")


if __name__ == "__main__":
    main()
