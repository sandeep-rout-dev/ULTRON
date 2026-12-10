"""Make wake-word practice audio: "Hey Ultron" and other phrases, said by the libritts_r practice speakers.

Only the 704 practice speakers are used (the 200 held out are in config/eval/wake_word_test_v1.json), and none of
the test's voices (CMU arctic, Windows) or its near-miss phrases. Each speaker says the wake phrase and also
other phrases, so the model can't learn "a computer voice" as the wake word.

Output: C:/ULTRON_DATA/datasets/wake_word/<speaker>.npz with int16 16 kHz clips, kinds "wake" / "other".
Usage: python scripts/make_wake_data.py [--workers 6]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_voice_tests import NEAR_MISSES, librispeech, libritts_split  # noqa: E402
from ultron.paths import DATA  # noqa: E402
from ultron.voice.audio import resample  # noqa: E402
from ultron.voice.text_to_speech import PiperVoice  # noqa: E402

OUT = DATA / "datasets" / "wake_word"
WAKE = ["Hey Ultron.", "Hey, Ultron!", "Hey Ultron?", "Hey Ultron", "Hey Ultron, are you there?"]
# Sounds-alike phrases for practice. Deliberately different from the test's near misses.
CLOSE = ["Ultra.", "Hey Walter.", "Hey Elton.", "All true.", "Hey Clinton.", "Hey, I'll turn on.", "Hey Alton.",
         "Hey, ultra fast.", "Old Ron.", "Hey Ulster.", "Hey Peyton.", "Hey, Ultimately.", "Hey Anton.",
         "Hey there.", "Hey!", "Ultron's friend went home.", "Hey Altruism.", "Hey, I'm Tron."]


def lines(rng: random.Random, plain: list[str]) -> list[tuple[str, str]]:
    wake = rng.sample(WAKE, 3)
    out = [("wake", w) for w in wake]
    out += [("other", c) for c in rng.sample(CLOSE, 3)]
    out += [("other", rng.choice(plain)) for _ in range(2)]
    return out


def speaker(sid: int, plain: list[str]) -> str:
    path = OUT / f"{sid}.npz"
    if path.exists():
        return f"{sid} exists"
    rng = random.Random(sid)
    voice = PiperVoice("en_US-libritts_r-medium", speaker=sid, length_scale=rng.choice([0.85, 0.95, 1.0, 1.1, 1.2]))
    try:
        kinds, texts, clips = [], [], []
        for kind, text in lines(rng, plain):
            audio, rate = voice.synth(text)
            kinds.append(kind)
            texts.append(text)
            clips.append((np.clip(resample(audio, rate), -1, 1) * 32767).astype(np.int16))
    finally:
        voice.close()
    np.savez(path, kinds=np.array(kinds), texts=np.array(texts),
             **{f"clip{i}": c for i, c in enumerate(clips)})
    return f"{sid} ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    assert not set(c.lower().strip(".!?") for c in CLOSE) & set(n.lower() for n in NEAR_MISSES)
    OUT.mkdir(parents=True, exist_ok=True)
    practice, held = libritts_split()
    assert not set(practice) & set(held)
    plain = [" ".join(it["text"].capitalize().split()[:9]) + "." for it in librispeech("dev-clean")]
    todo = practice[: args.limit] if args.limit else practice
    done = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for f in as_completed([pool.submit(speaker, s, plain) for s in todo]):
            done += 1
            msg = f.result()
            if done % 25 == 0 or done == len(todo):
                print(f"{done}/{len(todo)} {msg}", flush=True)
    (OUT / "README.json").write_text(json.dumps({"speakers": len(todo), "voice": "en_US-libritts_r-medium (CC BY 4.0)",
                                                 "wake": WAKE, "close": CLOSE}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
