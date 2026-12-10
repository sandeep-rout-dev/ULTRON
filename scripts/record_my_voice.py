"""Record your own voice so ULTRON's wake word learns how *you* say "Hey ULTRON".

  python scripts/record_my_voice.py            record (about 5 minutes)
  python scripts/record_my_voice.py --delete   delete every recording made with this script

You choose to run this, and the microphone is on only while a take is being recorded (the console says so).
This is the one place ULTRON keeps sound on disk: C:/ULTRON_DATA/datasets/my_voice/, never in git.
The recordings are used only to train and test the wake word on this computer.

You will:
  1. say "Hey ULTRON" 30 times (a few ways: normal, quick, slow, from further away, a bit quieter),
  2. read 12 ordinary sentences, so it also learns what is *not* the wake word in your voice.
A quarter of the "Hey ULTRON"s are kept apart to test the wake word on your voice afterwards.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.paths import DATA  # noqa: E402

FOLDER = DATA / "datasets" / "my_voice"
WAYS = ["normally", "normally", "a bit quicker", "a bit slower", "quietly", "from further away (step back)"]
SENTENCES = [
    "What time is it right now?", "Please open Notepad for me.", "I am going to college tomorrow morning.",
    "Tell me a short story about a cat.", "Turn the volume down a little.", "What is the capital of Japan?",
    "Hey, can you hear me?", "I want to learn about electrons and neutrons.", "Ultra fast trains are amazing.",
    "Add milk and bread to my list.", "How long has my computer been on?", "Thank you, that was helpful.",
]


def record(seconds: float):
    import sounddevice as sd
    from ultron.voice.audio import RATE
    print("   \u25cf recording...", end="", flush=True)
    audio = sd.rec(int(seconds * RATE), samplerate=RATE, channels=1, dtype="float32")
    sd.wait()
    print(" done (microphone off)")
    return audio[:, 0]


def save(path: Path, audio) -> None:
    import soundfile as sf
    sf.write(str(path), audio, 16000, subtype="PCM_16")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete", action="store_true", help="delete all your recordings")
    args = ap.parse_args()
    if args.delete:
        if FOLDER.exists():
            shutil.rmtree(FOLDER)
        print("Your recordings are deleted.")
        return
    from ultron.voice.audio import db
    FOLDER.mkdir(parents=True, exist_ok=True)
    print(__doc__)
    if input("Start recording? (y/n) ").strip().lower() != "y":
        return
    kept = []
    for i in range(30):
        way = WAYS[i % len(WAYS)]
        input(f"\n[{i + 1}/30] Press Enter, then say \"Hey ULTRON\" {way}. ")
        audio = record(2.5)
        if db(audio) < -50:
            print("   That was very quiet. Check the microphone, and try once more.")
            audio = record(2.5)
        path = FOLDER / f"wake_{i:02d}.wav"
        save(path, audio)
        kept.append({"file": path.name, "kind": "wake", "way": way, "test": i % 4 == 3})
    print("\nNow read each sentence in your normal voice.")
    for i, s in enumerate(SENTENCES):
        input(f"\n[{i + 1}/{len(SENTENCES)}] Press Enter, then read: {s}\n")
        audio = record(4.0)
        path = FOLDER / f"other_{i:02d}.wav"
        save(path, audio)
        kept.append({"file": path.name, "kind": "other", "text": s, "test": i % 4 == 3})
    (FOLDER / "index.json").write_text(json.dumps({"made": time.strftime("%Y-%m-%d %H:%M"), "clips": kept}, indent=1),
                                       encoding="utf-8")
    print(f"\nThank you. {len(kept)} recordings are in {FOLDER}.\n"
          "Tell ULTRON's builder you're done, and the wake word will be trained with your voice.\n"
          "To delete them at any time: python scripts/record_my_voice.py --delete")


if __name__ == "__main__":
    main()
