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


def record(longest: float):
    """One take. Windows takes most of a second to start the microphone and sends silence meanwhile, so
    "speak now" appears only once real sound arrives. The take ends 0.8 s after you stop talking.
    -> (audio, cut_off)."""
    import numpy as np
    import sounddevice as sd
    from ultron.voice.audio import RATE
    from ultron.voice.microphone import FRAME, Endpointer
    with sd.InputStream(samplerate=RATE, channels=1, dtype="float32", blocksize=FRAME) as stream:
        start = time.time()
        while time.time() - start < 3:                        # wait for the microphone to really start
            frame, _ = stream.read(FRAME)
            if np.abs(frame).max() > 1e-4:
                break
        for _ in range(10):                                   # a moment of the room, to measure its noise
            stream.read(FRAME)
        print("   \u25cf microphone on: speak now", flush=True)
        ep, heard, took = Endpointer(calibrate=0.0, quiet=0.8, shortest=0.2, longest=longest), [], 0
        ep.noise = max(-60.0, float(20 * np.log10(np.sqrt(np.mean(frame ** 2)) + 1e-5)))
        while took < longest + 3:
            frame, _ = stream.read(FRAME)
            frame = frame[:, 0].copy()
            heard.append(frame)
            took += FRAME / RATE
            utterance = ep.feed(frame)
            if utterance is not None:
                print("   microphone off")
                return utterance, len(utterance) / RATE >= longest - 0.05
    print("   microphone off")
    return np.concatenate(heard), True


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
    print(__doc__)
    if FOLDER.exists():
        print("Recording again replaces the recordings you made before.")
    if input("Start recording? (y/n) ").strip().lower() != "y":
        return
    if FOLDER.exists():                              # a fresh set each time
        shutil.rmtree(FOLDER)
    FOLDER.mkdir(parents=True, exist_ok=True)

    def take(prompt: str, longest: float):
        for attempt in range(3):
            input(prompt if attempt == 0 else "   Press Enter to try that one again. ")
            audio, cut = record(longest)
            if db(audio) < -45:
                print("   That was too quiet to use. Speak a little louder or come closer.")
            elif cut:
                print("   That one ran past the end. Wait for 'speak now', then say it once.")
            else:
                return audio
        return None

    kept = []
    for i in range(30):
        way = WAYS[i % len(WAYS)]
        audio = take(f"\n[{i + 1}/30] Press Enter, wait for 'speak now', then say \"Hey ULTRON\" {way}. ", 4.0)
        if audio is None:
            print("   Skipped.")
            continue
        path = FOLDER / f"wake_{i:02d}.wav"
        save(path, audio)
        kept.append({"file": path.name, "kind": "wake", "way": way, "test": i % 4 == 3})
    print("\nNow read each sentence in your normal voice.")
    for i, s in enumerate(SENTENCES):
        audio = take(f"\n[{i + 1}/{len(SENTENCES)}] Press Enter, wait for 'speak now', then read: {s}\n", 7.0)
        if audio is None:
            print("   Skipped.")
            continue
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
