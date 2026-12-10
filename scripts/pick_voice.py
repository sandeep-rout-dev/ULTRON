"""Pick ULTRON's voice on dev sentences (not the frozen test's): norman (public domain) or joe (CC0).

Each voice says the sentences, the speech model writes them down again, and the lower word error rate wins
(a tie goes to norman). Usage: python scripts/pick_voice.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.voice.audio import resample  # noqa: E402
from ultron.voice.speech_to_text import Transcriber  # noqa: E402
from ultron.voice.text_norm import wer  # noqa: E402
from ultron.voice.text_to_speech import PiperVoice  # noqa: E402

DEV = [
    "I have closed the window for you.", "The answer is 56.", "Your folder has 9 files in it.",
    "I can't find a program called Paintbrush.", "It is 7:15 in the morning.", "The capital of Japan is Tokyo.",
    "Shall I install Visual Studio Code?", "I saved your note.", "You have no reminders today.",
    "The test in main_test.py failed on line 4.", "Python is already installed.", "Your sister is called Meera.",
    "Eleven times three is 33.", "I don't know that yet.", "The Nile is the longest river in Africa.",
    "The server is running on port 5000.", "I need your approval for that.", "Your battery is at 80 percent.",
    "Here is a story about a brave little cat.", "I wrote it in the activity log.", "Hello! What can I do for you?",
    "I opened the Downloads folder.", "Three people are older than Ravi.", "The command did not finish in time.",
    "I stopped listening.", "Good night.", "That would weaken Windows security, so I won't do it.",
    "Chrome has 4 windows open.", "The year 1947 is when India became independent.", "Okay, done.",
]


def main() -> None:
    stt = Transcriber()
    report = {"sentences": DEV, "voices": {}}
    for name in ["en_US-norman-medium", "en_US-joe-medium"]:
        v = PiperVoice(name)
        v.synth("Warming up.")
        pairs, times = [], []
        for s in DEV:
            t = time.perf_counter()
            audio, rate = v.synth(s)
            times.append(time.perf_counter() - t)
            pairs.append((s, stt(resample(audio, rate)).text))
        v.close()
        score = wer(pairs)
        report["voices"][name] = {"wer": round(score, 2), "median_seconds": round(sorted(times)[len(times) // 2], 3),
                                  "heard": [h for _, h in pairs]}
        print(f"{name}: WER {score:.2f}%  median {report['voices'][name]['median_seconds']} s", flush=True)
    a, b = report["voices"]["en_US-norman-medium"]["wer"], report["voices"]["en_US-joe-medium"]["wer"]
    report["picked"] = "en_US-norman-medium" if a <= b else "en_US-joe-medium"
    print("picked:", report["picked"])
    (ROOT / "documentation" / "benchmarks" / "voice_dev_pick.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
