"""Write the three frozen Phase 10 tests (run once; the files are then never changed).

  config/eval/voice_stt_test_v1.json   300 LibriSpeech test-clean recordings, picked by a fixed seed
  config/eval/voice_tts_test_v1.json   100 sentences in ULTRON's style, for its own voice
  config/eval/wake_word_test_v1.json   who says "Hey ULTRON" and in what noise; voices the wake word never practised

Usage: python scripts/make_voice_tests.py [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.paths import LIBRISPEECH, VOICES  # noqa: E402

EVAL = ROOT / "config" / "eval"

TTS_SENTENCES = [
    "Hello, I'm ULTRON. How can I help you?",
    "I have opened Notepad for you.",
    "The time is 10:45 pm.",
    "Your meeting with Priya starts at 3:30.",
    "I saved the file as notes.txt in your workspace.",
    "There are 12 items on your to-do list.",
    "Seven plus five is 12.",
    "The capital of France is Paris.",
    "I can't open that program, because it isn't installed.",
    "Do you want me to delete budget.xlsx? Please press Allow once if you do.",
    "Your computer has been running for 3 hours and 20 minutes.",
    "The battery is at 64 percent.",
    "I found 3 files that match your search.",
    "Git is already installed on this computer.",
    "I stopped the web server on port 8000.",
    "All 14 tests passed.",
    "One test failed, in test_math.py, on line 27.",
    "The package requests is missing. Shall I install it?",
    "I closed the Calculator window.",
    "Chrome is using 1.2 gigabytes of memory.",
    "You told me your sister's name is Ananya.",
    "I don't know your favourite colour yet. You can tell me.",
    "I forgot your old address, as you asked.",
    "Good morning, Sandeep. Here is your plan for today.",
    "It is Wednesday, the 9th of December.",
    "The answer is 144.",
    "Twenty divided by four is 5.",
    "I wrote a short story about a puppy named Max.",
    "Mount Everest is the highest mountain on Earth.",
    "The Ganges flows through India and Bangladesh.",
    "I am not sure about that, so I looked it up.",
    "Sorry, I didn't catch that. Could you say it again?",
    "I'm listening.",
    "Okay, I've stopped.",
    "That command could change your system, so I need your approval first.",
    "I never type into password boxes.",
    "I added milk, eggs and bread to your shopping list.",
    "Your project hello_world is ready to run.",
    "The download finished in 45 seconds.",
    "There is one new item in your Downloads folder.",
    "I turned the volume down to 30 percent.",
    "Visual Studio Code is open with your project.",
    "The temperature setting is now 22 degrees.",
    "I can't do that, because it would turn off a Windows protection.",
    "Windows will ask you for permission next.",
    "I made a new Python project called weather_app.",
    "The file report.docx was last changed on Monday.",
    "You have 2 reminders for tomorrow.",
    "Your Wi-Fi is connected to HomeNet.",
    "The processor is an AMD Ryzen 7 with 16 threads.",
    "I couldn't find anything about that in my encyclopedia.",
    "Water is made of hydrogen and oxygen.",
    "The Earth goes around the Sun once a year.",
    "Abraham Lincoln was the 16th president of the United States.",
    "World War Two ended in 1945.",
    "A spider has 8 legs.",
    "Light travels at about 300,000 kilometres per second.",
    "The year 2026 has 365 days.",
    "Ten times ten is 100.",
    "I count 4 vowels in the word education.",
    "Rahul is older than Amit, so Rahul is the oldest.",
    "First, open the folder. Then, run the tests.",
    "This will take about 2 minutes.",
    "I'm a small model, so I might be wrong.",
    "Here are three animals: a cat, a horse and a cow.",
    "Please wait while I check.",
    "Done. Anything else?",
    "I have started the timer for 25 minutes.",
    "Your screen brightness is at 70 percent.",
    "The command finished without errors.",
    "Nothing is using the internet right now.",
    "I ended the program that stopped responding.",
    "I can't end that program, because Windows needs it.",
    "The service Print Spooler is running.",
    "Your PATH variable is something I don't change.",
    "I've set the variable PROJECT_HOME.",
    "There are 5 windows open.",
    "You said no, so I didn't do it.",
    "No answer means no, so I left it alone.",
    "I wrote that down in the activity log.",
    "Bhubaneswar is the capital of Odisha.",
    "The Taj Mahal is in Agra.",
    "Shakespeare wrote Romeo and Juliet.",
    "The first number is 7 and the second is 9.",
    "Half of 50 is 25.",
    "The meeting was moved to Friday at 11 am.",
    "I can hear you clearly.",
    "Say Hey ULTRON when you need me.",
    "The microphone is off.",
    "I'll read the window for you. It says: Save changes?",
    "I pressed the OK button.",
    "I typed your text into the search box.",
    "Your laptop has 167 gigabytes free.",
    "The update needs a restart, but I won't restart without asking.",
    "I opened the file main.py on line 12.",
    "Python 3.12 is installed.",
    "That's 3 kilometres, or about 1.9 miles.",
    "My name is ULTRON, and I was trained from scratch.",
    "Goodbye. Talk to you later.",
    "Thank you, Sandeep.",
]

# Near misses: reported, not part of the mark
NEAR_MISSES = ["Hey Ultra", "Hey Altron", "Electron", "Hey neutron", "Hey you there", "Ultra Ron",
               "Hey, I'm on it", "Hey Ron", "Ultimate", "Hey, all done"]

ARCTIC_CMU = {"awb": 0, "rms": 1, "slt": 2, "ksp": 3, "clb": 4, "bdl": 7, "jmk": 8}   # the 7 CMU-licensed speakers
WINDOWS = ["Microsoft David", "Microsoft Zira", "Microsoft Mark", "Microsoft Heera", "Microsoft Ravi"]
NOISE = [{"kind": "clean"}, {"kind": "pink", "snr_db": 15}, {"kind": "babble", "snr_db": 10}]


def librispeech(split: str) -> list[dict]:
    items = []
    for trans in sorted((LIBRISPEECH / split).glob("*/*/*.trans.txt")):
        for line in trans.read_text(encoding="utf-8").splitlines():
            uid, text = line.split(" ", 1)
            items.append({"id": uid, "path": f"{split}/{trans.parent.parent.name}/{trans.parent.name}/{uid}.flac", "text": text})
    return items


def libritts_split(seed: int = 4321, held: int = 200) -> tuple[list[int], list[int]]:
    """Speakers of the libritts_r voice: (practice ids, held-out ids). The same split is used by the practice maker."""
    n = json.loads((VOICES / "en_US-libritts_r-medium.onnx.json").read_text(encoding="utf-8"))["num_speakers"]
    ids = list(range(n))
    random.Random(seed).shuffle(ids)
    return sorted(ids[held:]), sorted(ids[:held])


def write(name: str, data: dict, force: bool) -> None:
    path = EVAL / name
    if path.exists() and not force:
        print(f"{name} exists; leaving it (frozen)")
        return
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(name, hashlib.sha256(path.read_bytes()).hexdigest()[:8])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    assert len(TTS_SENTENCES) == 100 and len(set(TTS_SENTENCES)) == 100, len(TTS_SENTENCES)

    test = librispeech("test-clean")
    pick = random.Random(13579).sample(test, 300)
    write("voice_stt_test_v1.json", {"name": "voice_stt_test_v1", "source": "LibriSpeech test-clean (CC BY 4.0)",
                                     "seed": 13579, "items": pick}, args.force)
    write("voice_tts_test_v1.json", {"name": "voice_tts_test_v1", "sentences": TTS_SENTENCES}, args.force)
    _, held = libritts_split()
    write("wake_word_test_v1.json", {
        "name": "wake_word_test_v1", "phrase": "Hey ULTRON",
        "voices": {"libritts_r_held_out": held, "arctic_cmu": ARCTIC_CMU, "windows": WINDOWS},
        "windows_rates": [0.85, 1.0, 1.2], "noise": NOISE, "noise_seed": 2468,
        "false_wakes_on": "all of LibriSpeech test-clean (2,620 recordings, about 5.4 hours)",
        "near_misses": NEAR_MISSES}, args.force)


if __name__ == "__main__":
    main()
