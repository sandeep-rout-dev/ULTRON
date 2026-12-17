"""Check the user's own recordings (scripts/record_my_voice.py) before anything is trained on them.

For each take: how long it is, whether the sound is cut off at either end, what the speech model hears, and whether
a wake-word model wakes on it. Nothing is trained or changed, and nothing leaves this computer.
Usage: python scripts/check_my_voice.py [--wake-model C:/ULTRON_DATA/...pt] [--out result.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.paths import DATA, WAKE_WORD  # noqa: E402
from ultron.voice.audio import RATE, db, load  # noqa: E402
from ultron.voice.text_norm import normalize  # noqa: E402

FOLDER = DATA / "datasets" / "my_voice"


def cut_off(x: np.ndarray, edge: float = 0.03) -> bool:
    """Still loud at the very start or end, so part of the words is probably missing."""
    n = int(edge * RATE)
    level = np.sqrt(np.mean(x ** 2)) + 1e-9
    return any(np.sqrt(np.mean(part ** 2)) > 0.5 * level for part in (x[:n], x[-n:]))


def in_silence(x: np.ndarray) -> np.ndarray:
    return np.concatenate([np.zeros(RATE // 2, np.float32), x, np.zeros(RATE, np.float32)])


def main() -> None:
    from ultron.voice.speech_to_text import Transcriber
    from ultron.voice.wake_word import load as load_wake
    from ultron.voice.wake_word import stream_wakes
    ap = argparse.ArgumentParser()
    ap.add_argument("--wake-model", default=str(WAKE_WORD))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    index = json.loads((FOLDER / "index.json").read_text(encoding="utf-8"))
    net, threshold = load_wake(args.wake_model)
    stt, rows = Transcriber(), []
    for c in index["clips"]:
        if c.get("leave_out"):
            print(f"{c['file']:<13} left out: {c['leave_out']}")
            continue
        x = load(FOLDER / c["file"])
        row = {"file": c["file"], "kind": c["kind"], "way": c.get("way", ""), "test": c["test"], "seconds": round(len(x) / RATE, 2),
               "level_db": round(float(db(x)), 1), "cut_off": cut_off(x), "heard": stt(x).text.strip(),
               "wakes": len(stream_wakes(net, threshold, in_silence(x)))}
        if c["kind"] == "other":
            row["same_words"] = normalize(row["heard"]) == normalize(c["text"])
        rows.append(row)
        print(f"{row['file']:<13} {row['seconds']:>5.2f} s {row['level_db']:>6.1f} dB {'CUT OFF' if row['cut_off'] else '':<8}"
              f"{'kept back' if row['test'] else '':<10}{'woke' if row['wakes'] else '-':<5} {row['heard']}", flush=True)
    wake, other = [r for r in rows if r["kind"] == "wake"], [r for r in rows if r["kind"] == "other"]
    kept = [r for r in wake if r["test"]]
    total = {"made": index["made"], "wake_model": args.wake_model, "threshold": threshold,
             "wake_takes": len(wake), "woke": sum(r["wakes"] > 0 for r in wake),
             "kept_back": len(kept), "woke_kept_back": sum(r["wakes"] > 0 for r in kept),
             "sentences": len(other), "false_wakes": sum(r["wakes"] for r in other),
             "false_wakes_kept_back": sum(r["wakes"] for r in other if r["test"]),
             "cut_off": sum(r["cut_off"] for r in rows)}
    print(json.dumps(total, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps({"total": total, "takes": rows}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
