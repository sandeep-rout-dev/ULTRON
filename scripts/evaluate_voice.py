"""Score Phase 10 on its frozen tests (pass marks in documentation/PHASE10_PLAN.md).

  --part stt    config/eval/voice_stt_test_v1.json: word error rate and median real-time factor
  --part tts    config/eval/voice_tts_test_v1.json: ULTRON's voice, written down again; time to first sound
  --part wake   config/eval/wake_word_test_v1.json: held-out "Hey ULTRON"s, false wakes over test-clean

Usage: python scripts/evaluate_voice.py --part stt [--out documentation/benchmarks/voice_stt_v1.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_voice_tests import librispeech  # noqa: E402
from ultron.paths import LIBRISPEECH, WAKE_WORD  # noqa: E402
from ultron.voice.audio import RATE, load, resample  # noqa: E402
from ultron.voice.speech_to_text import SIZE, Transcriber  # noqa: E402
from ultron.voice.text_norm import normalize, wer  # noqa: E402
from ultron.voice.text_to_speech import VOICE, PiperVoice, WindowsVoice, sentences  # noqa: E402

EVAL = ROOT / "config" / "eval"
SHA = {"voice_stt_test_v1.json": "b6ec8e31", "voice_tts_test_v1.json": "8bd67d45", "wake_word_test_v1.json": "9784522c"}


def frozen(name: str) -> dict:
    path = EVAL / name
    got = hashlib.sha256(path.read_bytes()).hexdigest()[:8]
    if got != SHA[name]:
        raise SystemExit(f"{name} has changed ({got}, expected {SHA[name]}); a frozen test must not change")
    return json.loads(path.read_text(encoding="utf-8"))


def part_stt(args) -> dict:
    test = frozen("voice_stt_test_v1.json")
    stt = Transcriber(SIZE)
    stt(load(LIBRISPEECH / test["items"][0]["path"]))           # warm up
    rows = []
    for i, it in enumerate(test["items"], 1):
        h = stt(load(LIBRISPEECH / it["path"]))
        rows.append({"id": it["id"], "reference": it["text"], "heard": h.text, "seconds": round(h.seconds, 2),
                     "rtf": round(h.rtf, 3), "same": normalize(it["text"]) == normalize(h.text)})
        if i % 50 == 0:
            print(f"{i}/{len(test['items'])}", flush=True)
    score = wer((r["reference"], r["heard"]) for r in rows)
    rtf = statistics.median(r["rtf"] for r in rows)
    res = {"model": SIZE, "wer": round(score, 2), "median_rtf": round(rtf, 3),
           "exact": sum(r["same"] for r in rows), "total": len(rows),
           "marks": {"wer_at_most_6": score <= 6.0, "median_rtf_at_most_0.5": rtf <= 0.5}, "rows": rows}
    print(f"WER {score:.2f}%  median RTF {rtf:.3f}  exact {res['exact']}/{len(rows)}")
    return res


def part_tts(args) -> dict:
    test = frozen("voice_tts_test_v1.json")
    stt = Transcriber(SIZE)
    voice = PiperVoice(VOICE)
    voice.synth("Warming up.")
    rows = []
    for s in test["sentences"]:
        parts, clips = sentences(s), []
        start = time.perf_counter()
        for k, p in enumerate(parts):
            audio, rate = voice.synth(p)
            if k == 0:
                first = time.perf_counter() - start
            clips.append(resample(audio, rate))
        heard = stt(np.concatenate(clips)).text
        rows.append({"sentence": s, "heard": heard, "first_sound": round(first, 3)})
    voice.close()
    score = wer((r["sentence"], r["heard"]) for r in rows)
    first = statistics.median(r["first_sound"] for r in rows)
    res = {"voice": VOICE, "stt": SIZE, "wer": round(score, 2), "median_first_sound": round(first, 3),
           "marks": {"wer_at_most_8": score <= 8.0, "first_sound_at_most_1.0": first <= 1.0}, "rows": rows}
    print(f"voice {VOICE}: WER {score:.2f}%  median first sound {first:.3f} s")
    return res


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    spec /= np.sqrt(np.arange(1, len(spec) + 1))
    x = np.fft.irfft(spec, n)
    return x.astype(np.float32)


def in_noise(clip: np.ndarray, cond: dict, rng: np.random.Generator, babble: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """The clip 0.5 s into a 3 s recording, with the test's noise. -> (recording, when the clip ends in s)."""
    n = max(3 * RATE, len(clip) + RATE)
    stream = np.zeros(n, dtype=np.float32)
    s = RATE // 2
    stream[s:s + len(clip)] = clip
    if cond["kind"] != "clean":
        if cond["kind"] == "pink":
            noise = pink(n, rng)
        else:
            noise = np.zeros(n, dtype=np.float32)
            for _ in range(3):
                b = babble[rng.integers(len(babble))]
                k = rng.integers(0, max(len(b) - n, 1))
                piece = b[k:k + n]
                noise[:len(piece)] += piece
        speech_rms = np.sqrt(np.mean(clip ** 2)) + 1e-9
        noise_rms = np.sqrt(np.mean(noise ** 2)) + 1e-9
        stream = stream + noise * speech_rms / noise_rms / 10 ** (cond["snr_db"] / 20)
    stream *= 0.3 / (np.abs(stream).max() + 1e-9)
    # when the words end, not the file: Windows voices leave ~0.8 s of silence after speaking (first scoring missed this)
    loud = np.flatnonzero(np.abs(clip) > 0.02 * (np.abs(clip).max() + 1e-9))
    return stream.astype(np.float32), (s + (loud[-1] if len(loud) else len(clip))) / RATE


def say_all(test: dict, phrase: str, workers: int = 6) -> list[tuple[str, np.ndarray]]:
    """`phrase` said by every test voice: held-out libritts_r speakers, CMU arctic speakers, Windows voices."""
    jobs = [("en_US-libritts_r-medium", s) for s in test["voices"]["libritts_r_held_out"]]
    jobs += [("en_US-arctic-medium", s) for s in test["voices"]["arctic_cmu"].values()]

    def piper(job):
        v = PiperVoice(job[0], speaker=job[1])
        try:
            a, r = v.synth(phrase)
        finally:
            v.close()
        return f"{job[0]}#{job[1]}", resample(a, r)
    with ThreadPoolExecutor(workers) as pool:
        out = list(pool.map(piper, jobs))
    for name in test["voices"]["windows"]:
        for rate in test["windows_rates"]:
            a, r = WindowsVoice(name, rate).synth(phrase)
            out.append((f"{name}@{rate}", resample(a, r)))
    return out


def part_wake(args) -> dict:
    from ultron.voice.wake_word import load as load_wake
    from ultron.voice.wake_word import stream_wakes
    test = frozen("wake_word_test_v1.json")
    net, threshold = load_wake(args.wake_model or WAKE_WORD)
    rng = np.random.default_rng(test["noise_seed"])
    recordings = [load(LIBRISPEECH / it["path"]) for it in librispeech("test-clean")]
    hours = sum(len(a) for a in recordings) / RATE / 3600

    said = say_all(test, "Hey Ultron.")
    rows = []
    for name, clip in said:
        for cond in test["noise"]:
            stream, end = in_noise(clip, cond, rng, recordings)
            woke = any(end - 0.2 <= t <= end + 1.0 for t in stream_wakes(net, threshold, stream))
            rows.append({"voice": name, "noise": cond["kind"], "woke": woke})
    detected = sum(r["woke"] for r in rows) / len(rows)
    print(f"woke on {sum(r['woke'] for r in rows)}/{len(rows)} = {detected:.1%}", flush=True)

    false = sum(len(stream_wakes(net, threshold, a)) for a in recordings)
    per_hour = false / hours
    print(f"false wakes: {false} in {hours:.2f} h = {per_hour:.2f} per hour", flush=True)

    near = {}
    for phrase in test["near_misses"]:
        clips = said_near = say_all({**test, "voices": {**test["voices"], "libritts_r_held_out": test["voices"]["libritts_r_held_out"][:20]}},
                                    phrase + ".")
        near[phrase] = round(sum(len(stream_wakes(net, threshold, in_noise(c, {"kind": "clean"}, rng, recordings)[0])) > 0
                                 for _, c in said_near) / len(clips), 3)
    print("near misses (share that woke it):", near)
    by = {}
    for r in rows:
        key = r["voice"].split("#")[0].split("@")[0] + " / " + r["noise"]
        by.setdefault(key, []).append(r["woke"])
    return {"threshold": threshold, "detected": round(detected, 4), "heard": len(rows),
            "false_wakes": false, "hours": round(hours, 2), "false_per_hour": round(per_hour, 2),
            "marks": {"detected_at_least_90": detected >= 0.90, "false_per_hour_at_most_1": per_hour <= 1.0},
            "by_voice_and_noise": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by.items())},
            "near_misses_reported_only": near, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["stt", "tts", "wake"], required=True)
    ap.add_argument("--out")
    ap.add_argument("--wake-model", help="a wake-word model other than the one in use (for comparing versions)")
    args = ap.parse_args()
    res = {"stt": part_stt, "tts": part_tts, "wake": part_wake}[args.part](args)
    out = Path(args.out or ROOT / "documentation" / "benchmarks" / f"voice_{args.part}_v1.json")
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("marks:", res["marks"])


if __name__ == "__main__":
    main()
