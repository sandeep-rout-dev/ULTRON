"""Score ULTRON at getting things done (Phase 9 gate).

  python scripts/evaluate_agent.py --checkpoint C:/ULTRON_DATA/checkpoints/micro_chat_v5/best --out result.json

Every command runs through the real toolbox: real files in a throwaway folder, a real
to-do list, real permission questions, real sandboxed code. Only starting and closing
programs, the computer's readings and the Recycle Bin are stand-ins.

  tool     the right tools were chosen, in order
  calls    ... and given the right things
  success  ... and the reply says so
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generate import find_tokenizer  # noqa: E402
from ultron.agents.toolbox import toolbox  # noqa: E402
from ultron.agents.tools import computer as pc  # noqa: E402
from ultron.agents.tools.files import Files  # noqa: E402
from ultron.agents.tools.todo import ToDo  # noqa: E402
from ultron.core.inference import GenerationConfig  # noqa: E402
from ultron.core.inference.chat import take_turn  # noqa: E402
from ultron.core.language_model import load_model, read_meta  # noqa: E402
from ultron.memory import MemoryStore  # noqa: E402
from ultron.security.audit import AuditLog  # noqa: E402
from ultron.security.policy import Action  # noqa: E402
from ultron.training.instruction_tuning import tasks as T  # noqa: E402

TEST = ROOT / "config" / "eval" / "agent_test_v1.json"


def world(setup: dict, folder: Path):
    """The real toolbox, with everything the command needs in place."""
    files, todo = Files(folder / "files", recycle=lambda p: p.unlink()), ToDo(":memory:")
    for d in setup.get("folders", []):
        (files.root / d).mkdir()
    for name, content in setup.get("files", {}).items():
        (files.root / name).write_text(content + "\n", encoding="utf-8")
    for t in setup.get("tasks", []):
        todo.add(t).do()
    missing, running = setup.get("missing", []), {pc.APPS[a][1] for a in setup.get("running", [])}

    def start(target):
        if target in {pc.APPS[a][0] for a in missing}:
            raise OSError
    box = toolbox(MemoryStore(":memory:"), files, todo, AuditLog(folder / "log.jsonl"), lambda action: setup.get("approve", False))
    box.tools["open_app"] = lambda text: pc.open_app(text, start, lambda: {})   # the fixed list only, on any computer
    box.tools["close_app"] = lambda text: pc.close_app(text, lambda p: None, lambda: running)

    def check(text):
        real, what = pc.computer(text), text.strip().lower()
        return Action(real.summary, lambda: setup.get("facts", {}).get(what) or real.do())
    box.tools["computer"] = check
    return box


def norm(call: str) -> str:
    name, _, rest = call.partition(":")
    rest = " ".join(rest.lower().split()).strip(" .'\"")
    return f"{name.strip().lower()}: {rest}"


def score(expect: dict, calls: list[str], reply: str) -> dict:
    want = expect["calls"]
    tool = [c.split(":")[0].strip().lower() for c in calls] == [c.split(":")[0] for c in want]
    same = tool and list(map(norm, calls)) == list(map(norm, want))
    low = reply.lower()
    return {"tool": tool, "calls": same, "success": same and all(x.lower() in low for x in expect["all"])}


def names_in(setup: dict) -> list[str]:
    """What the live app would find on the computer for this request (voice/names.py): its files, folders and to-dos,
    and the programs ULTRON knows. Never the request's own words."""
    return [*pc.APPS, *setup.get("files", {}), *setup.get("folders", []), *setup.get("tasks", [])]


def spoken(examples, voice: str, names: bool = False) -> dict[tuple, str]:
    """Every request, said by a Windows voice and written down by ULTRON's speech model: {(typed, names): heard}.
    With names, the speech model is given the names on the computer, as the live app does since 2026-12-24."""
    from ultron.voice.audio import resample
    from ultron.voice.names import fit, hints, ordinary
    from ultron.voice.speech_to_text import Transcriber
    from ultron.voice.text_to_speech import WindowsVoice
    from ultron.voice.tidy import tidy
    texts = sorted({ex.messages[-1]["content"] for ex in examples})
    clips = []
    for i in range(0, len(texts), 50):
        clips += WindowsVoice(voice).synth_many(texts[i:i + 50])
    stt, sound, out = Transcriber(), dict(zip(texts, clips)), {}
    for ex in examples:
        t = ex.messages[-1]["content"]
        here = tuple(names_in(ex.expect["setup"])) if names else ()
        if (t, here) not in out:
            a, r = sound[t]
            heard = tidy((stt(resample(a, r), hotwords=hints(list(here))) if here else stt(resample(a, r))).text)
            out[t, here] = fit(heard, list(here), ordinary()) if here else heard          # as the live app does
    same = sum(t.strip().lower() == h.strip().lower() for (t, _), h in out.items())
    print(f"spoken by {voice}: {len(out)} requests, {same} written down exactly as typed", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--spoken", default="", help="say each request with this Windows voice (e.g. \"Microsoft David\") "
                    "and give the model what the speech model wrote down (Phase 10)")
    ap.add_argument("--names", action="store_true", help="with --spoken: give the speech model the names on the computer")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    sys.stdout.reconfigure(encoding="utf-8")
    ck = Path(args.checkpoint)
    tok = find_tokenizer(ck, None)
    model, _ = load_model(ck, expected_tokenizer_fingerprint=tok.fingerprint)
    cfg = GenerationConfig(max_new_tokens=100, temperature=0, repetition_penalty=1.0)
    tasks, answers = {}, []
    examples = T.load_test(TEST)
    heard = spoken(examples, args.spoken, args.names) if args.spoken else {}
    for ex in examples:
        if args.spoken:
            key = (ex.messages[-1]["content"], tuple(names_in(ex.expect["setup"])) if args.names else ())
            ex.messages = [*ex.messages[:-1], {**ex.messages[-1], "content": heard[key]}]
        with tempfile.TemporaryDirectory() as tmp:
            box = world(ex.expect["setup"], Path(tmp))
            try:
                new = [m for m in take_turn(model, tok, ex.messages, cfg, box) if isinstance(m, dict)]
                error = ""
            except Exception as e:                       # counts as wrong
                new, error = [{"role": "assistant", "content": ""}], repr(e)
        calls, reply = [m["content"] for m in new if m["role"] == "tool_call"], new[-1]["content"]
        got = score(ex.expect, calls, reply)
        t = tasks.setdefault(ex.task, {"tool": 0, "calls": 0, "success": 0, "total": 0})
        for k, v in got.items():
            t[k] += v
        t["total"] += 1
        answers.append({"task": ex.task, "question": ex.messages[-1]["content"], "spoken_by": args.spoken, "expect": ex.expect, "steps": [m["content"] for m in new[:-1]],
                        "output": reply, "error": error, **got})
    print(f"{'':<24} tool  calls  success")
    for k, t in tasks.items():
        print(f"{k:<24} {t['tool']:>4}  {t['calls']:>5}  {t['success']:>7}  of {t['total']}")
    total = {k: sum(t[k] for t in tasks.values()) for k in ("tool", "calls", "success", "total")}
    total["percent"] = round(100 * total["success"] / total["total"], 1)
    print("TOTAL", total)
    Path(args.out).write_text(json.dumps({"checkpoint": str(ck), "model_sha256": read_meta(ck)["model_sha256"], "evaluated": time.strftime("%Y-%m-%d %H:%M:%S"),
                                          "total": total, "tasks": tasks, "answers": answers}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
