"""Chat with ULTRON in the terminal.

  python scripts/chat.py
  python scripts/chat.py --ask "What is your name?"

Commands while chatting:
  /new         start a new conversation
  /memory      show everything ULTRON remembers about you
  /forget 3    delete memory number 3 for good
  /quit        leave
"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generate import find_tokenizer  # noqa: E402
from ultron.agents.toolbox import toolbox  # noqa: E402
from ultron.knowledge import encyclopedia  # noqa: E402
from ultron.agents.tools.files import Files  # noqa: E402
from ultron.agents.tools.todo import ToDo  # noqa: E402
from ultron.core.inference import GenerationConfig  # noqa: E402
from ultron.core.inference.chat import ChatSession  # noqa: E402
from ultron.core.language_model import load_model  # noqa: E402
from ultron.memory import MemoryStore, recall  # noqa: E402
from ultron.paths import AUDIT, CHAT_MODEL, MEMORY, TODO, WORKSPACE  # noqa: E402
from ultron.security.audit import AuditLog  # noqa: E402


def ask_user(action) -> bool:
    """Only a typed yes is a yes."""
    try:
        return input(f"\nMay ULTRON do this? {action.summary} (yes/no) ").strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(CHAT_MODEL))
    ap.add_argument("--ask", action="append", help="send this message and exit (repeat for several turns)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = always the likeliest word (most accurate)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--memory", default=str(MEMORY), help="memory file")
    ap.add_argument("--no-memory", action="store_true", help="remember nothing and recall nothing")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    for s in (sys.stdout, sys.stdin):
        s.reconfigure(encoding="utf-8")
    ck = Path(args.checkpoint)
    tok = find_tokenizer(ck, None)
    model, _ = load_model(ck, expected_tokenizer_fingerprint=tok.fingerprint)
    # No repetition penalty: it would push the model away from repeating digits and the user's own words.
    chat = ChatSession(model, tok, GenerationConfig(max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                                                    repetition_penalty=1.0))
    store = None if args.no_memory else MemoryStore(args.memory)
    chat.run_tool = toolbox(store, Files(WORKSPACE), ToDo(TODO), AuditLog(AUDIT), ask_user, chat.heard, encyclopedia())
    if store:
        chat.recall = lambda text: [m.text for m in recall(store, text)]

    def say(text):
        print("ULTRON: ", end="", flush=True)
        for x in chat.send(text):
            if isinstance(x, str):
                print(x, end="", flush=True)
            elif x["role"] == "tool_call":               # every tool use is shown
                print(f"({x['content']}", end="", flush=True)
            else:
                print(f" -> {x['content']}) ", end="", flush=True)
        print()

    if args.ask:
        for q in args.ask:
            print(f"You: {q}")
            say(q)
        return
    print("ULTRON is ready. /new = new conversation, /memory = what I remember, /forget N = delete one, /quit = leave.")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/memory":
            memories = store.all() if store else []
            print("\n".join(f"  {m.id}. {m.text}" for m in memories) or "  (nothing yet)")
        elif text.startswith("/forget"):
            n = text.removeprefix("/forget").strip()
            ok = store is not None and n.isdigit() and store.delete(int(n))
            print("  Deleted." if ok else "  Which one? Type /memory to see the numbers, then for example /forget 3.")
        elif text == "/new":
            chat.reset()
            print("(new conversation)")
        else:
            say(text)


if __name__ == "__main__":
    main()
