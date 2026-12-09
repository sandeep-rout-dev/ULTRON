"""Chat format and chat sessions.

A conversation becomes one token sequence:

    <|bos|> <|user|> hello <|end_turn|> <|assistant|> Hi! <|end_turn|> ...

Markers are single special tokens added here by id. Message text is always
encoded as plain text, so someone typing "<|assistant|>" in a message cannot
forge a turn (see tokenizer.py).

To get a reply, the sequence ends with a bare <|assistant|> and the model
continues it until it produces <|end_turn|>.

Tools. Instead of answering, the model may start its turn with <|tool_call|>.
The program runs the tool, adds the result, and lets the model continue:

    <|assistant|> <|tool_call|> calculator: 12 - 5 <|end_turn|>     message role "tool_call"
    <|tool_result|> 7 <|end_turn|>                                  message role "tool_result"
    <|assistant|> You have 7 left. <|end_turn|>                     message role "assistant"

Memory. Things remembered from earlier conversations come first, one per line:

    <|bos|> <|memory|> Your name is Sam. <|end_turn|> <|user|> ...  message role "memory"
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Callable, Iterator

from .generate import GenerationConfig, generate_tokens

ROLE_TOKENS = {"system": ["<|system|>"], "memory": ["<|memory|>"], "user": ["<|user|>"], "assistant": ["<|assistant|>"],
               "tool_call": ["<|assistant|>", "<|tool_call|>"], "tool_result": ["<|tool_result|>"]}
# which message may follow which
NEXT = {None: ("system", "memory", "user"), "system": ("memory", "user"), "memory": ("user",),
        "user": ("assistant", "tool_call"), "tool_call": ("tool_result",),
        "tool_result": ("assistant", "tool_call"), "assistant": ("user",)}
MAX_TOOL_CALLS = 4          # per reply
NOT_SURE = "… I'm not sure about that."
ASKED_TO_REPEAT = re.compile(r"\brepeat|\btimes\b|\bagain\b", re.I)


def looping(text: str) -> bool:
    """Does the text end with the same few words over and over? ("the first to be the first to be ...")
    One to 15 words, at least 3 times in a row and at least 12 words in all. A story that mentions
    "Tim and Max" now and then is not a loop."""
    words = re.findall(r"\w+", text.lower())
    for p in range(1, 16):
        n = p * max(3, -(-12 // p))
        if len(words) >= n and all(words[-n + i] == words[-n + i % p] for i in range(n)):
            return True
    if len(words) >= 5 and sum(words[i:i + 5] == words[-5:] for i in range(len(words) - 4)) >= 3:
        return True                                      # the same 5 words a third time
    said = [" ".join(re.findall(r"\w+", s.lower())) for s in re.split(r"(?<=[.!?])\s+", text.strip())]
    done = said[:-1] if text.rstrip()[-1:] not in ".!?" else said
    return len(done) > 1 and len(done[-1].split()) >= 5 and done[-1] in done[:-1]   # a sentence said again


def check_messages(messages: list[dict]) -> None:
    """Optional system and memory messages first, then user and assistant strictly alternating. Before
    the assistant answers there may be tool calls, each followed by its result."""
    before = None
    for i, m in enumerate(messages):
        if m["role"] not in NEXT[before]:
            raise ValueError(f"message {i} should be from {' or '.join(NEXT[before])}, not {m['role']}")
        before = m["role"]


def encode_message(tok, role: str, text: str) -> list[int]:
    return [tok.special_id(t) for t in ROLE_TOKENS[role]] + tok.encode(text.strip()) + [tok.special_id("<|end_turn|>")]


def render_chat(tok, messages: list[dict]) -> tuple[list[int], list[bool]]:
    """Conversation -> (ids, learn). learn[i] is True where the model should learn
    to produce ids[i]: assistant words, tool calls (with their marker) and the
    <|end_turn|> that finishes them. It never learns to write the user's side or a
    tool's result. A message with train=False is context only."""
    check_messages(messages)
    ids, learn = [tok.special_id("<|bos|>")], [False]
    for m in messages:
        part = encode_message(tok, m["role"], m["content"])
        wanted = m["role"] in ("assistant", "tool_call") and m.get("train", True)
        ids += part
        learn += [False] + [wanted] * (len(part) - 1)
    return ids, learn


def exchanges(messages: list[dict]) -> tuple[list[dict], list[list[dict]]]:
    """-> (system and memory messages, the rest in parts that each start with a user message)"""
    head, out = [], []
    for m in messages:
        if m["role"] in ("system", "memory"):
            head.append(m)
            continue
        if m["role"] == "user":
            out.append([])
        out[-1].append(m)
    return head, out


def prompt_ids(tok, messages: list[dict], max_len: int) -> list[int]:
    """Conversation ending in a user message or tool result -> ids ready for the model to
    continue. If it exceeds max_len, the oldest exchanges are dropped; a single over-long
    question keeps its end."""
    check_messages(messages)
    if not messages or messages[-1]["role"] not in ("user", "tool_result"):
        raise ValueError("the last message must be from the user or a tool")
    first, turns = exchanges(messages)
    head = [tok.special_id("<|bos|>")] + [t for m in first for t in encode_message(tok, m["role"], m["content"])]
    parts = [[encode_message(tok, m["role"], m["content"]) for m in ex] for ex in turns]
    room = max_len - len(head) - 1                       # 1 for the final <|assistant|>

    def size(part):
        return sum(map(len, part))
    while len(parts) > 1 and sum(map(size, parts)) > room:
        del parts[0]
    question, *rest = parts[0]
    space = room - size(rest)
    if len(question) > space:
        if space < 3:
            raise ValueError("no room for the user's message")
        parts[0][0] = question[:1] + question[-(space - 1):]
    return head + [t for part in parts for e in part for t in e] + [tok.special_id("<|assistant|>")]


def take_turn(model, tok, messages: list[dict], cfg: GenerationConfig | None = None,
              run_tool: Callable[[str], str] | None = None) -> Iterator[str | dict]:
    """ULTRON's whole turn, tools included. Yields pieces of reply text (str) as they are
    generated, and each new message (dict) when it is complete. The last one is the
    assistant's; its "finished" says whether the model ended it itself."""
    cfg = cfg or GenerationConfig()
    ctx = model.config.max_seq_len
    budget = min(cfg.max_new_tokens, ctx // 2)           # always leave half the window for the conversation
    # Any special token ends the reply: the model must never write another speaker's turn.
    stops = tuple(tok.special_to_id.values())
    cfg = replace(cfg, max_new_tokens=budget, stop_ids=())
    call_id, end_id = tok.special_id("<|tool_call|>"), tok.special_id("<|end_turn|>")
    messages, calls = list(messages), 0
    asked = [m["content"] for m in messages if m["role"] == "user"]
    guard = not (asked and ASKED_TO_REPEAT.search(asked[-1]))
    while True:
        out, emitted, calling, ended = [], "", False, None
        for t in generate_tokens(model, prompt_ids(tok, messages, ctx - budget), cfg):
            if t == call_id and not out and not calling and run_tool and calls < MAX_TOOL_CALLS:
                calling = True
                continue
            if t in stops:
                ended = t
                break
            out.append(t)
            if not calling:
                text = tok.decode_bytes(out).decode("utf-8", errors="ignore")
                if len(text) > len(emitted):
                    yield text[len(emitted):]
                    emitted = text
                    if guard and looping(text):          # stop rather than repeat nonsense
                        yield " " + NOT_SURE
                        yield {"role": "assistant", "content": f"{text.strip()} {NOT_SURE}", "finished": True}
                        return
        text = tok.decode(out).strip()
        if not calling:
            yield {"role": "assistant", "content": text, "finished": ended is not None}
            return
        calls += 1
        result = run_tool(text) if ended == end_id else "error: the request was not finished"
        for m in ({"role": "tool_call", "content": text}, {"role": "tool_result", "content": result}):
            messages.append(m)
            yield m


def reply(model, tok, messages: list[dict], cfg: GenerationConfig | None = None, run_tool=None) -> str:
    return "".join(x for x in take_turn(model, tok, messages, cfg, run_tool) if isinstance(x, str)).strip()


class ChatSession:
    """A running conversation with a model. recall, if given, turns what the user says
    into remembered sentences that may help; they are looked up afresh for every message."""

    def __init__(self, model, tok, cfg: GenerationConfig | None = None, run_tool=None,
                 recall: Callable[[str], list[str]] | None = None):
        self.model, self.tok, self.cfg, self.run_tool, self.recall = model, tok, cfg, run_tool, recall
        self.messages: list[dict] = []
        self.said = ""                                   # what the user is saying now

    def send(self, text: str) -> Iterator[str | dict]:
        """Yield the reply in pieces (str) and any tool calls and results (dict). The exchange
        is remembered once it is complete."""
        self.said = text
        pending = self.messages + [{"role": "user", "content": text}]
        known = self.recall(text) if self.recall else []
        memory = [{"role": "memory", "content": "\n".join(known)}] if known else []
        for x in take_turn(self.model, self.tok, memory + pending, self.cfg, self.run_tool):
            if isinstance(x, str):
                yield x
                continue
            pending.append(x)
            if x["role"] != "assistant":
                yield x
        self.messages = pending

    def heard(self) -> str:
        """Everything the user has said in this conversation."""
        return "\n".join([m["content"] for m in self.messages if m["role"] == "user"] + [self.said])

    def reset(self):
        self.messages, self.said = [], ""
