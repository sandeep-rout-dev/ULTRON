"""Runs ULTRON's model on its own thread, so the window never freezes."""
from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot


class Brain(QObject):
    """Lives on a worker thread. Talk to it only through signals, and stop()."""
    ready = Signal(dict)            # about the model
    piece = Signal(str)             # a bit of the reply
    tool = Signal(dict)             # a tool call or its result
    finished = Signal(bool)         # the reply is over; True if it was stopped early
    asking = Signal(int, str)       # may ULTRON do this? answer() replies
    failed = Signal(str)

    def __init__(self, checkpoint: Path, memory: Path, threads: int = 8, rules: Path | None = None):
        super().__init__()
        self.checkpoint, self.memory, self.threads, self.rules = checkpoint, memory, threads, rules
        self._spoken = False
        self.chat = None
        self._stop, self._answered = threading.Event(), threading.Event()
        self._question, self._yes = 0, False

    @Slot()
    def load(self):
        try:
            import torch

            from scripts.generate import find_tokenizer
            from ultron.agents.toolbox import toolbox
            from ultron.agents.tools.files import Files
            from ultron.agents.tools.todo import ToDo
            from ultron.core.inference import GenerationConfig
            from ultron.core.inference.chat import ChatSession
            from ultron.core.language_model import load_model, read_meta
            from ultron.knowledge import encyclopedia
            from ultron.memory import MemoryStore, recall
            from ultron.paths import AUDIT, PERMISSIONS, TODO, WORKSPACE
            from ultron.security.audit import AuditLog
            from ultron.security.rules import Rules
            torch.set_num_threads(self.threads)
            tok = find_tokenizer(self.checkpoint, None)
            model, _ = load_model(self.checkpoint, expected_tokenizer_fingerprint=tok.fingerprint)
            store = MemoryStore(self.memory)             # opened here: a SQLite connection belongs to one thread
            chat = ChatSession(model, tok, GenerationConfig(max_new_tokens=256, temperature=0.0, repetition_penalty=1.0),
                               recall=lambda text: [m.text for m in recall(store, text)])
            box = chat.run_tool = toolbox(store, Files(WORKSPACE), ToDo(TODO), AuditLog(AUDIT), self._approve, chat.heard, encyclopedia(),
                                          rules=Rules(self.rules or PERMISSIONS))
            meta = read_meta(self.checkpoint)
            self.chat = chat
            self.ready.emit({"name": meta.get("run") or self.checkpoint.parent.name, "params": meta["num_params"],
                             "saved_at": meta.get("saved_at", ""), "tools": sorted(box.tools)})
        except Exception as e:                           # shown in the window instead of killing the thread
            self.failed.emit(f"ULTRON could not start: {e}")

    @Slot(str)
    def ask(self, text: str):
        self.chat.run_tool.new_turn(spoken=self._spoken)
        stopped, turn = False, self.chat.send(text)
        try:
            for x in turn:
                if self._stop.is_set():
                    stopped = True
                    break
                if isinstance(x, str):
                    self.piece.emit(x)
                else:
                    self.tool.emit(x)
        except Exception as e:
            self.failed.emit(f"Something went wrong: {e}")
            return
        finally:
            turn.close()
        self.finished.emit(stopped)

    def _approve(self, action) -> bool:
        """Ask the user and wait. Stopping, or closing the window, means no."""
        self._question += 1
        self._yes = False
        self._answered.clear()
        self.asking.emit(self._question, action.summary)
        while not self._answered.wait(0.1):
            if self._stop.is_set():
                return False
        return self._yes and not self._stop.is_set()

    @Slot()
    def reset(self):
        if self.chat:
            self.chat.reset()

    # These three are safe to call from any thread. begin() comes before each ask, in the window's
    # thread, so that a stop pressed before the reply has started still counts.
    def begin(self, spoken: bool = False):
        self._stop.clear()
        self._spoken = spoken

    def stop(self):
        self._stop.set()

    def answer(self, question: int, yes: bool):
        if question == self._question:                   # a late answer never counts for another question
            self._yes = yes
            self._answered.set()
