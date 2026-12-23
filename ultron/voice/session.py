"""Talking to ULTRON: press to talk, or "Hey ULTRON". Ties the microphone, wake word, speech to text and voice
together on one background thread. It only hands over text; it has no way to approve anything."""
from __future__ import annotations

import queue
import threading
import time
from typing import Callable

import numpy as np

from .audio import RATE
from .microphone import Endpointer, Microphone
from .text_norm import normalize
from .names import fit, hints, ordinary
from .tidy import tidy

# What Whisper tends to "hear" in noise or silence. Dropped when the whole transcript is one of these.
PHANTOMS = {"", "you", "thank you", "thanks for watching", "thank you for watching", "bye", "okay", "so", "the end",
            "i'm sorry", "thank you very much"}

OFF, WAITING, LISTENING, THINKING = "off", "waiting", "listening", "thinking"


class VoiceSession:
    """`heard(text)` is called with each request; `state(name)` with off / waiting / listening / thinking.
    The microphone is on only in waiting and listening. Everything starts off."""

    def __init__(self, heard: Callable[[str], None], state: Callable[[str], None] = lambda s: None,
                 speaker=None, mic: Microphone | None = None, transcriber: Callable | None = None,
                 wake: Callable | None = None,
                 endpointer: Callable[[], Endpointer] = Endpointer, give_up: float = 8.0, names: Callable[[], list[str]] | None = None):
        self.heard, self.on_state, self.names = heard, state, names       # names: what is on the computer now (voice/names.py)
        self.speaker = speaker
        self.mic = mic or Microphone()
        self._make_stt, self._make_wake = transcriber, wake  # functions that load them, called on first use
        self._stt = self._wake = None
        self._new_endpointer = endpointer
        self.give_up = give_up
        self.wake_mode = False
        self.mode = OFF
        self._orders: queue.Queue[str] = queue.Queue()
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ called from the window
    def talk(self) -> None:
        """Listen for one request now."""
        self._orders.put("talk")

    def set_wake(self, on: bool) -> None:
        self._orders.put("wake on" if on else "wake off")

    def cancel(self) -> None:
        """Stop listening (the wake-word switch stays as it is)."""
        self._orders.put("cancel")

    def close(self) -> None:
        self._closed.set()
        self._thread.join(3)
        self.mic.stop()

    # ------------------------------------------------------------------ the thread
    def _set(self, mode: str) -> None:
        if mode in (WAITING, LISTENING):
            self.mic.start()
        else:
            self.mic.stop()
        if mode != self.mode:
            self.mode = mode
            self.on_state(mode)

    def _rest(self) -> str:
        return WAITING if self.wake_mode else OFF

    def _run(self) -> None:
        self._end, self._started = self._new_endpointer(), 0.0
        while not self._closed.is_set():
            try:
                self._step()
            except Exception as e:                              # no microphone, a model missing, ...
                self.wake_mode = False
                self.mic.stop()
                self.mode = OFF
                self.on_state(f"error: {e}")

    def _step(self) -> None:
        try:
            order = self._orders.get_nowait()
        except queue.Empty:
            order = None
        if order == "talk":
            self._end, self._started = self._new_endpointer(), time.monotonic()
            self._set(LISTENING)
        elif order == "wake on":
            if self._wake is None and self._make_wake is not None:
                self._wake = self._make_wake()
            self.wake_mode = True
            if self.mode == OFF:
                self._set(WAITING)
        elif order == "wake off":
            self.wake_mode = False
            if self.mode == WAITING:
                self._set(OFF)
        elif order == "cancel":
            self._set(self._rest())

        if self.mode not in (WAITING, LISTENING):
            time.sleep(0.03)
            return
        try:
            frame = self.mic.frames.get(timeout=0.1)
        except queue.Empty:
            frame = None
        if self.speaker is not None and self.speaker.busy:          # never listen to ULTRON's own voice
            self._end.reset()
            if self._wake is not None:
                self._wake.reset()
            self._started = time.monotonic()
            return
        if self.mode == WAITING:
            if frame is not None and self._wake is not None and self._wake.feed(frame):
                self._end, self._started = self._new_endpointer(), time.monotonic()
                self._set(LISTENING)
            return
        utterance = self._end.feed(frame) if frame is not None else None
        if utterance is None:
            if not self._end.in_speech and time.monotonic() - self._started > self.give_up:
                self._set(self._rest())                             # nobody spoke
            return
        self._set(THINKING)
        text = self.transcribe(utterance)
        if text:
            self.heard(text)
        self._set(self._rest())
    def transcribe(self, audio: np.ndarray) -> str:
        if self._stt is None:
            self._stt = self._make_stt()
        names = self.names() if self.names else []
        text = (self._stt(audio, hotwords=hints(names)) if names else self._stt(audio)).text.strip()
        if normalize(text) in PHANTOMS and len(audio) < 3 * RATE:
            return ""
        return fit(tidy(text), names, ordinary()) if names else tidy(text)
