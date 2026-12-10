"""The microphone, and finding where a spoken request starts and ends (our own code, no model).

Sound is only read while the microphone is on, stays in memory, and is never written to disk."""
from __future__ import annotations

import collections
import queue
import threading
from dataclasses import dataclass

import numpy as np

from .audio import RATE, db

FRAME = 480                       # 30 ms at 16 kHz


@dataclass
class Endpointer:
    """Feed 30 ms frames; get back a whole utterance once the speaker has been quiet for `quiet` seconds.

    Speech starts when the level is `start_db` above the room's noise (and above `floor_db`), and continues
    until it stays below noise + `stop_db` for `quiet` seconds. The noise level is tracked while nobody speaks."""
    start_db: float = 10.0
    stop_db: float = 6.0
    floor_db: float = -55.0
    quiet: float = 0.8
    shortest: float = 0.25
    longest: float = 30.0
    pre_roll: float = 0.3
    calibrate: float = 0.3        # the first moments only measure the room

    def __post_init__(self):
        self.noise = -60.0
        self._before = collections.deque(maxlen=max(1, int(self.pre_roll * RATE / FRAME)))
        self._speech: list[np.ndarray] = []
        self._loud = 0
        self._silent = 0
        self._heard = 0

    @property
    def in_speech(self) -> bool:
        return bool(self._speech)

    def reset(self) -> None:
        self._before.clear()
        self._speech, self._loud, self._silent = [], 0, 0

    def feed(self, frame: np.ndarray) -> np.ndarray | None:
        level = db(frame)
        self._heard += 1
        if self._heard * FRAME / RATE <= self.calibrate:
            self.noise = level if self._heard == 1 else 0.7 * self.noise + 0.3 * level
            self._before.append(frame)
            return None
        if not self._speech:
            if level > max(self.noise + self.start_db, self.floor_db):
                self._speech = list(self._before) + [frame]
                self._loud, self._silent = 1, 0
            else:
                # the room's noise: follow quickly downwards, slowly upwards
                self.noise = level if level < self.noise else 0.98 * self.noise + 0.02 * level
                self._before.append(frame)
            return None
        self._speech.append(frame)
        if level > max(self.noise + self.stop_db, self.floor_db):
            self._loud += 1
            self._silent = 0
        else:
            self._silent += 1
        length = len(self._speech) * FRAME / RATE
        if self._silent * FRAME / RATE >= self.quiet or length >= self.longest:
            audio = np.concatenate(self._speech)
            enough = self._loud * FRAME / RATE >= self.shortest
            self.reset()
            return audio if enough else None
        return None


class Microphone:
    """sounddevice input stream at 16 kHz mono. Frames go to `frames` (a queue) only while it is on."""

    def __init__(self, device=None):
        self.device = device
        self.frames: queue.Queue[np.ndarray] = queue.Queue(maxsize=2000)
        self._stream = None
        self._lock = threading.Lock()

    @property
    def on(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        import sounddevice as sd
        with self._lock:
            if self._stream is not None:
                return
            self._stream = sd.InputStream(samplerate=RATE, channels=1, dtype="float32", blocksize=FRAME,
                                          device=self.device, callback=self._callback)
            self._stream.start()

    def stop(self) -> None:
        with self._lock:
            if self._stream is None:
                return
            self._stream.stop()
            self._stream.close()
            self._stream = None
        while not self.frames.empty():           # nothing heard is kept
            try:
                self.frames.get_nowait()
            except queue.Empty:
                break

    def _callback(self, data, frames, time_info, status) -> None:
        try:
            self.frames.put_nowait(data[:, 0].copy())
        except queue.Full:
            pass
