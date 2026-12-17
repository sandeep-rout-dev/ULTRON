"""The camera. Off until opened; one photo at a time; off again straight after."""
from __future__ import annotations

import importlib.util
import threading
from typing import Callable

import numpy as np

from .image_processing import VisionError


def camera_ready() -> bool:
    """Is the package that talks to the camera installed?"""
    return importlib.util.find_spec("cv2") is not None


def open_camera():
    import cv2
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    return camera


class Camera:
    """start() shows live pictures through `seen`; photo() gives the last one and turns the camera off; stop() just turns
    it off. `state` hears True when the camera goes on and False when it is off; `failed` gets a message."""

    def __init__(self, seen: Callable[[np.ndarray], None], state: Callable[[bool], None], failed: Callable[[str], None],
                 open_=open_camera):
        self.seen, self.state, self.failed, self._open = seen, state, failed, open_
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last: np.ndarray | None = None

    @property
    def on(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if not self.on:
            self._stop, self._last = threading.Event(), None
            self._thread = threading.Thread(target=self._run, args=(self._stop,), daemon=True)
            self._thread.start()

    def _run(self, stop: threading.Event) -> None:
        self.state(True)                                 # before it opens, so the dot is never late
        camera, problem = None, ""
        try:
            camera = self._open()
            misses = 0
            while not stop.is_set():
                ok, frame = camera.read()
                if ok:
                    misses, self._last = 0, np.ascontiguousarray(frame[:, :, ::-1])
                    self.seen(self._last)
                else:
                    misses += 1
                    if misses > 20:
                        raise VisionError("no picture came from the camera")
                stop.wait(0.03)
        except Exception as e:
            problem = str(e) or type(e).__name__
        finally:
            if camera is not None:
                camera.release()
            self.state(False)
        if problem and not stop.is_set():
            self.failed(problem)

    def photo(self) -> np.ndarray | None:
        picture = self._last
        self.stop()
        return picture

    def stop(self, wait: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(wait)
        self._last = None
