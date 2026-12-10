"""Text to speech. ULTRON's replies are cut into sentences, and each is spoken as soon as it is ready.

Piper (GPL-3.0) runs as a separate program in its own environment and is never imported here; ULTRON sends it
one line of text and reads back the WAV it writes. If Piper is missing, Windows' own voice is used."""
from __future__ import annotations

import json
import queue
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from ...paths import PIPER, VOICES

VOICE = "en_US-joe-medium"        # picked on dev sentences (scripts/pick_voice.py): WER 4.86% vs norman 9.73%
NO_WINDOW = 0x08000000
HERE = Path(__file__).resolve().parent


def sentences(text: str, longest: int = 220) -> list[str]:
    """'Hi. I opened it! Done?' -> ['Hi.', 'I opened it!', 'Done?']. Very long sentences are cut at commas."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)
    out = []
    for p in parts:
        while len(p) > longest:
            cut = p.rfind(", ", 0, longest)
            cut = cut + 1 if cut > 0 else p.rfind(" ", 0, longest)
            if cut <= 0:
                break
            out.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            out.append(p)
    return out


def speakable(text: str) -> str:
    """What a voice should read: no tool-call markers, no line breaks, no markdown."""
    text = re.sub(r"<\|[^|]*\|>", " ", text)
    text = re.sub(r"[*_`#>]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf
    data, rate = sf.read(str(path), dtype="float32", always_2d=False)
    return (data.mean(axis=1) if data.ndim == 2 else data), rate


class PiperVoice:
    """One Piper process kept running; each line of text becomes one WAV in a private temporary folder,
    which is read and deleted at once."""

    def __init__(self, voice: str = VOICE, speaker: int | None = None, length_scale: float | None = None,
                 python: Path = PIPER, folder: Path = VOICES, timeout: float = 60):
        model = Path(folder) / f"{voice}.onnx"
        if not Path(python).exists() or not model.exists():
            raise FileNotFoundError(f"Piper or the voice {voice} is missing; run scripts/setup_voice.py")
        self.name = voice if speaker is None else f"{voice}#{speaker}"
        self.timeout = timeout
        self._dir = tempfile.TemporaryDirectory(prefix="ultron_voice_")
        cmd = [str(python), "-m", "piper", "-m", str(model), "-d", self._dir.name]
        if speaker is not None:
            cmd += ["-s", str(speaker)]
        if length_scale is not None:
            cmd += ["--length-scale", str(length_scale)]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                      text=True, encoding="utf-8", creationflags=NO_WINDOW)
        self._written: queue.Queue[str] = queue.Queue()
        self._errors: list[str] = []
        threading.Thread(target=self._watch, daemon=True).start()
        self._lock = threading.Lock()

    def _watch(self) -> None:
        for line in self._proc.stderr:
            m = re.search(r"Wrote (.+\.wav)\s*$", line)
            if m:
                self._written.put(m.group(1))
            else:
                self._errors = (self._errors + [line.strip()])[-20:]
        self._written.put("")                     # the process ended

    def synth(self, text: str) -> tuple[np.ndarray, int]:
        line = re.sub(r"\s+", " ", text).strip()
        if not line:
            return np.zeros(0, dtype=np.float32), 22050
        with self._lock:
            if self._proc.poll() is not None:
                raise RuntimeError("Piper stopped: " + " | ".join(self._errors[-3:]))
            self._proc.stdin.write(line + "\n")
            self._proc.stdin.flush()
            try:
                path = self._written.get(timeout=self.timeout)
            except queue.Empty:
                raise RuntimeError(f"Piper took more than {self.timeout} s") from None
            if not path:
                raise RuntimeError("Piper stopped: " + " | ".join(self._errors[-3:]))
            p = Path(path)
            audio = _read_wav(p)
            p.unlink(missing_ok=True)
            return audio

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self._proc.stdin.close()
                self._proc.wait(5)
            except Exception:
                self._proc.kill()
        self._dir.cleanup()


class WindowsVoice:
    """Windows' own voices through WinRT (windows_voices.ps1). Slower to start; used when Piper is missing."""

    def __init__(self, voice: str = "Microsoft David", rate: float = 1.0):
        self.name, self.rate = voice, rate

    def synth_many(self, texts: list[str]) -> list[tuple[np.ndarray, int]]:
        with tempfile.TemporaryDirectory(prefix="ultron_voice_") as d:
            jobs = [{"voice": self.name, "rate": self.rate, "text": t, "out": str(Path(d) / f"{i}.wav")}
                    for i, t in enumerate(texts)]
            (Path(d) / "jobs.json").write_text(json.dumps(jobs), encoding="utf-8")
            subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
                            str(HERE / "windows_voices.ps1"), "-Jobs", str(Path(d) / "jobs.json")],
                           check=True, capture_output=True, timeout=60 + 10 * len(texts), creationflags=NO_WINDOW)
            return [_read_wav(Path(j["out"])) for j in jobs]

    def synth(self, text: str) -> tuple[np.ndarray, int]:
        return self.synth_many([text])[0]

    def close(self) -> None:
        pass


def make_voice():
    try:
        return PiperVoice()
    except FileNotFoundError:
        return WindowsVoice()


class Speaker:
    """Speaks replies one sentence at a time on a background thread. While it speaks, and for `tail` seconds
    after, `busy` is true, so the microphone can ignore ULTRON's own voice."""

    def __init__(self, voice=None, play=None, tail: float = 0.3):
        self.voice = voice
        self._play = play or _play_sounddevice
        self.tail = tail
        self._queue: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._quiet_at = 0.0
        self._speaking = False
        self.first_sound: float | None = None    # seconds from say() to the first sentence ready, last reply
        self._voice_lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _ready_voice(self):
        with self._voice_lock:
            if self.voice is None:
                self.voice = make_voice()
            return self.voice

    def warm(self) -> None:
        """Start the voice now (Piper takes a few seconds), so the first reply is spoken without waiting."""
        def go():
            try:
                self._ready_voice().synth("Ready.")
            except Exception:
                pass
        threading.Thread(target=go, daemon=True).start()

    @property
    def busy(self) -> bool:
        return self._speaking or not self._queue.empty() or time.monotonic() < self._quiet_at

    def say(self, text: str) -> None:
        self._stop.clear()
        self._queue.put((time.perf_counter(), sentences(speakable(text))))

    def stop(self) -> None:
        """Silence at once: drop what is waiting and cut the sentence being played."""
        self._stop.set()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass

    def _run(self) -> None:
        while True:
            asked, parts = self._queue.get()
            self._speaking = True
            try:
                voice = self._ready_voice()
                for i, part in enumerate(parts):
                    if self._stop.is_set():
                        break
                    audio, rate = voice.synth(part)
                    if i == 0:
                        self.first_sound = time.perf_counter() - asked
                    if self._stop.is_set():
                        break
                    self._play(audio, rate, self._stop)
            except Exception:
                pass                                  # a voice failure never stops ULTRON; the text is on screen
            finally:
                self._speaking = False
                self._quiet_at = time.monotonic() + self.tail

    def close(self) -> None:
        self.stop()
        if self.voice is not None:
            self.voice.close()


def _play_sounddevice(audio: np.ndarray, rate: int, stop: threading.Event) -> None:
    import sounddevice as sd
    sd.play(audio, rate)
    end = time.monotonic() + len(audio) / rate + 0.2
    while time.monotonic() < end and not stop.is_set():
        time.sleep(0.02)
    sd.stop()
