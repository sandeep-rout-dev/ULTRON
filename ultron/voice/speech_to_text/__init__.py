"""Speech to text: Whisper (faster-whisper, MIT) running on this computer. It only writes down what was said;
ULTRON's own model decides what to do with it."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...paths import WHISPER
from ..audio import RATE

SIZE = "base.en"          # picked on LibriSpeech dev-clean (scripts/pick_stt_model.py); see PHASE10_PLAN.md


@dataclass
class Heard:
    text: str
    seconds: float        # length of the audio
    took: float           # time spent transcribing

    @property
    def rtf(self) -> float:
        """Real-time factor: time to transcribe / length of the audio."""
        return self.took / max(self.seconds, 1e-6)


class Transcriber:
    def __init__(self, size: str = SIZE, folder: Path = WHISPER, threads: int = 8):
        from faster_whisper import WhisperModel
        path = Path(folder) / size
        if not (path / "model.bin").exists():
            raise FileNotFoundError(f"speech model {size} is not in {path}; run scripts/setup_voice.py")
        self.size = size
        self.model = WhisperModel(str(path), device="cpu", compute_type="int8", cpu_threads=threads, num_workers=1)

    def __call__(self, audio: np.ndarray, hotwords: str = "") -> Heard:
        """hotwords: names on this computer that the request may use (voice/names.py)."""
        start = time.perf_counter()
        audio = np.asarray(audio, dtype=np.float32)
        segments, _ = self.model.transcribe(audio, language="en", beam_size=5, vad_filter=False,
                                            condition_on_previous_text=False, without_timestamps=True, hotwords=hotwords or None)
        text = " ".join(s.text.strip() for s in segments).strip()
        return Heard(text, len(audio) / RATE, time.perf_counter() - start)
