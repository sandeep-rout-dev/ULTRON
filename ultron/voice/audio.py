"""Sound as numbers: 16 kHz mono float32 in [-1, 1] everywhere in ULTRON's voice code."""
from __future__ import annotations

from pathlib import Path

import numpy as np

RATE = 16_000


def resample(x: np.ndarray, src: int, dst: int = RATE) -> np.ndarray:
    """Change the sample rate by cutting or padding the spectrum (band-limited, no extra packages)."""
    x = np.asarray(x, dtype=np.float32)
    if src == dst or len(x) == 0:
        return x
    n = int(round(len(x) * dst / src))
    spec = np.fft.rfft(x)
    keep = n // 2 + 1
    out = np.zeros(keep, dtype=np.complex128)
    m = min(keep, len(spec))
    out[:m] = spec[:m]
    return (np.fft.irfft(out, n) * (n / len(x))).astype(np.float32)


def mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1) if x.ndim == 2 else x


def load(path: str | Path) -> np.ndarray:
    """Any file soundfile reads (wav, flac) -> 16 kHz mono float32."""
    import soundfile as sf
    data, rate = sf.read(str(path), dtype="float32", always_2d=False)
    return resample(mono(data), rate)


def from_int16(raw: bytes) -> np.ndarray:
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def to_int16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0


def db(x: np.ndarray) -> float:
    """Loudness in dB relative to full scale (silence is -100)."""
    return 20 * np.log10(max(rms(x), 1e-5))
