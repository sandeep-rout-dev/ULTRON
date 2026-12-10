""""Hey ULTRON": ULTRON's own wake-word model, trained from random weights (scripts/train_wake_word.py).

Features are log-mel energies (our code: 25 ms windows, 10 ms steps, 40 bands). The model is a small CNN that
reads 1.5 s of sound and says how sure it is that "Hey ULTRON" was just said."""
from __future__ import annotations

import collections
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..audio import RATE, db

WINDOW = int(1.5 * RATE)          # what the model reads at once
HOP = int(0.1 * RATE)             # how often it checks
N_FFT, STEP, BANDS = 400, 160, 40
FLOOR_DB = -55.0                  # quieter than this is not speech; the model is not asked


def _mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def mel_filters(bands: int = BANDS, n_fft: int = N_FFT, rate: int = RATE, low: float = 60.0, high: float = 7600.0) -> torch.Tensor:
    edges = 700.0 * (10 ** (np.linspace(_mel(low), _mel(high), bands + 2) / 2595.0) - 1.0)
    bins = np.fft.rfftfreq(n_fft, 1.0 / rate)
    fb = np.zeros((bands, len(bins)), dtype=np.float32)
    for i in range(bands):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        fb[i] = np.clip(np.minimum((bins - lo) / (mid - lo), (hi - bins) / (hi - mid)), 0, None)
    return torch.from_numpy(fb)


class Features(nn.Module):
    """(batch, samples) at 16 kHz -> (batch, 1, frames, bands) log-mel, each clip scaled to the same loudness."""

    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)
        self.register_buffer("fb", mel_filters(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x - x.mean(dim=1, keepdim=True)
        x = x / (x.abs().amax(dim=1, keepdim=True) + 1e-4)          # loudness does not matter, only the shape
        spec = torch.stft(x, N_FFT, STEP, window=self.window, center=False, return_complex=True).abs() ** 2
        mel = torch.einsum("mf,bft->btm", self.fb, spec)
        return torch.log(mel + 1e-6).unsqueeze(1)


class WakeNet(nn.Module):
    def __init__(self, width: int = 32):
        super().__init__()
        self.features = Features()

        def block(i, o, pool):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(pool))
        self.body = nn.Sequential(block(1, width, 2), block(width, width * 2, 2), block(width * 2, width * 2, 2),
                                  nn.Conv2d(width * 2, width * 4, 3, padding=1), nn.BatchNorm2d(width * 4), nn.ReLU())
        self.norm = nn.BatchNorm2d(1)
        self.head = nn.Linear(width * 4, 1)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """(batch, WINDOW samples) -> (batch,) logits."""
        h = self.body(self.norm(self.features(audio)))
        return self.head(h.amax(dim=(2, 3))).squeeze(1)


def load(path: str | Path) -> tuple[WakeNet, float]:
    blob = torch.load(str(path), map_location="cpu", weights_only=True)
    net = WakeNet(blob["width"])
    net.load_state_dict(blob["state"])
    net.eval()
    return net, float(blob["threshold"])


class WakeWord:
    """Checks the last 1.5 s every 0.1 s. Wakes when `hits` checks in a row are above the threshold, then
    stays quiet for `rest` seconds so one "Hey ULTRON" wakes it once."""

    def __init__(self, net: WakeNet, threshold: float, hits: int = 2, rest: float = 2.0):
        self.net, self.threshold, self.hits = net, threshold, hits
        self.rest = int(math.ceil(rest * RATE / HOP))
        self._buf = np.zeros(WINDOW, dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)
        self._streak = 0
        self._resting = 0
        self.last_score = 0.0

    @classmethod
    def from_file(cls, path, **kw) -> "WakeWord":
        net, threshold = load(path)
        return cls(net, threshold, **kw)

    def reset(self) -> None:
        self._buf[:] = 0
        self._pending = np.zeros(0, dtype=np.float32)
        self._streak = self._resting = 0

    @torch.no_grad()
    def scores(self, windows: np.ndarray) -> np.ndarray:
        return torch.sigmoid(self.net(torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32)))).numpy()

    def feed(self, audio: np.ndarray) -> bool:
        """Add sound; True if "Hey ULTRON" was heard in it."""
        self._pending = np.concatenate([self._pending, np.asarray(audio, dtype=np.float32)])
        woke = False
        while len(self._pending) >= HOP:
            self._buf = np.concatenate([self._buf[HOP:], self._pending[:HOP]])
            self._pending = self._pending[HOP:]
            if self._resting:
                self._resting -= 1
                continue
            self.last_score = float(self.scores(self._buf[None])[0]) if db(self._buf) > FLOOR_DB else -1.0
            self._streak = self._streak + 1 if self.last_score >= self.threshold else 0
            if self._streak >= self.hits:
                woke, self._streak, self._resting = True, 0, self.rest
        return woke


def stream_wakes(net: WakeNet, threshold: float, audio: np.ndarray, hits: int = 2, rest: float = 2.0,
                 batch: int = 512) -> list[float]:
    """Run the same rule as WakeWord over a whole recording at once (fast, for tests): times of each wake, in s."""
    audio = np.concatenate([np.zeros(WINDOW, dtype=np.float32), np.asarray(audio, dtype=np.float32)])
    starts = range(HOP, len(audio) - WINDOW + 1, HOP)
    probs = []
    with torch.no_grad():
        for i in range(0, len(starts), batch):
            idx = starts[i:i + batch]
            w = np.stack([audio[s:s + WINDOW] for s in idx])
            p = torch.sigmoid(net(torch.from_numpy(w))).numpy()
            p[[db(x) <= FLOOR_DB for x in w]] = -1.0          # too quiet: never counts, whatever the threshold
            probs.append(p)
    probs = np.concatenate(probs) if probs else np.zeros(0)
    wakes, streak, resting = [], 0, 0
    rest_steps = int(math.ceil(rest * RATE / HOP))
    for k, p in enumerate(probs):
        if resting:
            resting -= 1
            continue
        streak = streak + 1 if p >= threshold else 0
        if streak >= hits:
            wakes.append(starts[k] / RATE)              # end of the window, in the original recording
            streak, resting = 0, rest_steps
    return wakes
