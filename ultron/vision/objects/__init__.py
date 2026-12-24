"""Naming what a picture mainly shows (Phase 11, part 5): ULTRON's own small network, trained from random weights.

It knows 10 things and says "not sure" when its best guess is weak. Pictures are blue-green-red arrays, as OpenCV gives them."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

THINGS = ("person", "cat", "dog", "car", "bicycle", "chair", "bottle", "cup", "book", "laptop")
NOT_SURE = "not sure"
MEAN, SPREAD = 118.0, 65.0                                # about the average and spread of a photo's colours


class Block(nn.Module):
    """Two looks at the neighbourhood, with a shortcut past them, and a weight for each kind of feature."""

    def __init__(self, i: int, o: int, step: int, skip: float = 0.0):
        super().__init__()
        self.body = nn.Sequential(nn.BatchNorm2d(i), nn.ReLU(), nn.Conv2d(i, o, 3, step, 1, bias=False),
                                  nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, 1, 1, bias=False))
        self.weigh = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(o, o // 8, 1), nn.ReLU(), nn.Conv2d(o // 8, o, 1), nn.Sigmoid())
        self.past = nn.Identity() if i == o and step == 1 else nn.Sequential(
            nn.AvgPool2d(step, ceil_mode=True, count_include_pad=False) if step > 1 else nn.Identity(), nn.Conv2d(i, o, 1, bias=False))
        self.skip = skip                                  # how often this block is left out while training

    def forward(self, x):
        y = self.body(x)
        y = y * self.weigh(y)
        if self.training and self.skip:
            y = y * (torch.rand(len(y), 1, 1, 1) >= self.skip) / (1 - self.skip)
        return self.past(x) + y


class ObjectNet(nn.Module):
    """(batch, 3, H, W) -> (batch, 10); any size from 64 up, best near the size it was trained at."""

    def __init__(self, width: int = 48, blocks: tuple[int, ...] = (2, 2, 2, 2), skip: float = 0.0):
        super().__init__()
        self.first = nn.Sequential(nn.Conv2d(3, width // 2, 3, 2, 1, bias=False), nn.BatchNorm2d(width // 2), nn.ReLU(),
                                   nn.Conv2d(width // 2, width, 3, 1, 1, bias=False), nn.MaxPool2d(2))
        parts, i, n = [], width, 0
        for stage, many in enumerate(blocks):
            for k in range(many):
                o = width * 2 ** stage
                parts.append(Block(i, o, 2 if stage and k == 0 else 1, skip * n / max(sum(blocks) - 1, 1)))
                i, n = o, n + 1
        self.body = nn.Sequential(*parts, nn.BatchNorm2d(i), nn.ReLU())
        self.say = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(i, len(THINGS)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.say(self.body(self.first(x)))


def views(picture: np.ndarray, size: int) -> np.ndarray:
    """The picture as the network sees it: its shorter side brought to `size`, then the middle and both ends."""
    h, w = picture.shape[:2]
    s = size / min(h, w)
    big = cv2.resize(picture, (max(size, round(w * s)), max(size, round(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    h, w = big.shape[:2]
    return np.stack([big[(h - size) * k // 2:(h - size) * k // 2 + size, (w - size) * k // 2:(w - size) * k // 2 + size] for k in (0, 1, 2)])


def as_input(pictures: np.ndarray) -> torch.Tensor:
    """(n, H, W, 3) bytes -> what the network takes."""
    x = torch.from_numpy(np.ascontiguousarray(pictures)).permute(0, 3, 1, 2).float()
    return ((x - MEAN) / SPREAD).contiguous(memory_format=torch.channels_last)


class ObjectNamer:
    def __init__(self, net: ObjectNet, size: int, least: float):
        self.net, self.size, self.least = net.eval(), size, least

    @classmethod
    def load(cls, path: Path) -> "ObjectNamer":
        d = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(d["things"]) != THINGS:
            raise ValueError(f"{path} knows other things")
        net = ObjectNet(d["width"], tuple(d["blocks"]))
        net.load_state_dict(d["state"])
        return cls(net, d["size"], d["least"])

    @torch.inference_mode()
    def chances(self, picture: np.ndarray) -> np.ndarray:
        """How likely each of the 10 things is, from three views and their mirror images."""
        x = as_input(views(picture, self.size))
        return self.net(torch.cat([x, x.flip(3)])).float().softmax(1).mean(0).numpy()

    def name(self, picture: np.ndarray) -> tuple[str, float]:
        """-> (one of the 10 things or "not sure", how likely the best guess is)"""
        p = self.chances(picture)
        best = int(p.argmax())
        return (THINGS[best] if p[best] >= self.least else NOT_SURE), float(p[best])


def limit(chances: np.ndarray, right: np.ndarray, cost: float = 0.02) -> float:
    """The highest "not sure" limit that loses at most `cost` of the right names, in steps of 0.01."""
    best, good = chances.max(1), chances.argmax(1) == right
    ok = [t / 100 for t in range(100) if (good & (best < t / 100)).mean() <= cost + 1e-9]
    return max(ok)
