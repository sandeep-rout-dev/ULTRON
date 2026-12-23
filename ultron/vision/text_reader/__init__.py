"""ULTRON's own text reader, trained from random weights (Phase 11, part 4).

lines.py finds and cuts out the lines of text; the network here reads each one, letter by letter, and was trained with CTC
(it may say "nothing new here" between letters, so nobody has to mark where each letter stands)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

# every character it can write down; a piece of practice text with anything else is left out
CHARS = "".join(chr(c) for c in range(32, 127)) + "₹€£°–—‘’“”•…©×é"


class Residual(nn.Module):
    """Looks along the line, so a letter is read together with its neighbours."""
    def __init__(self, width: int, far: int):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(width, width, 5, padding=2 * far, dilation=far, bias=False), nn.BatchNorm1d(width), nn.ReLU(),
                                  nn.Conv1d(width, width, 1, bias=False), nn.BatchNorm1d(width))

    def forward(self, x):
        return torch.relu(x + self.body(x))


class ReaderNet(nn.Module):
    """(batch, 1, 32, W) -> (batch, W // 2, characters + 1); 0 means "nothing new here"."""

    def __init__(self, width: int = 192):
        super().__init__()

        def conv(i, o, k=3, pad=1, step=1):
            return [nn.Conv2d(i, o, k, stride=step, padding=pad, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
        self.look = nn.Sequential(*conv(1, 32, step=2), *conv(32, 48), *conv(48, 48), nn.MaxPool2d((2, 1)),
                                  *conv(48, 96), *conv(96, 96), nn.MaxPool2d((2, 1)), *conv(96, width, (4, 3), (0, 1)))
        self.along = nn.Sequential(*[Residual(width, far) for far in (1, 2, 4, 1, 2, 4)])
        self.say = nn.Conv1d(width, len(CHARS) + 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.say(self.along(self.look(x).squeeze(2))).transpose(1, 2)


def as_labels(text: str) -> str:
    """What the network learns to say: three dots and the one sign for them look the same, so they are one sign."""
    return text.replace("...", "…")


def spell(best: np.ndarray) -> str:
    """The network's best guess for each place along the line -> the text."""
    new = np.concatenate(([True], best[1:] != best[:-1]))
    return "".join(CHARS[i - 1] for i in best[new & (best > 0)]).replace("…", "...")


class OwnReader:
    name = "ULTRON's own reader"

    def __init__(self, net: ReaderNet):
        self.net = net.eval()

    @classmethod
    def from_file(cls, path: str | Path | None = None) -> "OwnReader":
        from ...paths import TEXT_READER
        blob = torch.load(str(path or TEXT_READER), map_location="cpu", weights_only=True)
        if blob["chars"] != CHARS:
            raise ValueError("this reader was trained with other characters")
        net = ReaderNet(blob["width"])
        net.load_state_dict(blob["state"])
        return cls(net)

    @torch.inference_mode()
    def read_lines(self, lines: list[np.ndarray], most: int = 24_000) -> list[str]:
        """Cut-out lines (32 tall, any width) -> their text."""
        out, order = [""] * len(lines), sorted(range(len(lines)), key=lambda i: lines[i].shape[1])
        while order:
            n = 1
            while n < len(order) and (n + 1) * lines[order[n]].shape[1] <= most:
                n += 1
            some, order = order[:n], order[n:]
            wide = lines[some[-1]].shape[1]
            x = np.zeros((n, 1, 32, wide), np.float32)
            for k, i in enumerate(some):
                x[k, 0, :, :lines[i].shape[1]] = lines[i]
            best = self.net(torch.from_numpy(x)).argmax(2).numpy()
            for k, i in enumerate(some):
                out[i] = spell(best[k, :(lines[i].shape[1] + 1) // 2]).strip()
        return out

    def read(self, picture: np.ndarray):
        import cv2

        from ..screen_analysis import Line
        from .lines import cut, find_lines
        grey, found = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY), find_lines(picture)
        said = self.read_lines([cut(grey, f) for f in found])
        return [Line(t, f.cx - f.w / 2, f.cy - f.h / 2, f.w, f.h, f.angle) for f, t in zip(found, said) if t]
