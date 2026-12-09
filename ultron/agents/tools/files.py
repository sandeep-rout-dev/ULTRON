"""Files, in ULTRON's own folder and nowhere else."""
from __future__ import annotations

import ctypes
import re
from pathlib import Path

from ...security.policy import Action, Level
from .base import ToolError

BAD = re.compile(r'[<>:"|?*\x00-\x1f]')
RESERVED = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", re.I)
SHOWN = 200                     # characters of a file ULTRON reads; its window is small


def recycle(path: Path) -> None:
    """Move to the Windows Recycle Bin."""
    class Op(ctypes.Structure):
        _fields_ = [("hwnd", ctypes.c_void_p), ("func", ctypes.c_uint), ("src", ctypes.c_wchar_p), ("dst", ctypes.c_wchar_p),
                    ("flags", ctypes.c_ushort), ("aborted", ctypes.c_int), ("maps", ctypes.c_void_p), ("title", ctypes.c_wchar_p)]
    # delete; allow undo, no progress window, no "are you sure" (already asked), warn if it would be for good
    op = Op(None, 3, str(path) + "\0", None, 0x40 | 0x4 | 0x10 | 0x400 | 0x4000, 0, None, None)
    if ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op)) or op.aborted:
        raise ToolError("it could not be deleted")


class Files:
    def __init__(self, root: str | Path, recycle=recycle):
        self.root, self.recycle = Path(root), recycle
        self.root.mkdir(parents=True, exist_ok=True)
        self.root = self.root.resolve()

    def path(self, name: str) -> Path:
        """A path inside the folder, or ToolError."""
        name = name.strip().strip("\"'").replace("\\", "/")
        parts = [p for p in name.split("/") if p not in ("", ".")]
        if not parts:
            raise ToolError("which file?")
        if name.startswith("/") or ".." in parts:
            raise ToolError("that is outside my folder")
        for p in parts:
            if BAD.search(p) or RESERVED.fullmatch(p) or p != p.rstrip(". "):
                raise ToolError("that name is not allowed")
        out = (self.root / Path(*parts)).resolve()       # follows links
        if not out.is_relative_to(self.root) or out == self.root:
            raise ToolError("that is outside my folder")
        return out

    def _existing(self, name: str) -> Path:
        p = self.path(name)
        if not p.exists():
            raise ToolError(f"there is no {name.strip()}")
        return p

    def list(self, text: str) -> Action:
        folder = self._existing(text) if text.strip() not in ("", ".") else self.root
        if not folder.is_dir():
            raise ToolError("that is not a folder")
        return Action(f"List files in {folder}", lambda: ", ".join(sorted(p.name for p in folder.iterdir())) or "nothing")

    def read(self, text: str) -> Action:
        p = self._existing(text)
        if not p.is_file():
            raise ToolError("that is not a file")

        def do():
            with p.open("rb") as f:
                said = f.read(SHOWN * 4 + 1).decode("utf-8", errors="replace").strip()
            return (said[:SHOWN] + "…" if len(said) > SHOWN else said) or "(empty)"
        return Action(f"Read {p}", do)

    def write(self, text: str) -> Action:
        """'shopping.txt | milk and eggs'"""
        name, bar, content = text.partition("|")
        if not bar:
            raise ToolError("say the file and what to write")
        p, content = self.path(name), content.strip()
        if p.is_dir():
            raise ToolError("that is a folder")

        def save(mode):
            def do():
                p.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with p.open(mode, encoding="utf-8") as f:
                        f.write(content + "\n")
                except FileExistsError:                  # made since we looked, and nobody agreed to replace it
                    raise ToolError("that file already exists") from None
                return "saved"
            return do
        if p.exists():
            return Action(f"Replace what is in {p}", save("w"), Level.HIGH_IMPACT)
        return Action(f"Create {p}", save("x"))

    def folder(self, text: str) -> Action:
        p = self.path(text)
        if p.exists():
            raise ToolError("that already exists")

        def do():
            p.mkdir(parents=True)
            return "made"
        return Action(f"Make the folder {p}", do)

    def delete(self, text: str) -> Action:
        p = self._existing(text)

        def do():
            self.recycle(p)
            return "deleted"
        inside = f" and the {sum(1 for _ in p.rglob('*'))} things in it" if p.is_dir() else ""
        return Action(f"Move {p}{inside} to the Recycle Bin", do, Level.HIGH_IMPACT)
