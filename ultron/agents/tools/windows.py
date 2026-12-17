"""Reading windows, pressing named buttons, typing into named boxes, closing one window.

It uses Windows UI Automation, the same thing screen readers use, so it sees buttons and
boxes by name instead of guessing from pixels. It never types into a box Windows marks as
a password box, and never touches ULTRON's own window (it could answer its own questions).
"""
from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass, field
from typing import Callable

from ...security.policy import Action, Level
from .base import ToolError

PRESSABLE = {"Button", "MenuItem", "Hyperlink", "CheckBox", "RadioButton", "TabItem", "ListItem", "SplitButton", "TreeItem"}
TYPABLE = {"Edit", "Document", "ComboBox"}
SECRET = ("password", "passcode", "pin code", "pin:", "secret", "security code", "cvv", "card number")
MOST = 400                       # controls read from one window


@dataclass
class Control:
    name: str
    kind: str                            # UI Automation control type: Button, Edit, Text...
    password: bool = False
    value: str = ""
    press: Callable[[], None] = lambda: None
    type: Callable[[str], None] = lambda text: None


@dataclass
class Window:
    title: str
    pid: int
    handle: int = 0
    controls: Callable[[], list[Control]] = field(default=lambda: [])


# ---- the real thing, through pywinauto ----

def _escape(text: str) -> str:
    """type_keys treats these as commands; typed literally they need braces."""
    return "".join("{" + c + "}" if c in "{}+^%~()" else c for c in text)


def _uia_controls(w) -> list[Control]:
    out = []
    for e in w.descendants()[:MOST]:
        info = e.element_info
        kind = info.control_type or ""
        try:
            password = bool(info.element.CurrentIsPassword)
        except Exception:
            password = True                          # if Windows can't say, treat it as one
        value = ""
        if kind in TYPABLE and not password:
            try:
                value = e.iface_value.CurrentValue or ""
            except Exception:
                value = e.window_text() or ""

        def press(e=e):
            try:
                e.invoke()
            except Exception:
                e.click_input()

        def type_(text, e=e):
            e.set_focus()
            e.type_keys(_escape(text), with_spaces=True, with_newlines=True, with_tabs=True, pause=0.01)
        out.append(Control(info.name or "", kind, password, value, press, type_))
    return out


def desktop_windows() -> list[Window]:
    import pywintypes  # noqa: F401  (first: once PyTorch is loaded, Anaconda's older copy would be found instead)
    from pywinauto import Desktop
    found = []
    for w in Desktop(backend="uia").windows(visible_only=True):
        title = w.window_text()
        if title and title not in ("Program Manager", "Taskbar"):
            found.append(Window(title, w.element_info.process_id, w.handle or 0, lambda w=w: _uia_controls(w)))
    return found


def _post_close(handle: int) -> None:
    ctypes.windll.user32.PostMessageW(handle, 0x0010, 0, 0)           # WM_CLOSE: like pressing its X


# ---- finding things by name ----

def _pick(wanted: str, items: list, name: Callable, what: str):
    """The exact name wins, then the only one that contains it."""
    w = wanted.strip().lower()
    if not w:
        raise ToolError(f"which {what}?")
    exact = [i for i in items if name(i).strip().lower() == w]
    if exact:
        return exact[0]
    near = [i for i in items if w in name(i).lower()]
    if len(near) == 1:
        return near[0]
    if near:
        names = list(dict.fromkeys(name(i) for i in near))[:5]
        raise ToolError(f"which {what}: " + ", ".join(names) + "?")
    raise ToolError(f"there is no {what} called {wanted.strip()}")


def find_window(title: str, windows: Callable[[], list[Window]]) -> Window:
    win = _pick(title, windows(), lambda w: w.title, "window")
    if win.pid == os.getpid():
        raise ToolError("I don't press or type in my own window")
    return win


def _secret(c: Control) -> bool:
    return c.password or any(s in c.name.lower() for s in SECRET)


def read_window(text: str, windows=desktop_windows) -> Action:
    """'Notepad' -> what the window says: its text, then its buttons."""
    win = _pick(text, windows(), lambda w: w.title, "window")

    def do():
        content, labels, buttons = [], [], []
        for c in win.controls():
            if c.kind in TYPABLE:
                content.append("[a password box]" if _secret(c) else (c.value or c.name))
            elif c.kind == "Text" and c.name:
                labels.append(c.name)
            elif c.kind in PRESSABLE and c.name:
                buttons.append(c.name)
        parts = [win.title] + [t for t in dict.fromkeys(content + labels) if t.strip()]
        if buttons:
            parts.append("buttons: " + ", ".join(dict.fromkeys(buttons)))
        return " | ".join(parts)
    return Action(f"Read the window {win.title}", do)


def _parts(text: str, most: int) -> list[str]:
    parts = [p.strip() for p in text.split("|", most - 1)]
    if len(parts) < 2 or not all(parts[:2]):
        raise ToolError("say the window first, then what to use, like 'Notepad | Save'")
    return parts


def click(text: str, windows=desktop_windows) -> Action:
    """'Notepad | Save'"""
    title, button = _parts(text, 2)
    win = find_window(title, windows)
    target = _pick(button, [c for c in win.controls() if c.kind in PRESSABLE and c.name], lambda c: c.name, "button")

    def do():
        target.press()
        return "pressed"
    return Action(f"Press {target.name} in {win.title}", do, Level.HIGH_IMPACT)


def type_text(text: str, windows=desktop_windows) -> Action:
    """'Notepad | Text editor | hello', or 'Notepad | hello' when the window has one box."""
    parts = _parts(text, 3)
    win = find_window(parts[0], windows)
    boxes = [c for c in win.controls() if c.kind in TYPABLE]
    if len(parts) == 3:
        box, words = _pick(parts[1], boxes, lambda c: c.name, "box"), parts[2]
    else:
        docs = [c for c in boxes if c.kind == "Document"] or boxes
        if len(docs) != 1:
            raise ToolError("which box: " + ", ".join(c.name or c.kind for c in boxes[:5]) + "?" if boxes else
                            f"{win.title} has nowhere to type")
        box, words = docs[0], parts[1]
    if _secret(box):
        raise ToolError("I never type into password boxes")
    if not words:
        raise ToolError("type what?")

    def do():
        box.type(words)
        return "typed"
    shown = words if len(words) <= 60 else words[:60] + "…"
    return Action(f"Type \"{shown}\" into {box.name or box.kind} in {win.title}", do, Level.HIGH_IMPACT)


def close_window(text: str, windows=desktop_windows, post=_post_close) -> Action:
    """One window, as if its X was pressed, so it can still offer to save."""
    win = find_window(text, windows)

    def do():
        post(win.handle)
        return "asked it to close"
    return Action(f"Close the window {win.title} (it can still ask to save)", do, Level.HIGH_IMPACT)
