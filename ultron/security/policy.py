"""What ULTRON may do by itself, and what needs the user's yes.

    NORMAL        looking things up, new files in its own folder, sandboxed code    runs, logged
    PRIVILEGED    changes to the computer                                           asks first
    HIGH_IMPACT   deleting or replacing something, closing programs                 asks first

A yes covers one action only, and no answer means no. On the Permissions page the user can make any kind of action
stricter, and a few looser, within the limits in rules.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable


class Level(str, Enum):
    NORMAL = "normal"
    PRIVILEGED = "privileged"
    HIGH_IMPACT = "high-impact"


@dataclass(frozen=True)
class Action:
    """One thing a tool is about to do. Making one must change nothing; only do() acts."""
    summary: str                        # shown to the user when asking, and logged
    do: Callable[[], str]
    level: Level = Level.NORMAL


Approve = Callable[[Action], bool]


def nobody(action: Action) -> bool:
    """With no one there to ask, the answer is no."""
    return False


def allowed(action: Action, approve: Approve = nobody) -> bool:
    return action.level is Level.NORMAL or approve(action) is True
