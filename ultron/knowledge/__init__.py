"""What ULTRON can look up: an offline encyclopedia."""
from .encyclopedia import Encyclopedia, build, lookup_tool


def encyclopedia():
    """The encyclopedia, or None if it hasn't been built (scripts/build_encyclopedia.py)."""
    from ..paths import ENCYCLOPEDIA
    return Encyclopedia(ENCYCLOPEDIA) if ENCYCLOPEDIA.exists() else None


__all__ = ["Encyclopedia", "build", "encyclopedia", "lookup_tool"]
