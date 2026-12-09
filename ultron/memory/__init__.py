"""ULTRON's memory. It lives outside the model's weights, in a file you can read and delete."""
from ..agents.tools import ToolError
from .long_term.store import Memory, MemoryRefused, MemoryStore
from .retrieval.recall import recall


def remember_tool(store: MemoryStore, conv_id: int | None = None):
    """The tool ULTRON calls to remember something: 'remember: Your name is Sam.'"""
    def remember(text: str) -> str:
        try:
            store.add(text, conv_id=conv_id)
        except MemoryRefused as e:
            raise ToolError(str(e)) from None
        return "saved"
    return remember


__all__ = ["Memory", "MemoryRefused", "MemoryStore", "recall", "remember_tool"]
