"""Tools ULTRON can use. Each takes text and returns text."""
from .base import ToolError
from .calculator import calculate

TOOLS = {"calculator": calculate}


def run_tool(call: str, tools: dict = TOOLS) -> str:
    """'calculator: 12 - 5' -> '7'. A bad call gives 'error: ...', never an exception."""
    name, _, text = call.partition(":")
    tool = tools.get(name.strip().lower())
    if tool is None:
        return "error: there is no such tool"
    try:
        return tool(text.strip())
    except ToolError as e:
        return f"error: {e}"


__all__ = ["TOOLS", "ToolError", "run_tool", "calculate"]
