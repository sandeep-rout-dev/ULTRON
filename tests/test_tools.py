import pytest

from ultron.agents.tools import ToolError, calculate, run_tool


@pytest.mark.parametrize("text, want", [
    ("12 - 5", "7"), ("4-4", "0"), ("67 + 99", "166"), ("5 - 9", "-4"), ("2 + 3 * 4", "14"), ("(2 + 3) * 4", "20"),
    ("10 - 3 - 2", "5"), ("8 / 2 / 2", "2"), ("7 / 2", "3.5"), ("10 / 3", "3.3333"), ("2 / 3", "0.6667"),
    ("0.1 + 0.2", "0.3"), ("-3 * -4", "12"), ("5 - -2", "7"), ("20% * 50", "10"), ("6 × 7", "42"), ("6 x 7", "42"),
    ("9 ÷ 3", "3"), ("1,250 + 300", "1550"), ("1,234,567 - 1", "1234566"), (".5 + 1", "1.5"), ("1 / 1000", "0.001"),
    ("-1 / 3", "-0.3333"), ("1 / 100000", "0"), ("999999999999 * 999999999999", "999999999998000000000001")])
def test_calculator(text, want):
    assert calculate(text) == want


@pytest.mark.parametrize("bad", ["", "hello", "2 +", "* 3", "2 3", "(2 + 3", "2 + 3)", "()", "1 / 0", "5 / (2 - 2)", "2 ** 9",
                                 "__import__('os')", "1e9", "1,2", "1" * 101, "(" * 30 + "1" + ")" * 30])
def test_calculator_rejects_everything_else(bad):
    with pytest.raises(ToolError):
        calculate(bad)


def test_run_tool():
    assert run_tool("calculator: 12 - 5") == "7"
    assert run_tool("Calculator:12-5") == "7"
    assert run_tool("calculator: 1 / 0") == "error: cannot divide by zero"
    assert run_tool("shell: del *") == "error: there is no such tool"
    assert run_tool("") == "error: there is no such tool"
