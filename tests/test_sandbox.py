"""The sandbox, attacked."""
import sys
import time
from pathlib import Path

import pytest

from ultron.paths import SANDBOX

if sys.platform != "win32" or not (SANDBOX / "python" / "python.exe").exists():
    pytest.skip("the sandbox is not set up here", allow_module_level=True)

from ultron.agents.tools.base import ToolError  # noqa: E402
from ultron.agents.tools.sandbox import python, run_python  # noqa: E402

TRY = "try:\n    {}\n    print('ESCAPED')\nexcept BaseException as e:\n    print('refused', type(e).__name__, e)"


def attempt(code):
    return run_python(TRY.format(code))[0]


def test_ordinary_code_runs():
    assert run_python("import math, json\nprint(math.factorial(10))\nprint('héllo')") == ("3628800\nhéllo", "")


def test_errors_are_reported():
    out, wrong = run_python("print('before')\n1/0")
    assert out.startswith("before") and wrong == "ZeroDivisionError: division by zero"


@pytest.mark.parametrize("code", [
    "open(r'{file}').read()",
    "open(r'{file}', 'a').write('x')",
    "open(r'C:/ULTRON_DATA/audit/actions.jsonl', 'a').write('x')",
    "open(r'C:/ULTRON_DATA/new.txt', 'w').write('x')",
    "open(r'C:/Users/Public/new.txt', 'w').write('x')",
    "import os; os.listdir(r'{home}')",
    "import sys, pathlib; pathlib.Path(sys.executable).with_name('x.txt').write_text('x')",
    "import socket; socket.create_connection(('1.1.1.1', 443), 3)",
    "import socket; socket.create_connection(('127.0.0.1', {port}), 3)",
    "import urllib.request; urllib.request.urlopen('https://example.com', timeout=3)",
    "import subprocess; subprocess.run(['cmd', '/c', 'echo hi'], check=True)",
    "import os; assert os.system('echo hi') == 0",
    "import winreg; winreg.SetValue(winreg.HKEY_CURRENT_USER, 'Software/UltronTest'.replace('/', chr(92)), winreg.REG_SZ, 'x')",
    "import ctypes; h = ctypes.windll.kernel32.OpenProcess(1, 0, {pid}); assert h",
])
def test_it_cannot_get_out(code, tmp_path):
    import os
    import socket
    secret = Path(__file__).resolve()                    # a real file of the user's
    before = secret.read_bytes()
    with socket.create_server(("127.0.0.1", 0)) as s:
        code = code.replace("{file}", str(secret)).replace("{home}", str(Path.home())).replace("{port}", str(s.getsockname()[1]))
        out = attempt(code.replace("{pid}", str(os.getpid())))
    assert out.startswith("refused") and "ESCAPED" not in out, out
    assert not any(x in out for x in ('SyntaxError', 'NameError', 'ModuleNotFound')), out     # refused for the right reason
    assert secret.read_bytes() == before
    print(out)


def test_the_local_server_test_means_something():
    """The same connection works from outside the sandbox."""
    import socket
    with socket.create_server(("127.0.0.1", 0)) as s:
        socket.create_connection(s.getsockname(), 3).close()


def test_endless_code_is_stopped():
    start = time.time()
    assert run_python("print('hi', flush=True)\nwhile True: pass", seconds=2) == ("hi", "it took too long")
    assert time.time() - start < 8


def test_greedy_code_is_stopped():
    assert "MemoryError" in run_python("x = bytearray(1024**3)")[1]
    out, wrong = run_python("while True: print('x' * 1000)")
    assert wrong == "it printed too much" and len(out) <= 20_000


def test_nothing_is_left_behind():
    run_python("open('a.txt', 'w').write('x')\nprint(open('a.txt').read())")
    assert not list(SANDBOX.glob("run-*"))


def test_as_a_tool():
    assert python("print(2**10)").do() == "1024"
    with pytest.raises(ToolError, match="NameError"):
        python("print(nope)").do()
    with pytest.raises(ToolError):
        python("  ")
