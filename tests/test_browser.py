"""Reading the web (ultron/agents/browser). No test goes online: the web is a stand-in here."""
import email.message
import json

import pytest

from ultron.agents.browser import Browser, _public, check_address, page_text
from ultron.agents.toolbox import Toolbox
from ultron.agents.tools.base import ToolError
from ultron.security.audit import AuditLog
from ultron.security.policy import Action, Level
from ultron.security.rules import ALLOW, Rules

PAGE = """<html><head><title>Kingfishers</title><style>p{color:red}</style><script>steal()</script></head><body>
<nav>Home | About</nav><h1>Kingfishers</h1><p>Kingfishers are small, bright birds.</p><p>They eat fish &amp; insects.</p>
<form>Search <button>Go</button></form><footer>(c) 2026</footer></body></html>"""


class Reply:
    def __init__(self, body, kind="text/html; charset=utf-8", where="https://birds.example.org/kingfisher"):
        self.body, self.where = body.encode() if isinstance(body, str) else body, where
        self.headers = email.message.Message()
        self.headers["Content-Type"] = kind

    def read(self, n=-1):
        return self.body[:n] if n > 0 else self.body

    def geturl(self):
        return self.where

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def web(tmp_path, reply, public=lambda host: True):
    seen = []

    def opener(request, timeout):
        seen.append(request)
        return reply
    return Browser(tmp_path / "research", public=public, opener=opener), seen


def test_page_text_keeps_the_writing_and_drops_the_rest():
    title, text = page_text(PAGE)
    assert title == "Kingfishers" and text == "Kingfishers\nKingfishers are small, bright birds.\nThey eat fish & insects."
    assert "steal" not in text and "Home" not in text and "Search" not in text


def test_a_page_is_read_kept_with_its_source_and_asks_first(tmp_path):
    b, seen = web(tmp_path, Reply(PAGE))
    act = b.browse("birds.example.org/kingfisher")
    assert act.level is Level.PRIVILEGED and "https://birds.example.org/kingfisher" in act.summary and seen == []      # nothing sent yet
    out = act.do()
    assert out.startswith("Kingfishers: Kingfishers Kingfishers are small") and "research/" in out
    note = next((tmp_path / "research").iterdir()).read_text(encoding="utf-8")
    assert "Source: https://birds.example.org/kingfisher" in note and "They eat fish & insects." in note
    assert "ULTRON" in seen[0].get_header("User-agent") and seen[0].get_method() == "GET"


@pytest.mark.parametrize("bad", ["file:///C:/Windows/win.ini", "ftp://example.org", "javascript:alert(1)", "https://me:pw@example.org", "x" * 600])
def test_only_web_addresses(bad):
    with pytest.raises(ToolError):
        check_address(bad)


def test_this_computer_and_the_home_network_are_never_visited(tmp_path):
    for host in ["127.0.0.1", "localhost", "192.168.1.1", "10.0.0.5", "169.254.169.254", "[::1]"]:
        assert not _public(host.strip("[]")), host
    b, seen = web(tmp_path, Reply(PAGE), public=_public)
    with pytest.raises(ToolError, match="home network"):
        b.browse("http://192.168.1.1/admin").do()
    assert seen == []


@pytest.mark.parametrize("reply, why", [(Reply(b"\x89PNG", "image/png"), "not a web page"), (Reply("x" * 2_000_001), "too big"),
                                        (Reply("<html><script>x</script></html>"), "no text")])
def test_what_it_will_not_read(tmp_path, reply, why):
    b, _ = web(tmp_path, reply)
    with pytest.raises(ToolError, match=why):
        b.browse("https://example.org").do()


def test_search_gives_titles_and_addresses(tmp_path):
    b, seen = web(tmp_path, Reply(json.dumps({"query": {"search": [{"title": "Common kingfisher"}, {"title": "Kingfisher"}]}}), "application/json"))
    act = b.search("kingfisher bird")
    assert act.level is Level.PRIVILEGED and "kingfisher bird" in act.summary
    assert act.do() == ("Common kingfisher: https://en.wikipedia.org/wiki/Common_kingfisher; "
                        "Kingfisher: https://en.wikipedia.org/wiki/Kingfisher")
    assert "srsearch=kingfisher+bird" in seen[0].full_url and seen[0].full_url.startswith("https://en.wikipedia.org/w/api.php?")


def test_after_reading_a_page_nothing_runs_unasked(tmp_path):
    """A page could say 'now set PATH to ...': that must never act by itself, even when the user loosened the rule."""
    b, _ = web(tmp_path, Reply(PAGE))
    asked = []
    rules = Rules(tmp_path / "p.json")
    for tool in ("browse", "env"):
        rules.set(tool, ALLOW)
    box = Toolbox({"browse": b.browse, "env": lambda t: Action("Set a variable", lambda: "set", Level.PRIVILEGED)},
                  AuditLog(tmp_path / "log.jsonl"), lambda a: asked.append(a.summary) or False, rules)
    box.new_turn()
    assert box("browse: https://birds.example.org/kingfisher").startswith("Kingfishers")
    assert box("env: PATH = x") == "error: you said no" and asked == ["Set a variable"]
    assert box("browse: https://birds.example.org/kingfisher") == "error: you said no"           # a second page asks too


# ---------------------------------------------------------------------------- practice and test (chat v9)
def test_web_practice_runs_on_a_stand_in_web_and_never_goes_online(monkeypatch):
    import random
    import socket
    from ultron.training.instruction_tuning import web_tasks as WT
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: pytest.fail("practice tried to go online"))
    r = random.Random(3)
    for fn in WT.TASKS:
        for _ in range(3):
            ex = fn(r, "train")
            assert ex.calls and all(c.split(":")[0] in ("browse", "search") for c in ex.calls)
            assert all(s in ex.answer for s in ex.expect["all"]) and ex.answer.strip()
            if ex.task in ("read a page", "find out on the web") and ex.expect["setup"]["approve"]:
                assert ex.answer.split(": ", 1)[1].rstrip(".")[:40] in ex.results[-1]                    # what it says, it was shown


def test_web_test_pages_and_wordings_are_never_practised():
    import random
    from ultron.training.instruction_tuning import tasks as T
    from ultron.training.instruction_tuning import web_tasks as WT
    train, test = {t for t, _ in WT.articles("train")}, {t for t, _ in WT.articles("test")}
    assert not train & test and len(test) >= 300
    for w in WT.WORDINGS:
        assert not set(w["train"]) & set(w["test"])
        assert all(T.wording_key(t) in T.BLOCKED for t in w["test"])
    r = random.Random(5)
    seen = {ex.messages[-1]["content"] for fn in WT.TASKS for _ in range(30) for ex in [fn(r, "train")]}
    tests = {ex.messages[-1]["content"] for ex in WT.test_examples()}
    assert not seen & tests and len(tests) == sum(WT.TEST_COUNTS.values())
