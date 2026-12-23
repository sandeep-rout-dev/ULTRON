import json
import os
import threading
import time

import pytest
import torch  # noqa: F401  (before Qt, see scripts/app.py)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QEventLoop, QObject, Qt, QTimer, Signal, Slot  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox  # noqa: E402

from ultron.interface import data  # noqa: E402
from ultron.interface.pages.training import nice_ticks  # noqa: E402
from ultron.interface.window import Window  # noqa: E402


class FakeBrain(QObject):
    """Replies at once, without a model. Not a Brain: Qt runs a slot that a subclass overrides on the wrong thread."""
    ready, piece, tool, finished, failed = Signal(dict), Signal(str), Signal(dict), Signal(bool), Signal(str)
    asking = Signal(int, str)

    def __init__(self):
        super().__init__()
        self.resets, self._stop, self.answers = 0, threading.Event(), []

    def begin(self, spoken=False):
        self._stop.clear()
        self.spoken = spoken

    def stop(self):
        self._stop.set()

    def answer(self, question, yes):
        self.answers.append((question, yes))

    @Slot()
    def load(self):
        self.ready.emit({"name": "test", "params": 1_000_000, "saved_at": "today", "tools": ["calculator"]})

    @Slot(str)
    def ask(self, text):
        if text == "break":
            self.failed.emit("Something went wrong: test")
        elif text == "delete":
            self.asking.emit(7, "Move <b>a.txt</b> to the Recycle Bin")
            end = time.time() + 5
            while not self.answers and time.time() < end:      # waits for the answer, as the real one does
                time.sleep(0.01)
            self.finished.emit(False)
        elif text == "wait":
            self.piece.emit("One ")
            self.finished.emit(self._stop.wait(5))
        else:
            self.tool.emit({"role": "tool_call", "content": "calculator: 2 + 2"})
            self.tool.emit({"role": "tool_result", "content": "4"})
            self.piece.emit("It is <b>4</b>")
            self.piece.emit(".")
            self.finished.emit(False)

    @Slot()
    def reset(self):
        self.resets += 1


def wait(ms):
    """Like QTest.qWait, which keeps Python's lock and so starves the other threads."""
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def until(test, seconds=5):
    end = time.time() + seconds
    while not test() and time.time() < end:
        wait(10)
    assert test()


@pytest.fixture
def window(tmp_path):
    app = QApplication.instance() or QApplication([])
    w = Window(memory=tmp_path / "m.db", runs=tmp_path / "runs", brain=FakeBrain(), log=tmp_path / "log.jsonl",
               settings=tmp_path / "settings.json", rules=tmp_path / "permissions.json")
    w.show()
    until(lambda: w.chat.ready)
    yield w
    w.close()
    app.processEvents()


def said(w):
    return [x.text() for x in w.chat.findChildren(QLabel) if x.objectName() in ("me", "ultron", "note")]


def test_a_conversation(window):
    w = window
    w.chat.entry.setPlainText("what is 2 + 2?")
    QTest.keyClick(w.chat.entry, Qt.Key_Return)
    until(lambda: not w.chat.busy)
    assert said(w) == ["what is 2 + 2?", "Calculator: 2 + 2 = 4", "It is <b>4</b>."]
    bubbles = [x for x in w.chat.findChildren(QLabel) if x.objectName() in ("me", "ultron")]
    assert all(x.textFormat() == Qt.PlainText for x in bubbles)      # replies cannot inject formatting
    QTest.mouseClick(w.chat.new, Qt.LeftButton)
    until(lambda: said(w) == [] and w.brain.resets == 1)


def test_nothing_is_sent_twice_or_empty(window):
    w, asked = window, []
    w.chat.asked.connect(asked.append)
    w.chat.entry.setPlainText("   ")
    w.chat.send()
    assert asked == []
    w.chat.entry.setPlainText("wait")
    w.chat.send()
    w.chat.entry.setPlainText("again")
    w.chat.send()                                        # still replying
    assert asked == ["wait"] and w.chat.entry.toPlainText() == "again"
    w.brain.stop()
    until(lambda: not w.chat.busy)


def test_stop_button(window):
    w = window
    w.chat.entry.setPlainText("wait")
    w.chat.send()
    until(lambda: "One " in said(w))
    assert w.chat.button.text() == "Stop"
    QTest.mouseClick(w.chat.button, Qt.LeftButton)
    until(lambda: not w.chat.busy)
    assert w.chat.button.text() == "Send" and said(w)[-1].startswith("Stopped")


def test_an_error_is_shown_and_chat_goes_on(window):
    w = window
    w.chat.entry.setPlainText("break")
    w.chat.send()
    until(lambda: not w.chat.busy)
    assert "Something went wrong: test" in said(w)
    w.chat.entry.setPlainText("hi")
    w.chat.send()
    until(lambda: not w.chat.busy)
    assert said(w)[-1].startswith("It is")


def test_shift_enter_is_a_new_line(window):
    e = window.chat.entry
    e.setPlainText("")
    QTest.keyClicks(e, "a")
    QTest.keyClick(e, Qt.Key_Return, Qt.ShiftModifier)
    QTest.keyClicks(e, "b")
    assert e.toPlainText() == "a\nb"


def test_memory_page(window, monkeypatch):
    w = window
    w.nav.button(2).click()
    p = w.memory
    p.entry.setText("Your name is Sam.")
    p.add()
    assert [p.list.item(i).text() for i in range(p.list.count())] == ["Your name is Sam."]
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: shown.append(a[2]))
    p.entry.setText("Your password is 1234.")
    p.add()
    assert p.list.count() == 1 and "not saved" in shown[0]
    p.list.setCurrentRow(0)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.No)
    p.delete()
    assert p.list.count() == 1                           # nothing is deleted without a yes
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes)
    p.delete()
    assert p.list.count() == 0 and p.store.all() == []


def test_every_page_opens(window):
    for i in range(len(window.nav.buttons())):
        window.nav.button(i).click()
        wait(20)
        assert window.stack.currentIndex() == i
        assert not window.grab().isNull()


def make_run(root, name, steps=300, total=1000, summary=None):
    d = root / name
    d.mkdir(parents=True)
    (d / "train_config.json").write_text("{}")
    (d / "train_log.jsonl").write_text("".join(json.dumps({"step": s, "loss": 3 - s / 500}) + "\n" for s in range(25, steps + 1, 25)) + '{"st')
    (d / "eval.jsonl").write_text('{"step": 0, "mean": 3.5}\n{"step": 250, "mean": 2.5}\n')
    (d / "console.log").write_text(f"[x] step   {steps}/{total}  loss 2.4  lr 1e-4  gnorm 0.5  4,000 tok/s  ETA 1.50h\n")
    if summary:
        (d / "summary.json").write_text(json.dumps(summary))
    return d


def test_training_page(window, tmp_path):
    make_run(tmp_path / "runs", "v9")
    window.nav.button(4).click()
    t = window.training
    assert t.runs.currentText() == "v9" and t.bar.value() == 300
    assert t.state.text() == "Running  ·  step 300 of 1,000  ·  about 1 h 30 min left"
    assert t.table.rowCount() == 2 and t.table.item(0, 0).text() == "250"      # newest first
    assert len(t.chart.points) == 12 and t.chart.nearest(60) == 1 and t.chart.nearest(1e9) == 11
    t.chart.hover = 60
    assert not t.chart.grab().isNull()


def test_run_states(tmp_path):
    done = data.read_run(make_run(tmp_path, "a", summary={"stopped_because": "finished", "max_steps": 1000}))
    assert (done.state, done.step, done.eta_hours) == ("Finished", 1000, None)
    d = make_run(tmp_path, "b")
    for f in d.iterdir():
        os.utime(f, (time.time() - 3600,) * 2)
    assert data.read_run(d).state == "Stopped"
    assert data.list_runs(tmp_path) == ["a", "b"]
    assert data.list_runs(tmp_path / "none") == []


def test_small_helpers():
    assert data.smooth([(1, 2.0), (2, 4.0), (3, 6.0)], 2) == [(1, 2.0), (2, 3.0), (3, 5.0)]
    assert data.hours(0.5) == "30 min" and data.hours(1.999) == "2 h 00 min"
    assert nice_ticks(3.2) == [0, 1, 2, 3] and nice_ticks(4240, 5) == [0, 1000, 2000, 3000, 4000]
    assert all(0 <= full <= 1 for _, _, full in data.system_status())


def answer_box(press):
    """Press a button in the question that is about to appear."""
    seen = []

    def go():
        box = QApplication.activeModalWidget()
        if not isinstance(box, QMessageBox):
            QTimer.singleShot(20, go)
            return
        seen.append((box.text(), box.textFormat(), box.defaultButton().text()))
        press(box)
    QTimer.singleShot(20, go)
    return seen


@pytest.mark.parametrize("press, yes", [
    (lambda box: next(b for b in box.buttons() if b.text() == "Allow once").click(), True),
    (lambda box: next(b for b in box.buttons() if b.text() == "Don't allow").click(), False),
    (lambda box: QTest.keyClick(box, Qt.Key_Escape), False)])
def test_ultron_asks_first(window, press, yes):
    seen = answer_box(press)
    window.chat.entry.setPlainText("delete")
    window.chat.send()
    until(lambda: window.brain.answers)
    assert window.brain.answers == [(7, yes)]
    text, fmt, default = seen[0]
    assert "<b>a.txt</b>" in text and fmt == Qt.PlainText and default == "Don't allow"


def test_no_answer_means_no(tmp_path):
    from ultron.interface.brain import Brain
    from ultron.security.policy import Action, Level
    act, b, got = Action("x", lambda: "", Level.HIGH_IMPACT), Brain(tmp_path, tmp_path), []

    def ask(then):
        b.begin()
        t = threading.Thread(target=lambda: got.append(b._approve(act)))
        t.start()
        time.sleep(0.2)
        then()
        t.join(3)
        assert not t.is_alive()
        return got[-1]
    assert ask(lambda: b.answer(1, True)) is True
    assert ask(lambda: (b.answer(1, True), b.stop())) is False           # an answer to an older question
    assert ask(lambda: b.answer(3, False)) is False
    assert ask(b.stop) is False
    assert ask(lambda: b.answer(5, True)) is True


def test_activity(window, tmp_path):
    from ultron.security.audit import AuditLog
    log = AuditLog(tmp_path / "log.jsonl")
    for event in ("started", "done"):
        log.add(event, "write_file", "normal", "Create notes.txt", "saved")
    log.add("refused", "delete_file", "high-impact", "Delete notes.txt")
    window.stack.setCurrentWidget(window.activity)
    texts = [window.activity.list.item(i).text() for i in range(window.activity.list.count())]
    assert len(texts) == 2 and "You said no: Delete" in texts[0] and "Done: Create" in texts[1]
    assert not window.activity.warning.isVisible()
    log.path.write_text(log.path.read_text(encoding="utf-8").replace("Create", "Destroy"), encoding="utf-8")
    window.activity.refresh()
    assert window.activity.warning.isVisible()


# ---------------------------------------------------------------------------- voice (Phase 10)
class FakeSpeaker:
    def __init__(self):
        self.said, self.stops, self.busy = [], 0, False

    def say(self, text):
        self.said.append(text)

    def stop(self):
        self.stops += 1

    def warm(self):
        pass

    def close(self):
        pass


class FakeVoice:
    def __init__(self, heard, state, speaker):
        self.heard, self.state, self.speaker, self.orders = heard, state, speaker, []

    def talk(self):
        self.orders.append("talk")

    def set_wake(self, on):
        self.orders.append(f"wake {on}")

    def close(self):
        self.orders.append("close")


@pytest.fixture
def voiced(tmp_path):
    app = QApplication.instance() or QApplication([])
    made = []

    def voice(heard, state, speaker):
        made.append(FakeVoice(heard, state, speaker))
        return made[-1]
    w = Window(memory=tmp_path / "m.db", runs=tmp_path / "runs", brain=FakeBrain(), log=tmp_path / "log.jsonl",
               voice=voice, speaker=FakeSpeaker, wake_ready=True, settings=tmp_path / "settings.json", rules=tmp_path / "permissions.json")
    w.show()
    until(lambda: w.chat.ready)
    yield w, made
    w.close()
    app.processEvents()


def test_voice_is_off_until_asked(voiced):
    w, made = voiced
    assert w.voice is None and w.speaker is None and made == []
    assert not w.chat.dot.isVisible() and not w.chat.wake_box.isChecked() and not w.chat.speak_box.isChecked()
    w.chat.mic.click()
    assert made and made[0].orders == ["talk"]
    w.chat.wake_box.setChecked(True)
    assert made[0].orders == ["talk", "wake True"]


def hear(w, made, text):
    if not made:
        w.chat.mic.click()
    made[0].heard(text)
    wait(50)


def test_what_was_heard_waits_in_the_box_then_is_sent(voiced):
    w, made = voiced
    w.chat.CHECK = 1
    hear(w, made, "what is 2 + 2")
    assert w.chat.entry.toPlainText() == "what is 2 + 2" and said(w) == []      # shown first, not sent
    assert w.chat.check.isVisible() and "1 s" in w.chat.check.text()
    until(lambda: "It is <b>4</b>." in said(w))
    assert said(w)[0] == "what is 2 + 2"
    assert w.chat.entry.toPlainText() == "" and not w.chat.check.isVisible()


def test_a_misheard_word_can_be_put_right(voiced):
    w, made = voiced
    w.chat.CHECK = 1
    asked = []
    w.chat.asked.connect(asked.append)
    hear(w, made, "read Inzakosal.txt")
    QTest.keyClick(w.chat.entry, Qt.Key_Backspace)              # any key stops the countdown
    wait(1300)
    assert asked == [] and w.chat.entry.toPlainText() == "read Inzakosal.tx"
    w.chat.entry.setPlainText("read zakozol.txt")
    QTest.keyClick(w.chat.entry, Qt.Key_Return)
    assert asked == ["read zakozol.txt"]


def test_a_click_in_the_box_stops_the_countdown(voiced):
    w, made = voiced
    w.chat.CHECK = 1
    hear(w, made, "open notepad")
    QTest.mouseClick(w.chat.entry.viewport(), Qt.LeftButton)
    wait(1300)
    assert said(w) == [] and w.chat.entry.toPlainText() == "open notepad"


def test_enter_sends_what_was_heard_at_once_and_only_once(voiced):
    w, made = voiced
    w.chat.CHECK = 1
    asked = []
    w.chat.asked.connect(asked.append)
    hear(w, made, "open notepad")
    QTest.keyClick(w.chat.entry, Qt.Key_Return)
    wait(1300)
    assert asked == ["open notepad"]


def test_escape_drops_what_was_heard(voiced):
    w, made = voiced
    w.chat.CHECK = 1
    hear(w, made, "open notepad")
    w._escape()
    wait(1300)
    assert said(w) == [] and w.chat.entry.toPlainText() == ""
    w.chat.entry.setPlainText("my own words")
    w._escape()
    assert w.chat.entry.toPlainText() == "my own words"        # Esc never throws away typing


def test_saying_it_again_replaces_what_was_heard(voiced):
    w, made = voiced
    w.chat.CHECK = 1
    asked = []
    w.chat.asked.connect(asked.append)
    hear(w, made, "open not bad")
    made[0].state("listening")                                 # Talk, or "Hey ULTRON", again
    wait(1300)
    assert asked == []
    made[0].heard("open notepad")
    until(lambda: asked)
    assert asked == ["open notepad"]


def test_what_was_heard_never_replaces_or_sends_typed_text(voiced):
    w, made = voiced
    w.chat.CHECK = 1
    w.chat.entry.setPlainText("write this to notes.txt:")
    hear(w, made, "buy milk")
    wait(1300)
    assert said(w) == [] and w.chat.entry.toPlainText() == "write this to notes.txt: buy milk"


def test_a_new_conversation_drops_what_was_heard(voiced):
    w, made = voiced
    w.chat.CHECK = 1
    hear(w, made, "open notepad")
    w.chat.new.click()
    wait(1300)
    assert said(w) == [] and w.chat.entry.toPlainText() == ""


def test_microphone_dot_follows_the_state(voiced):
    w, made = voiced
    w.chat.mic.click()
    made[0].state("listening")
    until(lambda: w.chat.dot.isVisible())
    assert w.chat.mic.text() == "Listening\u2026"
    made[0].state("thinking")
    until(lambda: not w.chat.dot.isVisible())
    made[0].state("waiting")
    until(lambda: w.chat.dot.isVisible())
    made[0].state("off")
    until(lambda: not w.chat.dot.isVisible())


def test_a_voice_problem_is_shown_and_listening_stops(voiced):
    w, made = voiced
    w.chat.wake_box.setChecked(True)
    made[0].state("error: no microphone was found")
    until(lambda: any("no microphone" in s for s in said(w)))
    assert not w.chat.wake_box.isChecked()


def test_saying_yes_never_answers_a_question(voiced):
    """While ULTRON asks, anything heard is just a message; only the buttons answer."""
    w, made = voiced
    w.chat.mic.click()
    seen = []

    def press_later(box):
        made[0].heard("yes")
        made[0].heard("Allow once")
        wait(300)
        seen.append((list(w.brain.answers), w.chat.entry.toPlainText()))
        next(b for b in box.buttons() if b.text() == "Don't allow").click()
    answer_box(press_later)
    w.chat.entry.setPlainText("delete")
    w.chat.send()
    until(lambda: w.brain.answers)
    assert seen == [([], "")]                                  # neither an answer nor a message waiting to go
    assert w.brain.answers == [(7, False)]


def test_replies_are_spoken_only_when_asked(voiced):
    w, made = voiced
    w.chat.entry.setPlainText("hi")
    w.chat.send()
    until(lambda: not w.chat.busy)
    assert w.speaker is None                                   # nothing spoken, nothing loaded
    w.chat.speak_box.setChecked(True)
    assert w.speaker is not None                               # the voice starts as soon as it is turned on
    w.chat.entry.setPlainText("hi again")
    w.chat.send()
    until(lambda: w.speaker is not None and w.speaker.said)
    assert w.speaker.said == ["It is <b>4</b>."]
    w.chat.quiet.click()
    assert w.speaker.stops == 1


# ---------------------------------------------------------------------------- permissions and settings (Phase 12)
def test_the_permissions_page_shows_every_kind_and_its_limits(window):
    from ultron.security.rules import KINDS
    p = window.permissions
    window.stack.setCurrentWidget(p)
    assert set(p.boxes) == {k.tool for k in KINDS}
    texts = lambda tool: [p.boxes[tool].itemText(i) for i in range(p.boxes[tool].count())]       # noqa: E731
    assert texts("delete_file") == ["Asks first", "Off"] and texts("run") == ["Asks first", "Off"]
    assert texts("env") == ["Asks first", "Runs without asking", "Off"] and texts("calculator") == ["Runs without asking", "Asks first", "Off"]


@pytest.mark.parametrize("answer", [QMessageBox.No, QMessageBox.Yes])
def test_loosening_needs_a_yes_and_is_logged(window, monkeypatch, tmp_path, answer):
    from ultron.security.rules import Rules
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a: asked.append(a[2]) or answer)
    p = window.permissions
    p.boxes["env"].setCurrentIndex(p.boxes["env"].findData("allow"))
    assert len(asked) == 1 and "without asking" in asked[0] and "spoke" in asked[0]
    rules = Rules(tmp_path / "permissions.json").read()
    log = [r["summary"] for r in window.activity.log.read()]
    if answer == QMessageBox.Yes:
        assert rules == {"env": "allow"} and p.boxes["env"].currentData() == "allow" and "Runs without asking" in log[-1]
    else:
        assert rules == {} and p.boxes["env"].currentData() == "default" and log == []


def test_making_things_stricter_needs_no_question_and_can_be_undone(window, monkeypatch, tmp_path):
    from ultron.security.rules import Rules
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a: asked.append(a[2]) or QMessageBox.Yes)
    p = window.permissions
    p.boxes["delete_file"].setCurrentIndex(p.boxes["delete_file"].findData("off"))
    p.boxes["calculator"].setCurrentIndex(p.boxes["calculator"].findData("ask"))
    assert asked == [] and Rules(tmp_path / "permissions.json").read() == {"delete_file": "off", "calculator": "ask"}
    p.reset_button.click()
    assert len(asked) == 1 and Rules(tmp_path / "permissions.json").read() == {}
    assert p.boxes["delete_file"].currentData() == "default"
    assert [r["summary"] for r in window.activity.log.read()][-1] == "Permissions set back to the defaults"


def test_a_damaged_permissions_file_is_shown(window, tmp_path):
    (tmp_path / "permissions.json").write_text("{oops", encoding="utf-8")
    window.stack.setCurrentWidget(window.permissions)
    window.permissions.refresh()
    assert window.permissions.warning.isVisible() and "safe defaults" in window.permissions.warning.text()


def test_settings_last_until_the_next_start(tmp_path):
    from ultron.interface.settings import Settings
    app = QApplication.instance() or QApplication([])

    def start():
        w = Window(memory=tmp_path / "m.db", runs=tmp_path / "runs", brain=FakeBrain(), log=tmp_path / "log.jsonl",
                   settings=tmp_path / "settings.json", rules=tmp_path / "permissions.json", wake_ready=False)
        w.show()
        until(lambda: w.chat.ready)
        return w
    w = start()
    assert not w.chat.speak_box.isChecked() and w.chat.CHECK == 5
    w.settings.speak.setChecked(True)
    w.settings.seconds.setValue(9)
    w.settings.reader.setCurrentIndex(w.settings.reader.findData("windows"))
    w.settings.threads.setCurrentIndex(w.settings.threads.findData(4))
    assert w.chat.CHECK == 9                              # this one counts at once
    w.close()
    app.processEvents()
    assert Settings(tmp_path / "settings.json").read() == {"speak_replies": True, "listen_at_start": False, "check_seconds": 9,
                                                           "reader": "windows", "threads": 4}
    w = start()
    assert w.chat.speak_box.isChecked() and w.chat.CHECK == 9 and w.settings.speak.isChecked()
    assert type(w.vision.readers[0]).__name__ == "WindowsReader"
    w.close()
    app.processEvents()


@pytest.mark.parametrize("content", ['{"check_seconds": 99, "threads": "lots", "reader": "own"}', "[", '{"speak_replies": 1}'])
def test_damaged_settings_mean_the_defaults(tmp_path, content):
    from ultron.interface.settings import DEFAULTS, Settings
    (tmp_path / "s.json").write_text(content, encoding="utf-8")
    assert Settings(tmp_path / "s.json").read() == DEFAULTS
    with pytest.raises(ValueError):
        Settings(tmp_path / "s.json").set("threads", 64)


def test_listening_from_the_start_needs_the_setting(tmp_path):
    from ultron.interface.settings import Settings
    app = QApplication.instance() or QApplication([])
    made = []
    Settings(tmp_path / "s.json").set("listen_at_start", True)
    w = Window(memory=tmp_path / "m.db", runs=tmp_path / "runs", brain=FakeBrain(), log=tmp_path / "log.jsonl", settings=tmp_path / "s.json",
               rules=tmp_path / "p.json", voice=lambda *a: made.append(FakeVoice(*a)) or made[-1], speaker=FakeSpeaker, wake_ready=True)
    assert w.chat.wake_box.isChecked() and made and made[0].orders == ["wake True"]
    w.close()
    app.processEvents()


def test_only_a_message_sent_as_heard_counts_as_spoken(voiced):
    w, made = voiced
    w.chat.mic.click()
    made[0].heard("open notepad")
    until(lambda: not w.chat.countdown.isActive())
    until(lambda: w.chat.ready and not w.chat.busy)
    assert w.brain.spoken is True
    made[0].heard("open paint")
    QTest.keyClicks(w.chat.entry, " now")                    # changed by hand: typed
    w.chat.send()
    until(lambda: not w.chat.busy)
    assert w.brain.spoken is False
    w.chat.entry.setPlainText("open paint")
    w.chat.send()
    until(lambda: not w.chat.busy)
    assert w.brain.spoken is False
