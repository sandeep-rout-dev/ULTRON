"""Phase 10: voice. Text normalising, sound helpers, end-of-speech detection, the wake word's plumbing, the
voice session and its rules (microphone off until asked, never hears itself, hands over text only)."""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from ultron.voice.audio import RATE, from_int16, resample, to_int16
from ultron.voice.microphone import FRAME, Endpointer
from ultron.voice.session import LISTENING, OFF, THINKING, WAITING, VoiceSession
from ultron.voice.text_norm import normalize, say, say_ordinal, say_year, wer, word_errors
from ultron.voice.text_to_speech import Speaker, sentences, speakable
from ultron.voice.wake_word import HOP, WINDOW, WakeNet, WakeWord, stream_wakes


# ---------------------------------------------------------------------------- text
def test_numbers_as_words():
    assert say(0) == "zero" and say(21) == "twenty one" and say(100) == "one hundred"
    assert say(1945) == "one thousand nine hundred forty five"
    assert say(300000) == "three hundred thousand"
    assert say_year(1860) == "eighteen sixty" and say_year(1905) == "nineteen oh five" and say_year(1900) == "nineteen hundred"
    assert say_ordinal(16) == "sixteenth" and say_ordinal(21) == "twenty first" and say_ordinal(30) == "thirtieth"


def test_normalize_makes_both_sides_alike():
    assert normalize("Mr. Smith paid $5.") == normalize("MISTER SMITH PAID FIVE DOLLARS")
    assert normalize("It ended in 1945.") == normalize("IT ENDED IN NINETEEN FORTY FIVE")
    assert normalize("The time is 10:45 pm.") == "the time is ten forty five p m"
    assert normalize("I am here") == "i am here"                     # 'am' is not a time
    assert normalize("one hundred and twenty") == normalize("120")
    assert normalize("Don’t stop") == "don't stop"
    assert normalize("the 16th president") == "the sixteenth president"
    assert normalize("64%") == "sixty four percent"
    assert normalize("Uh, okay") == normalize("OK")


def test_word_errors():
    assert word_errors("the cat sat", "the cat sat") == (0, 3)
    assert word_errors("the cat sat", "the bat sat down") == (2, 3)
    assert word_errors("the cat sat", "") == (3, 3)
    assert wer([("a b c d", "a b c d"), ("a b", "a")]) == pytest.approx(100 / 6)


def test_sentences_and_speakable():
    assert sentences("Hi. I opened it! Done? ok") == ["Hi.", "I opened it!", "Done? ok"]
    assert sentences("It costs 1.5 dollars. Fine.") == ["It costs 1.5 dollars.", "Fine."]
    long = "word, " * 80 + "end."
    assert all(len(s) <= 220 for s in sentences(long))
    assert sentences("") == []
    assert speakable("<|tool_call|>open_app: notepad **Done** `x`") == "open app: notepad Done x"


# ---------------------------------------------------------------------------- sound
def tone(seconds: float, hz: float = 440.0, level: float = 0.3, rate: int = RATE) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (level * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def test_resample_keeps_length_and_pitch():
    x = tone(1.0, 440, rate=22050)
    y = resample(x, 22050, RATE)
    assert len(y) == RATE
    peak = np.argmax(np.abs(np.fft.rfft(y))) * RATE / len(y)
    assert abs(peak - 440) < 2
    assert np.array_equal(resample(y, RATE, RATE), y)


def test_int16_round_trip():
    x = tone(0.1)
    assert np.allclose(from_int16(to_int16(x)), x, atol=1e-4)


def frames(audio: np.ndarray):
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        yield audio[i:i + FRAME]


def run_endpointer(ep: Endpointer, audio: np.ndarray) -> list[np.ndarray]:
    return [u for f in frames(audio) if (u := ep.feed(f)) is not None]


def quiet(seconds: float, level: float = 0.001, seed: int = 0) -> np.ndarray:
    return (np.random.default_rng(seed).standard_normal(int(seconds * RATE)) * level).astype(np.float32)


def test_endpointer_finds_one_utterance():
    audio = np.concatenate([quiet(1.0), tone(1.2) + quiet(1.2, seed=1), quiet(1.5, seed=2)])
    out = run_endpointer(Endpointer(), audio)
    assert len(out) == 1
    assert 1.2 <= len(out[0]) / RATE <= 1.2 + 0.3 + 0.8 + 0.1          # speech + pre-roll + the quiet that ended it


def test_endpointer_ignores_a_click_and_cuts_very_long_speech():
    assert run_endpointer(Endpointer(), np.concatenate([quiet(1.0), tone(0.1), quiet(1.5, seed=3)])) == []
    out = run_endpointer(Endpointer(longest=2.0), np.concatenate([quiet(0.5), tone(5.0)]))
    assert out and len(out[0]) / RATE <= 2.1


def test_endpointer_follows_a_noisy_room():
    loud_room = quiet(2.0, level=0.03)
    assert run_endpointer(Endpointer(), loud_room) == []                # steady noise is not speech
    speech = np.concatenate([loud_room, tone(1.0, level=0.5) + quiet(1.0, 0.03, 4), quiet(1.5, 0.03, 5)])
    assert len(run_endpointer(Endpointer(), speech)) == 1


# ---------------------------------------------------------------------------- wake word plumbing
def test_wake_net_shapes():
    net = WakeNet(8).eval()
    assert net(torch.zeros(3, WINDOW)).shape == (3,)


class Always(torch.nn.Module):
    """A stand-in model: sure of the wake word whenever the window's last 0.1 s is loud."""
    def forward(self, x):
        return (x[:, -HOP:].abs().mean(dim=1) > 0.05).float() * 20 - 10


def test_detector_and_whole_recording_rule_agree():
    audio = np.concatenate([quiet(2.0), tone(0.5), quiet(3.0), tone(0.5), quiet(1.0)])
    fast = stream_wakes(Always(), 0.5, audio)
    live, det = [], WakeWord(Always(), 0.5)
    for i in range(0, len(audio), 1600):
        if det.feed(audio[i:i + 1600]):
            live.append(i)
    assert len(fast) == len(live) == 2
    assert 2.0 < fast[0] < 2.6 and 5.5 < fast[1] < 6.1


def test_one_wake_per_phrase_and_silence_never_wakes():
    assert len(stream_wakes(Always(), 0.5, np.concatenate([quiet(1.0), tone(1.5), quiet(1.0)]))) == 1
    assert stream_wakes(Always(), 0.0, np.zeros(5 * RATE, dtype=np.float32)) == []


def test_wake_word_training_goes_on_after_a_shutdown(tmp_path):
    """Stopped half way and started again gives exactly the model an unbroken run gives."""
    from scripts.train_wake_word import load_part, save_part

    def parts():
        torch.manual_seed(0)
        net = WakeNet(8)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        return net, opt, torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=6), np.random.default_rng(0)

    def steps(net, opt, sched, rng, n):
        net.train()
        for _ in range(n):
            loss = net(torch.from_numpy(rng.standard_normal((4, WINDOW)).astype(np.float32))).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    whole, first, again = parts(), parts(), parts()
    steps(*whole, 6)
    steps(*first, 3)
    save_part(tmp_path / "w.part", {"steps": 6}, 3, 1.5, *first)
    assert load_part(tmp_path / "none.part", {"steps": 6}, *again) is None
    assert load_part(tmp_path / "w.part", {"steps": 6}, *again) == (3, 1.5)
    steps(*again, 3)
    assert all(torch.equal(a, b) for a, b in zip(whole[0].state_dict().values(), again[0].state_dict().values()))
    with pytest.raises(SystemExit):
        load_part(tmp_path / "w.part", {"steps": 7}, *again)


def test_cut_off_takes_are_spotted():
    from scripts.check_my_voice import cut_off
    whole = np.concatenate([quiet(0.2), tone(0.6), quiet(0.5)])
    assert not cut_off(whole) and cut_off(whole[: int(0.6 * RATE)]) and cut_off(whole[int(0.4 * RATE):])


# ---------------------------------------------------------------------------- the session
class FakeMic:
    def __init__(self):
        self.frames: queue.Queue = queue.Queue()
        self.on = False
        self.starts = 0

    def start(self):
        self.on, self.starts = True, self.starts + 1

    def stop(self):
        self.on = False

    def say(self, audio):
        for f in frames(audio):
            self.frames.put(f)


@dataclass
class Heard:
    text: str


class FakeSTT:
    def __init__(self, text="open notepad"):
        self.text, self.calls = text, 0

    def __call__(self, audio, hotwords=""):
        self.calls, self.hotwords = self.calls + 1, hotwords
        return Heard(self.text)


class FakeWake:
    """Wakes on the first loud frame."""
    def __init__(self):
        self.resets = 0

    def feed(self, frame):
        return float(np.abs(frame).mean()) > 0.05

    def reset(self):
        self.resets += 1


def wait_for(cond, seconds=3.0):
    end = time.time() + seconds
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def utterance():
    return np.concatenate([quiet(0.5), tone(1.0) + quiet(1.0, seed=9), quiet(1.2, seed=10)])


def make(stt=None, speaker=None, wake=None, give_up=8.0, names=None):
    heard, states, mic = [], [], FakeMic()
    s = VoiceSession(heard.append, states.append, speaker=speaker, mic=mic,
                     transcriber=lambda: stt or FakeSTT(), wake=(lambda: wake) if wake else None, give_up=give_up, names=names)
    return s, mic, heard, states


def test_everything_starts_off():
    s, mic, heard, states = make()
    time.sleep(0.2)
    assert s.mode == OFF and not mic.on and mic.starts == 0 and not s.wake_mode
    s.close()


def test_press_to_talk_hands_over_text_and_turns_the_mic_off():
    s, mic, heard, states = make()
    s.talk()
    assert wait_for(lambda: mic.on)
    mic.say(utterance())
    assert wait_for(lambda: heard == ["open notepad"])
    assert wait_for(lambda: s.mode == OFF and not mic.on)
    assert states == [LISTENING, THINKING, OFF]
    s.close()


def test_nobody_speaks_so_it_stops_listening():
    s, mic, heard, states = make(give_up=0.3)
    s.talk()
    assert wait_for(lambda: mic.on)
    assert wait_for(lambda: s.mode == OFF and not mic.on)
    assert heard == []
    s.close()


def test_phantom_words_from_noise_are_dropped():
    s, mic, heard, states = make(stt=FakeSTT("Thank you."))
    s.talk()
    assert wait_for(lambda: mic.on)
    mic.say(utterance())
    assert wait_for(lambda: states[-1:] == [OFF] and THINKING in states)
    assert heard == []
    s.close()


def test_wake_word_mode():
    wake = FakeWake()
    s, mic, heard, states = make(wake=wake)
    s.set_wake(True)
    assert wait_for(lambda: s.mode == WAITING and mic.on)
    mic.say(quiet(0.5))
    time.sleep(0.2)
    assert s.mode == WAITING                                   # quiet: still waiting
    mic.say(np.concatenate([tone(0.1), quiet(0.3, seed=2)]))   # "Hey ULTRON"
    assert wait_for(lambda: s.mode == LISTENING)
    mic.say(utterance())
    assert wait_for(lambda: heard == ["open notepad"])
    assert wait_for(lambda: s.mode == WAITING and mic.on)      # back to waiting for the wake word
    s.set_wake(False)
    assert wait_for(lambda: s.mode == OFF and not mic.on)
    s.close()


class BusySpeaker:
    busy = True


def test_never_hears_its_own_voice():
    wake, stt = FakeWake(), FakeSTT()
    s, mic, heard, states = make(stt=stt, wake=wake, speaker=BusySpeaker())
    s.set_wake(True)
    assert wait_for(lambda: mic.on)
    mic.say(np.concatenate([tone(0.5), utterance()]))
    time.sleep(0.6)
    assert heard == [] and stt.calls == 0 and s.mode == WAITING and wake.resets > 0
    s.close()


def test_the_session_can_only_hand_over_text():
    public = {n for n in dir(VoiceSession) if not n.startswith("_")}
    assert public == {"talk", "set_wake", "cancel", "close", "transcribe"}


# ---------------------------------------------------------------------------- speaking
class FakeVoice:
    def __init__(self):
        self.said = []

    def synth(self, text):
        self.said.append(text)
        return np.zeros(2205, dtype=np.float32), 22050

    def close(self):
        pass


def test_speaker_says_each_sentence_and_is_busy_meanwhile():
    played, gate = [], threading.Event()

    def play(audio, rate, stop):
        played.append(len(audio))
        gate.wait(2)

    voice = FakeVoice()
    sp = Speaker(voice, play=play, tail=0.2)
    assert not sp.busy
    sp.say("Hello there. <|tool_call|>I opened it!")
    assert wait_for(lambda: len(played) == 1)
    assert sp.busy
    gate.set()
    assert wait_for(lambda: len(played) == 2)
    assert voice.said == ["Hello there.", "I opened it!"]
    assert sp.first_sound is not None and sp.first_sound < 1.0
    assert wait_for(lambda: not sp.busy, 2)


def test_speaker_stop_drops_the_rest():
    gate = threading.Event()
    voice = FakeVoice()
    sp = Speaker(voice, play=lambda a, r, stop: stop.wait(2), tail=0.0)
    sp.say("One. Two. Three. Four.")
    assert wait_for(lambda: len(voice.said) == 1)
    sp.stop()
    assert wait_for(lambda: not sp.busy)
    assert voice.said == ["One."]
    gate.set()


def test_a_voice_failure_never_stops_ultron():
    class Broken:
        def synth(self, text):
            raise RuntimeError("no voice")

        def close(self):
            pass
    sp = Speaker(Broken(), play=lambda a, r, s: None, tail=0.0)
    sp.say("Hello.")
    assert wait_for(lambda: not sp.busy)


class NoMic(FakeMic):
    def start(self):
        raise RuntimeError("no microphone was found")


def test_no_microphone_is_reported_not_fatal():
    heard, states = [], []
    s = VoiceSession(heard.append, states.append, mic=NoMic(), transcriber=FakeSTT)
    s.talk()
    assert wait_for(lambda: any(x.startswith("error") for x in states))
    assert "no microphone" in states[-1] and s.mode == OFF
    s.talk()                                                     # still alive: it reports again
    assert wait_for(lambda: sum(x.startswith("error") for x in states) == 2)
    s.close()


def test_tidy_makes_spoken_requests_look_typed():
    from ultron.voice.tidy import tidy
    assert tidy("Show me orange dot text.") == "Show me orange.txt."
    assert tidy("Delete the file Cherry.Text") == "Delete the file cherry.txt"
    assert tidy("Open the file bridge.text") == "Open the file bridge.txt"
    assert tidy("Please read Paper.MD, then notes dot doc") == "Please read paper.md, then notes.doc"
    assert tidy("Hey Ultron, start Spotify.") == "Hey ULTRON, start Spotify."
    assert tidy("The text was long.") == "The text was long."              # 'text' alone is not a file
    assert tidy("  Open Notepad  ") == "Open Notepad"



def test_tidy_puts_back_file_endings_said_as_letters():
    from ultron.voice.tidy import tidy
    assert tidy("What does ruler TXT say?") == "What does ruler.txt say?"
    assert tidy("Could you make a file happy TXT that says read about green?") == "Could you make a file happy.txt that says read about green?"
    assert tidy("Open notes MD") == "Open notes.md"
    assert tidy("I read the PDF") == "I read the PDF"                       # an ending after 'the' is not a file name
    assert tidy("Tell me about MD and PY") == "Tell me about MD and PY"


def test_tidy_splits_a_command_word_run_into_a_file_name():
    from ultron.voice.tidy import tidy
    assert tidy("openschool.txt and read it.") == "open school.txt and read it."
    assert tidy("Please write it to the filepibotos.txt") == "Please write it to the file pibotos.txt"
    assert tidy("readmatease.md") == "read matease.md"
    assert tidy("Open readme.md") == "Open readme.md"                       # too short to be a name of its own
    assert tidy("Open notebook.txt") == "Open notebook.txt"                 # an ordinary word stays whole


def test_tidy_reads_numbers_said_aloud():
    from ultron.voice.tidy import tidy
    assert tidy("Workout 754 plus 2 lacks 10,346 and save it") == "Workout 754 + 210346 and save it"
    assert tidy("What is 431 plus 8 lacks 52554?") == "What is 431 + 852554?"
    assert tidy("What is 431 plus 852,554?") == "What is 431 + 852554?"
    assert tidy("Would you do 64 slash 4 and 9 times 3, then 7 minus 2?") == "Would you do 64 / 4 and 9 * 3, then 7 - 2?"
    assert tidy("10 divided by 5 and 44 slash slash 9 and 67% 8") == "10 / 5 and 44 // 9 and 67 % 8"
    assert tidy("I have 3 lakh rupees") == "I have 300000 rupees"
    assert tidy("Buy 3, 4 apples, plus milk") == "Buy 3, 4 apples, plus milk"          # 'plus' only between two numbers


def test_tidy_reads_code_said_aloud():
    from ultron.voice.tidy import tidy
    assert tidy("Run print, 52 plus 14.") == "Run print(52 + 14)"
    assert tidy("Run this code, print, 67% 8.") == "Run this code, print(67 % 8)"
    assert tidy("Python, print, 44 slash slash 9.") == "Python, print(44 // 9)"
    assert tidy("Hey ULTRON, what does print, max, 38, 13, print?") == "Hey ULTRON, what does print(max(38, 13)) print?"
    assert tidy("Now, execute print, sum, 73, 20.") == "Now, execute print(sum([73, 20]))"
    assert tidy("What does print, empty dot upper, print?") == "What does print('empty'.upper()) print?"
    assert tidy("Run the code print, kitchen.upper.") == "Run the code print('kitchen'.upper())"
    assert tidy("Python, print, lens, pocket.") == "Python, print(len('pocket'))"
    assert tidy("Run print, mirror.") == "Run print(mirror)"
    assert tidy("Print my report, please.") == "Print my report, please."          # printing a page is not code
    assert tidy("Print the photo.") == "Print the photo."


def test_tidy_puts_right_a_few_computer_words():
    from ultron.voice.tidy import tidy
    assert tidy("Is my disc full, please.") == "Is my disk full, please."
    assert tidy("Close versus code for me.") == "Close vs code for me."
    assert tidy("Close VS Code") == "Close vs code"


def test_tidy_puts_back_the_colon_after_a_file_name():
    from ultron.voice.tidy import tidy
    assert tidy("Can you please save a note in soldier.md, bring eggs.") == "Can you please save a note in soldier.md: bring eggs."
    assert tidy("Read notes.txt, ULTRON.") == "Read notes.txt, ULTRON."
    assert tidy("Open school.txt, and read it.") == "Open school.txt, and read it."
    assert tidy("Put it in today.txt, please.") == "Put it in today.txt, please."
    assert tidy("Read a.txt, b.txt and c.txt") == "Read a.txt, b.txt and c.txt"

def test_the_session_tidies_what_it_heard():
    s, mic, heard, states = make(stt=FakeSTT("Read Notes dot text, Ultron."))
    s.talk()
    assert wait_for(lambda: mic.on)
    mic.say(utterance())
    assert wait_for(lambda: heard == ["Read notes.txt, ULTRON."])
    s.close()


# ---------------------------------------------------------------------------- names on this computer
def test_names_are_offered_as_a_sentence_made_up_file_names_first():
    from ultron.voice.names import MOST_HINTS, hints
    assert hints(["Notepad", "zakozol.txt", "study hammer", "ZAKOZOL.txt"]) == "Names on this computer: zakozol.txt, Notepad, study hammer."
    assert hints([]) == "" and hints([f"f{i}.txt" for i in range(500)]).count(",") == MOST_HINTS - 1


def test_a_misheard_name_that_is_there_is_put_right():
    from ultron.voice.names import fit, ordinary
    names, words = ["zakozol.txt", "today.txt", "Notepad", "study hammer"], ordinary()
    assert fit("Show me zackazoll.txt.", names, words) == "Show me zakozol.txt."
    assert fit("what does the file today txt say", names, words) == "what does the file today.txt say"
    assert fit("What does today. Txt say?", names, words) == "What does today.txt say?"
    assert fit("Open the window and read the paper.", names, words) == "Open the window and read the paper."      # ordinary words stay
    assert fit("Show me mirror.txt", names, words) == "Show me mirror.txt"                                       # nothing like it is there
    assert {"window", "paper", "today", "open"} <= words and "zakozol" not in words
    with_apps = ["camera", "store", "summer.md", "zakozol.txt"]
    assert fit("Put it into camera.txt and street.txt.", with_apps, words) == "Put it into camera.txt and street.txt."     # never a program's name
    assert fit("trashsummer.md", with_apps, words) == "trash summer.md" and fit("open zakozol", with_apps, words) == "open zakozol"
    assert fit("Read zakozol.md", with_apps, words) == "Read zakozol.md"                    # another ending is another file



def test_a_misheard_to_do_that_is_there_is_put_right():
    from ultron.voice.names import fit, ordinary
    names, words = ["write about zebra", "buy the phone", "vs code", "paint my car"], ordinary()
    assert fit("Tick off right about zebra.", names, words) == "Tick off write about zebra."
    assert fit("Tick by the phone off my list.", names, words) == "Tick buy the phone off my list."
    assert fit("Close VS Code", names, words) == "Close vs code"
    assert fit("Add read about zebra to my list.", names, words) == "Add read about zebra to my list."   # another word, another task
    assert fit("Paint my house.", names, words) == "Paint my house."
    assert fit("ULTRON, tick-paint my car of my list.", names, words) == "ULTRON, tick-paint my car of my list."      # already there, the command word kept

def test_names_on_this_computer(tmp_path):
    from ultron.agents.tools.todo import ToDo
    from ultron.voice.names import names_here
    (tmp_path / "work" / "projects" / "shop").mkdir(parents=True)
    (tmp_path / "work" / "zakozol.txt").write_text("x")
    ToDo(tmp_path / "todo.db").add("study hammer").do()
    got = names_here(tmp_path / "work", tmp_path / "todo.db")
    assert {"zakozol.txt", "projects", "shop", "study hammer", "notepad"} <= {g.lower() for g in got}
    assert "notepad" in {g.lower() for g in names_here(tmp_path / "nowhere", tmp_path / "nowhere.db")}


def test_the_session_uses_the_names_that_are_there():
    stt = FakeSTT("Read zackazoll dot text.")
    s, mic, heard, states = make(stt=stt, names=lambda: ["zakozol.txt", "Notepad"])
    s.talk()
    assert wait_for(lambda: mic.on)
    mic.say(utterance())
    assert wait_for(lambda: heard == ["Read zakozol.txt."])
    assert stt.hotwords == "Names on this computer: zakozol.txt, Notepad."
    s.close()
