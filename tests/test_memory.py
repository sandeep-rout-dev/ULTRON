import pytest

from ultron.agents.tools import TOOLS, run_tool
from ultron.memory import MemoryRefused, MemoryStore, recall, remember_tool


@pytest.fixture
def store(tmp_path):
    s = MemoryStore(tmp_path / "m.db")
    yield s
    s.close()


def texts(ms):
    return [m.text for m in ms]


def test_memories_survive_a_restart(tmp_path):
    s = MemoryStore(tmp_path / "m.db")
    s.add("Your name is Sam.")
    s.close()
    s = MemoryStore(tmp_path / "m.db")
    assert texts(s.all()) == ["Your name is Sam."] and texts(recall(s, "what's my name?")) == ["Your name is Sam."]
    s.close()


def test_the_same_thing_is_kept_once(store):
    assert store.add("Your name is Sam.").id == store.add("your name is  sam.").id
    assert len(store.all()) == 1


def test_a_new_fact_replaces_the_old_one(store):
    store.add("You live in Pune.")
    store.add("You live in Goa.")
    new = store.add("You live in Delhi.")
    store.add("Your sister is Priya.")
    assert texts(store.all()) == ["Your sister is Priya.", "You live in Delhi."]
    assert texts(store.history(new.id)) == ["You live in Goa.", "You live in Pune."]
    assert "You live in Pune." not in texts(recall(store, "where do I live"))


def test_different_facts_do_not_replace_each_other(store):
    for t in ["Your name is Sam.", "Your best friend is Tom.", "Your favorite color is red.", "Your favorite food is rice.",
              "You have a pet cat.", "You are 20 years old.", "You live in Pune.", "You are a doctor.", "You like music."]:
        store.add(t)
    assert len(store.all()) == 9


def test_deleting_really_deletes(tmp_path):
    s = MemoryStore(tmp_path / "m.db")
    s.add("You live in Zanzibarville.")
    m = s.add("You live in Delhi.")
    s.add("Your name is Sam.")
    assert s.delete(m.id) and not s.delete(m.id)
    assert texts(s.all()) == ["Your name is Sam."] and recall(s, "zanzibarville")[0].text == "Your name is Sam."
    s.close()
    raw = (tmp_path / "m.db").read_bytes().lower()
    assert b"zanzibarville" not in raw and b"delhi" not in raw


def test_update(store):
    m = store.add("Your name is Sam.")
    store.update(m.id, "Your name is Samir.")
    assert texts(store.match(["samir"], 5)) == ["Your name is Samir."] and not store.match(["sam"], 5)
    with pytest.raises(KeyError):
        store.update(999, "x")


@pytest.mark.parametrize("bad", ["Your password is hunter2.", "My PIN is 1234", "Your card is 4111 1111 1111 1111", "", "  ",
                                 "x" * 301, "Your credit card is blue."])
def test_refuses_secrets_and_nonsense(store, bad):
    with pytest.raises(MemoryRefused):
        store.add(bad)
    assert store.all() == []


def test_ordinary_words_are_not_secrets(store):
    for t in ["You like pineapples.", "You are spinning.", "Your phone number is 98765 43210."]:
        store.add(t)


def test_remember_tool(store):
    tools = {**TOOLS, "remember": remember_tool(store)}
    assert run_tool("remember: Your meeting is at 5:30.", tools) == "saved"
    assert texts(store.all()) == ["Your meeting is at 5:30."]
    assert run_tool("remember: Your password is x", tools).startswith("error")
    assert run_tool("remember: x").startswith("error")          # no memory unless it was switched on


def test_search_text_cannot_break_the_query(store):
    store.add("Your name is Sam.")
    for q in ['"', "name OR", "NEAR(", "name*", "'; DROP TABLE memories; --", "", "???"]:
        recall(store, q)
    assert len(store.all()) == 1


def test_conversations(store):
    c = store.start_conversation("test")
    store.log(c, "user", "hello")
    store.log(c, "assistant", "hi")
    assert store.conversation(c) == [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    m = store.add("Your name is Sam.", conv_id=c)
    assert store.delete_conversation(c) and store.conversation(c) == [] and store.get(m.id)


# ---------------------------------------------------------------- does it find the right memory?
FILLER = [f"Your {a} is {b}." for a, b in zip(
    "bike lamp desk phone bag watch jacket umbrella guitar camera laptop passport".split(),
    "red broken new old heavy silver warm lost loud tiny fast valid".split())] + [
    "You like cricket.", "You play chess on Sundays.", "Your exam is in March.", "Your keys are in the drawer.",
    "Your dentist is Dr. Rao.", "You want to learn Spanish.", "Your bus leaves at eight.", "Your sister is Priya."]
FACTS = {"Your name is Sam.": ["What is my name?", "who am I?", "what am I called", "do you remember my name"],
         "You live in Delhi.": ["Where do I live?", "which city am I from", "where is my home?"],
         "You are 23 years old.": ["How old am I?", "what is my age"],
         "Your job is teacher.": ["What is my job?", "what do I do for work", "what's my profession?"],
         "You have a pet rabbit.": ["What pet do I have?", "which animal do I keep"],
         "Your favorite food is curry.": ["What do I love to eat?", "what food do I like"],
         "Your favorite color is green.": ["what colour do I like best", "What is my favorite color?"],
         "Your best friend is Tom.": ["who is my best friend", "what's my friend's name"],
         "Your car is in the garage.": ["Where is my car?", "where did I put the car"],
         "Your mother is called Asha.": ["what is my mom's name", "who is my mother?"]}


def test_retrieval_precision(store):
    """Among 30 memories the right one must be in the six the model sees, and usually first."""
    for t in [*FACTS, *FILLER]:                          # the facts are the oldest, so recency cannot help
        store.add(t)
    hits = [texts(recall(store, q)).index(fact) if fact in texts(recall(store, q)) else 99
            for fact, qs in FACTS.items() for q in qs]
    assert len(hits) == 24
    assert sum(h < 6 for h in hits) == len(hits), hits
    assert sum(h == 0 for h in hits) >= 0.75 * len(hits), hits


# ---------------------------------------------------------------- practice tasks
def test_memory_tasks_are_consistent():
    import random

    from ultron.core.inference.chat import check_messages
    from ultron.memory.long_term.store import SECRET
    from ultron.training.instruction_tuning import memory_tasks as M
    from ultron.training.instruction_tuning import tasks as T
    for split in ("train", "test"):
        rng = random.Random(1)
        for fn in M.TASKS:
            for _ in range(150):
                ex = fn(rng, split)
                check_messages(ex.conversation())
                assert T.check(ex, ex.answer) or "calls" in ex.expect, ex
                for c in ex.calls:
                    assert c.startswith("remember: ") and not SECRET.search(c), c
                if fn is M.recall_nothing and ex.messages[0]["role"] == "memory":
                    assert ex.answer not in ex.messages[0]["content"]


def test_saved_sentences_replace_older_ones_about_the_same_thing(store):
    import random

    from ultron.training.instruction_tuning import memory_tasks as M
    rng = random.Random(2)
    for kind in M.T.FACTS:
        for _ in range(4):
            store.add(M.fact(rng, "train", kind)["saved"])
    assert len(store.all()) == len(M.T.FACTS)            # the latest of each


def test_memory_test_is_not_in_the_training_data():
    from pathlib import Path

    from ultron.training.instruction_tuning import memory_tasks as M
    from ultron.training.instruction_tuning import tasks as T
    frozen = T.load_test(Path(__file__).resolve().parents[1] / "config" / "eval" / "memory_test_v1.json")
    asked = {tuple(m["content"].lower() for m in e.messages) for e in frozen}
    last = {e.messages[-1]["content"].lower() for e in frozen if e.task.startswith(("remember", "secret"))}
    for e in M.train_examples(scale=0.3):
        conv = tuple(m["content"].lower() for m in e.messages)
        assert conv not in asked and conv[-1] not in last
