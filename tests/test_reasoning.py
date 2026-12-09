import random
from pathlib import Path

import pytest

from ultron.agents.tools import run_tool
from ultron.core.inference.chat import check_messages
from ultron.intelligence.reasoning import tasks as R
from ultron.training.instruction_tuning import tasks as T

ROOT = Path(__file__).resolve().parents[1]
MAKERS = [*R.TASKS, *(lambda rng, split, k=k: R.word_problem(rng, split, k) for k in "+-*/2")]


@pytest.mark.parametrize("split", ["train", "test"])
def test_every_generated_answer_passes_its_own_check(split):
    rng = random.Random(1)
    for fn in MAKERS:
        for _ in range(200):
            ex = fn(rng, split)
            if split == "train" or fn not in (R.word_problem, *MAKERS[-5:]):     # test word problems have no model answer
                assert T.check(ex, ex.answer), ex
            assert "{" not in ex.messages[-1]["content"] and "{" not in ex.answer
            assert not any(run_tool(c).startswith("error") for c in ex.calls)


def test_the_last_tool_result_is_the_answer():
    rng = random.Random(2)
    for _ in range(300):
        ex = rng.choice([R.word_problem, R.pattern])(rng, "train")
        assert float(run_tool(ex.calls[-1])) == ex.expect["number"]
        conv = ex.conversation()
        check_messages(conv)
        assert [m["role"] for m in conv] == ["user"] + ["tool_call", "tool_result"] * len(ex.calls) + ["assistant"]


def test_mixed_conversations_are_well_formed():
    rng = random.Random(3)
    for _ in range(100):
        check_messages(R.mixed(rng, "train").conversation())


def test_order_answer_follows_from_the_text():
    rng = random.Random(4)
    for _ in range(300):
        ex = R.order(rng, "train")
        text = ex.messages[0]["content"]
        more, less, most, least = next(s for s in R.SCALES if s[2] in text or s[3] in text)
        above = []                                       # (x, y): x is more than y
        for w in text.replace("\n", " ").replace("?", ".").split("."):
            if f" is {more} than " in w:
                x, y = w.split(f" is {more} than ")
                above.append((x.split()[-1], y.strip()))
            elif f" is {less} than " in w:
                x, y = w.split(f" is {less} than ")
                above.append((y.strip(), x.split()[-1]))
        hi, lo = {x for x, _ in above}, {y for _, y in above}
        want = (hi - lo if most in text else lo - hi).pop()
        assert ex.answer.startswith(want + " "), ex


def test_rules_are_balanced():
    rng = random.Random(5)
    got = [R.rules(rng, "train").answer[:2] for _ in range(600)]
    assert all(150 < got.count(k) < 250 for k in ("Ye", "No", "I "))


def test_training_never_uses_a_test_wording():
    rng = random.Random(6)
    for d in [R.PATTERN_PROMPTS, R.CODE_PROMPTS]:
        for t in d["train"]:
            assert all(T.wording_key(T.dress(rng, t)) not in T.BLOCKED for _ in range(100))
    for d in R.WORDINGS:
        assert not set(d["train"]) & set(d["test"])


def test_frozen_tests_are_not_in_the_training_data():
    asked = {m["content"].lower() for f in ("reasoning_test_v1", "chat_test_v1", "chat_test_v2")
             for e in T.load_test(ROOT / "config" / "eval" / f"{f}.json") for m in e.messages[-1:]}
    trained = {m["content"].lower() for src in (R, T) for e in src.train_examples(seed=0, scale=0.2)
               for m in e.conversation() if m["role"] == "user"}
    assert len(asked) > 900 and not asked & trained


def test_frozen_test_is_marked_by_the_same_rules():
    frozen = T.load_test(ROOT / "config" / "eval" / "reasoning_test_v1.json")
    assert len(frozen) == 485 and not any(T.check(e, "") for e in frozen)


def test_built_word_problems():
    from ultron.intelligence.reasoning import word_problems as W
    rng, seen = random.Random(5), set()
    test_verbs = ("picked", "collected", "hands", "handed", "threw", "broke", "splits", "fills", "farmer", "dropped")
    for i in range(4000):
        q, sums, answer, r = W.make(rng, i % 3 == 0)
        assert "{" not in q + answer and "}" not in q + answer
        assert len(sums) == (2 if i % 3 == 0 else 1)
        assert run_tool(f"calculator: {sums[-1]}") == str(r) and str(r) in answer
        assert not any(v in q.lower().split() for v in test_verbs), q        # the frozen test's verbs stay unseen
        first = [x for x in sums[0].split() if x.isdigit()]                  # every number used is in the story
        if not any(w in q.lower().replace(".", " ").replace(",", " ").split() for w in W.NUMBERS):
            assert all(x in q for x in first), (q, sums)
        seen.add(q)
    assert len(seen) > 3900
