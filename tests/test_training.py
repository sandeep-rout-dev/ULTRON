import importlib.util
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from ultron.core.tokenizer import UltronTokenizer
from ultron.training.datasets.loader import TokenShard
from ultron.training.datasets.registry import _iter_txt
from ultron.training.preprocessing.clean import CleanConfig, Cleaner
from ultron.training.preprocessing.dedup import ExactDeduper, MinHashDeduper
from ultron.training.preprocessing.shards import ParallelEncoder, ShardWriter, split_of
from ultron.training.trainer.trainer import TrainConfig, Trainer, lr_at, make_optimizer, pick_device

GOOD = ("The little robot walked to the river every morning. It liked to watch the water move "
        "and count the stones on the bank before going home for breakfast.")


# ---------------------------------------------------------------- cleaning
def test_cleaner_keeps_good_and_normalizes():
    c = Cleaner()
    out = c("  " + GOOD.replace(". ", ".\r\n") + "   \n\n\n\n")
    assert out is not None and "\r" not in out and not out.endswith(" ")
    assert c.stats["kept"] == 1


@pytest.mark.parametrize("text,reason", [
    ("Too short.", "reject_too_short"),
    ("$$$ ### 123 456 789 %%% &&& *** ((( ))) !!! @@@ ^^^ ~~~ ``` 000 111 222 333", "reject_mostly_symbols"),
    ("\n".join(["Click here to subscribe now please"] * 10), "reject_repeated_lines"),
])
def test_cleaner_rejects(text, reason):
    c = Cleaner()
    assert c(text) is None and c.stats[reason] == 1


def test_cleaner_removes_control_chars():
    assert "\x00" not in Cleaner()(GOOD + "\x00\x07")


# ---------------------------------------------------------------- dedup
def test_exact_dedup_ignores_case_and_spacing():
    d = ExactDeduper()
    assert not d.is_duplicate(GOOD)
    assert d.is_duplicate(GOOD.upper().replace(" ", "   "))


def test_minhash_catches_near_duplicates_only():
    rng = np.random.default_rng(0)
    vocab = [f"w{i}" for i in range(2000)]
    doc = " ".join(rng.choice(vocab, 300))
    words = doc.split()
    words[150] = "CHANGED"
    near = " ".join(words)
    other = " ".join(rng.choice(vocab, 300))
    assert MinHashDeduper.jaccard(doc, near) > 0.9
    d = MinHashDeduper()
    assert not d.is_duplicate(doc)
    assert d.is_duplicate(near)
    assert not d.is_duplicate(other)


# ---------------------------------------------------------------- splitting and reading
def test_split_is_deterministic_and_proportional():
    docs = [f"document number {i}" for i in range(20000)]
    a = [split_of(d, 50) for d in docs]
    assert a == [split_of(d, 50) for d in docs]
    assert 0.04 < a.count("val") / len(a) < 0.06


def test_txt_reader_handles_separator_across_blocks(tmp_path):
    docs = [f"story {i} " + "x" * (i % 500) for i in range(6000)]   # > 1 MB, separators cross block edges
    p = tmp_path / "s.txt"
    p.write_text("<|endoftext|>".join(docs), encoding="utf-8")
    assert list(_iter_txt(p, "<|endoftext|>")) == docs


# ---------------------------------------------------------------- shards and batches
@pytest.fixture(scope="module")
def tiny_tok(tmp_path_factory):
    tok = UltronTokenizer.train([GOOD * 5, "Once upon a time there was a cat. " * 50], vocab_size=300,
                                log=lambda *_: None)
    p = tmp_path_factory.mktemp("tok") / "tok.json"
    tok.save(p)
    return tok, p


def test_parallel_encoder_matches_direct_and_keeps_order(tiny_tok):
    tok, p = tiny_tok
    docs = [f"{i}: " + GOOD[: (i * 7) % len(GOOD)] for i in range(700)]
    enc = ParallelEncoder(str(p), workers=2, batch_docs=50)
    try:
        out = list(enc.encode_stream(((i, d) for i, d in enumerate(docs)), max_pending=3))
    finally:
        enc.close()
    assert [k for k, _ in out] == list(range(700))
    for (i, arr), d in zip(out, docs):
        assert arr.tolist() == [tok.special_id("<|bos|>")] + tok.encode(d) + [tok.special_id("<|eos|>")]


def test_shard_batches(tmp_path):
    w = ShardWriter(tmp_path / "train.bin")
    w.write(np.arange(5000, dtype=np.uint16))
    w.close({"tokenizer_fingerprint": "x"})
    s = TokenShard(tmp_path / "train.bin")
    assert len(s) == 5000 and s.meta["tokens"] == 5000
    x, y = s.batch(4, 16, seed=1, step=3)
    assert x.shape == (4, 16) and torch.equal(x[:, 1:], y[:, :-1]) and torch.equal(y - x, torch.ones_like(x))
    x2, _ = s.batch(4, 16, seed=1, step=3)
    x3, _ = s.batch(4, 16, seed=1, step=4)
    assert torch.equal(x, x2) and not torch.equal(x, x3)


# ---------------------------------------------------------------- schedule and optimizer
def test_lr_schedule():
    cfg = TrainConfig(run_name="t", data_dir="", out_dir="", lr=1e-3, min_lr=1e-4, warmup_steps=10)
    assert math.isclose(lr_at(0, cfg, 100), 1e-4)
    assert math.isclose(lr_at(9, cfg, 100), 1e-3)
    assert lr_at(50, cfg, 100) < 1e-3
    assert math.isclose(lr_at(100, cfg, 100), 1e-4)
    assert all(lr_at(s, cfg, 100) >= lr_at(s + 1, cfg, 100) for s in range(10, 100))


def test_fused_adamw_matches_standard():
    from ultron.core.language_model import ModelConfig, UltronLM
    cfg = ModelConfig(vocab_size=100, d_model=16, n_layers=1, n_heads=2, max_seq_len=16)
    results = []
    for fused in (False, True):
        torch.manual_seed(0)
        m = UltronLM(cfg)
        opt = make_optimizer(m, TrainConfig(run_name="t", data_dir="", out_dir="", fused_adamw=fused))
        for _ in range(3):
            ids = torch.randint(0, 100, (2, 8), generator=torch.Generator().manual_seed(1))
            m(ids, ids)[1].backward()
            opt.step()
            opt.zero_grad()
        results.append(torch.cat([p.detach().flatten() for p in m.parameters()]))
    assert torch.allclose(results[0], results[1], atol=1e-6)


def test_weight_decay_only_on_matrices():
    from ultron.core.language_model import ModelConfig, UltronLM
    m = UltronLM(ModelConfig(vocab_size=100, d_model=16, n_layers=1, n_heads=2, max_seq_len=16))
    opt = make_optimizer(m, TrainConfig(run_name="t", data_dir="", out_dir=""))
    decay, nodecay = opt.param_groups
    assert all(p.dim() >= 2 for p in decay["params"]) and nodecay["weight_decay"] == 0.0
    assert all(p.dim() == 1 for p in nodecay["params"])


# ---------------------------------------------------------------- trainer end to end
def _make_data(tok, d):
    rng = np.random.default_rng(0)
    texts = [GOOD, "Once upon a time there was a cat. The cat sat on a mat."]
    for split, n in (("train", 400), ("val_demo", 40)):
        w = ShardWriter(d / f"{split}.bin")
        for i in range(n):
            w.write(np.array([tok.special_id("<|bos|>")] + tok.encode(texts[rng.integers(2)])
                             + [tok.special_id("<|eos|>")], dtype=np.uint16))
        w.close({"tokenizer_fingerprint": tok.fingerprint})


def _cfg(tmp_path, out, **kw):
    base = dict(run_name="t", data_dir=str(tmp_path / "data"), out_dir=str(tmp_path / out), model="nano",
                model_overrides=dict(d_model=32, n_layers=2, n_heads=4, max_seq_len=32),
                total_tokens=4 * 32 * 2 * 80, batch_size=4, grad_accum=2, lr=3e-3, min_lr=3e-4, warmup_steps=5,
                eval_every=10, eval_batches=2, log_every=1, checkpoint_every=10, milestone_every=1000,
                sample_every=1000, sample_prompts=["Once"], backup_dir=str(tmp_path / "bk"), threads=2)
    base.update(kw)
    return TrainConfig(**base)


def test_trainer_learns_checkpoints_and_resumes_exactly(tiny_tok, tmp_path):
    tok, _ = tiny_tok
    (tmp_path / "data").mkdir()
    _make_data(tok, tmp_path / "data")
    quiet = lambda *_: None

    full = Trainer(_cfg(tmp_path, "A"), tok, resume=False, log=quiet)
    sa = full.run()
    assert sa["stopped_because"] == "finished" and sa["step"] == 80
    losses = [__import__("json").loads(l)["loss"] for l in (tmp_path / "A/train_log.jsonl").read_text().splitlines()]
    print('loss first/last', losses[0], losses[-1], 'eval', sa['final_eval'])
    assert losses[-1] < losses[0] * 0.6                                  # it learned
    for name in ("latest", "best"):
        assert (tmp_path / "A" / name / "model.pt").exists()
    assert sa["final_eval"]["demo"]["loss"] < 3.5   # ln(300) = 5.7 when guessing

    # Same run, interrupted at step 17 with a STOP file, then resumed.
    out_b = tmp_path / "B"

    def stopper(msg):
        if msg.startswith("step     17/"):
            (out_b / "STOP").write_text("")
    sb1 = Trainer(_cfg(tmp_path, "B"), tok, resume=False, log=stopper).run()
    assert sb1["stopped_because"] == "STOP file" and sb1["step"] == 17
    sb2 = Trainer(_cfg(tmp_path, "B"), tok, resume=True, log=quiet).run()
    assert sb2["step"] == 80

    from ultron.core.language_model import load_model
    ma, _ = load_model(tmp_path / "A" / "latest")
    mb, _ = load_model(tmp_path / "B" / "latest")
    for a, b in zip(ma.state_dict().values(), mb.state_dict().values()):
        assert torch.equal(a, b)                                          # resumed run == uninterrupted run


def test_trainer_resumes_after_a_power_cut_between_renames(tiny_tok, tmp_path):
    """The swap into 'latest' is two renames. With the power cut between them 'latest' is missing, and the
    trainer used to start again from step 0 without a word."""
    tok, _ = tiny_tok
    (tmp_path / "data").mkdir()
    _make_data(tok, tmp_path / "data")
    out = tmp_path / "P"

    def stopper(msg):
        if msg.startswith("step     17/"):
            (out / "STOP").write_text("")
    Trainer(_cfg(tmp_path, "P"), tok, resume=False, log=stopper).run()
    (out / "latest").rename(out / "latest.old")
    assert Trainer(_cfg(tmp_path, "P"), tok, resume=True, log=lambda *_: None).step == 17


def test_reading_once_covers_everything(tmp_path):
    w = ShardWriter(tmp_path / "train.bin")
    w.write(np.arange(1000, dtype=np.uint16))
    w.close({})
    s = TokenShard(tmp_path / "train.bin")
    n = 999 // 10                                                         # blocks of 10 tokens
    first = [int(v) for step in range(n // 3) for v in s.batch(3, 10, 1, step, "once")[0].flatten()]
    assert sorted(first) == list(range(990))                              # one pass: each token exactly once
    assert first != sorted(first)                                         # in a shuffled order
    again = TokenShard(tmp_path / "train.bin")                            # a resumed run reads the same batches
    for step in (0, 7, 32, 33, 40):
        x, y = s.batch(3, 10, 1, step, "once")
        assert torch.equal(x, again.batch(3, 10, 1, step, "once")[0]) and torch.equal(x[:, 1:], y[:, :-1])
    with pytest.raises(ValueError, match="unknown data order"):
        s.batch(3, 10, 1, 0, "sideways")


def test_a_bad_gradient_never_reaches_the_weights_or_the_checkpoint(tiny_tok, tmp_path):
    """With a finite loss but an infinite gradient, the weights used to become NaN and were saved as 'latest'."""
    tok, _ = tiny_tok
    (tmp_path / "data").mkdir()
    _make_data(tok, tmp_path / "data")
    t = Trainer(_cfg(tmp_path, "N"), tok, resume=False, log=lambda *_: None)
    p = next(t.model.parameters())
    p.register_hook(lambda g: torch.full_like(g, float("inf")) if t.step == 19 else g)      # just before a save
    with pytest.raises(FloatingPointError, match="gradient norm"):
        t.run()
    again = Trainer(_cfg(tmp_path, "N"), tok, resume=True, log=lambda *_: None)
    assert again.step == 10 and all(torch.isfinite(q).all() for q in again.model.parameters())
    assert again.run()["step"] == 80


def test_settings_changed_in_the_config_count_after_a_resume(tiny_tok, tmp_path):
    tok, _ = tiny_tok
    (tmp_path / "data").mkdir()
    _make_data(tok, tmp_path / "data")
    small = dict(total_tokens=4 * 32 * 2 * 10)
    Trainer(_cfg(tmp_path, "W", **small), tok, resume=False, log=lambda *_: None).run()
    t = Trainer(_cfg(tmp_path, "W", weight_decay=0.05, fused_adamw=True), tok, log=lambda *_: None)
    assert [(g["weight_decay"], g["fused"]) for g in t.opt.param_groups] == [(0.05, True), (0.0, True)]
    assert t.step == 10 and t.run()["step"] == 80


def test_only_one_training_per_folder(tmp_path):
    from scripts.pretrain import hold_run
    first = hold_run(tmp_path)
    with pytest.raises(SystemExit, match="already training"):
        hold_run(tmp_path)
    first.close()                                                         # also what happens when a process dies
    hold_run(tmp_path).close()


def test_trainer_refuses_mismatched_tokenizer(tiny_tok, tmp_path):
    tok, _ = tiny_tok
    (tmp_path / "data").mkdir()
    _make_data(tok, tmp_path / "data")
    other = UltronTokenizer.train(["different text entirely " * 30], vocab_size=290, log=lambda *_: None)
    with pytest.raises(ValueError, match="tokenized with"):
        Trainer(_cfg(tmp_path, "C"), other, resume=False, log=lambda *_: None)


# ---------------------------------------------------------------- for a rented GPU (MEDIUM_V1_PLAN.md)
def test_the_device_is_chosen_and_a_missing_gpu_is_said(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert pick_device("auto") == torch.device("cpu") and pick_device("cpu") == torch.device("cpu")
    with pytest.raises(RuntimeError, match="no NVIDIA GPU"):
        pick_device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert pick_device("auto") == torch.device("cuda")


def test_compiled_training_learns_the_same_and_saves_plain_weights(tiny_tok, tmp_path):
    """The compiled forward must train the very weights that are saved, and the saved names must be the plain
    ones, or the checkpoint would not load into the model the chat and the tests use."""
    tok, _ = tiny_tok
    (tmp_path / "data").mkdir()
    _make_data(tok, tmp_path / "data")
    short = dict(total_tokens=4 * 32 * 2 * 12)
    Trainer(_cfg(tmp_path, "plain", **short), tok, resume=False, log=lambda *_: None).run()
    Trainer(_cfg(tmp_path, "compiled", compile=True, compile_backend="eager", **short), tok, resume=False,
            log=lambda *_: None).run()
    plain = torch.load(tmp_path / "plain" / "latest" / "model.pt", weights_only=True)
    compiled = torch.load(tmp_path / "compiled" / "latest" / "model.pt", weights_only=True)
    assert list(compiled) == list(plain) and not any(k.startswith("_orig_mod") for k in compiled)
    for k in plain:
        assert torch.allclose(plain[k], compiled[k], atol=1e-5), k
    from ultron.core.language_model import load_model
    load_model(tmp_path / "compiled" / "latest")                          # strict load into the plain model


def test_latest_is_also_saved_by_the_clock(tiny_tok, tmp_path):
    tok, _ = tiny_tok
    (tmp_path / "data").mkdir()
    _make_data(tok, tmp_path / "data")
    for minutes, many in ((0.0, False), (1e-9, True)):
        t = Trainer(_cfg(tmp_path, f"clock{minutes}", checkpoint_every=10 ** 6, eval_every=10 ** 6,
                         total_tokens=4 * 32 * 2 * 6, save_minutes=minutes), tok, resume=False, log=lambda *_: None)
        saved, save = [], t._save
        t._save = lambda name, **kw: (saved.append(name), save(name, **kw))[1]
        t.run()
        assert saved.count("latest") == (6 + 1 if many else 1)            # every step and at the end, or only at the end



def test_pick_files_reads_only_the_named_span():
    from ultron.training.datasets.registry import REGISTRY, pick_files
    src = REGISTRY["fineweb_edu"]
    assert pick_files(src) == list(src.files)
    assert pick_files(src, [7, 14]) == list(src.files[7:14])
    with pytest.raises(ValueError):
        pick_files(src, [7, 99])
    with pytest.raises(ValueError):
        pick_files(src, [5, 5])


def _join_module():
    spec = importlib.util.spec_from_file_location("join_shards", Path(__file__).parents[1] / "scripts/join_shards.py")
    js = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(js)
    return js


def _half(d, tokens, fp="abc", mix="m"):
    w = ShardWriter(d / "train.bin")
    w.write(np.array(tokens, dtype=np.uint16))
    w.close({"tokenizer_fingerprint": fp, "split": "train", "mix": mix})
    v = ShardWriter(d / "val_wikipedia.bin")
    v.write(np.array([9, 9], dtype=np.uint16))
    v.close({"source": "wikipedia"})
    (d / "data_report.json").write_text(json.dumps({"mix": mix}))


def test_join_shards_appends_and_survives_a_cut(tmp_path):
    js = _join_module()
    a, b, out = tmp_path / "a", tmp_path / "b", tmp_path / "out"
    a.mkdir(), b.mkdir()
    _half(a, [1, 2, 3], mix="first")
    _half(b, [4, 5], mix="second")
    # a join cut off after the move, with half of the second part appended twice
    state = {"first": json.loads((a / "train.json").read_text()), "second": json.loads((b / "train.json").read_text())}
    out.mkdir()
    (out / "join_state.json").write_text(json.dumps(state))
    (a / "train.bin").rename(out / "train.bin")
    (a / "train.json").unlink()
    with (out / "train.bin").open("ab") as fh:
        np.array([4, 4, 4], dtype=np.uint16).tofile(fh)
    meta = js.join(a, b, out, log=lambda m: None)
    assert np.fromfile(out / "train.bin", dtype=np.uint16).tolist() == [1, 2, 3, 4, 5]
    assert meta["tokens"] == 5 and meta["mix"] == "first + second"
    assert (out / "val_wikipedia.bin").exists() and (out / "val_wikipedia_part2.bin").exists()
    assert js.join(a, b, out, log=lambda m: None)["tokens"] == 5      # running again changes nothing
    c = tmp_path / "c"                                                 # a third part, joined onto the join
    c.mkdir()
    _half(c, [6], mix="third")
    meta = js.join(out, c, tmp_path / "all", log=lambda m: None)
    assert np.fromfile(tmp_path / "all" / "train.bin", dtype=np.uint16).tolist() == [1, 2, 3, 4, 5, 6]
    assert [p["mix"] for p in meta["parts"]] == ["first", "second", "third"]
    names = sorted(p.name for p in (tmp_path / "all").glob("val_wikipedia*.bin"))
    assert names == ["val_wikipedia.bin", "val_wikipedia_part2.bin", "val_wikipedia_part3.bin"]


def test_join_shards_refuses_other_tokenizer_or_broken_file(tmp_path):
    js = _join_module()
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    _half(a, [1, 2, 3], fp="one")
    _half(b, [4, 5], fp="two")
    with pytest.raises(SystemExit):
        js.join(a, b, tmp_path / "out", log=lambda m: None)
    assert (a / "train.bin").exists()                                  # nothing was moved
    _half(b, [4, 5], fp="one")
    with (b / "train.bin").open("ab") as fh:
        fh.write(b"\x00")                                              # a half-written file
    with pytest.raises(SystemExit):
        js.join(a, b, tmp_path / "out2", log=lambda m: None)
    assert (a / "train.bin").exists()


def test_prime_skips_documents_an_earlier_build_read(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("prepare_data", Path(__file__).parents[1] / "scripts/prepare_data.py")
    pd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pd)
    from ultron.training.datasets.registry import DatasetSource

    def doc(i):
        return " ".join(f"sentence {i} word{j} about topic{i * 7 + j} and more." for j in range(12))
    old, new = tmp_path / "old.txt", tmp_path / "new.txt"
    old.write_text("|".join(doc(i) for i in range(5)), encoding="utf-8")
    new.write_text("|".join([doc(2), doc(10), doc(4)]), encoding="utf-8")   # two copies, one new
    src = DatasetSource(name="toy", license="test", kind="txt", files=(str(old), str(new)), separator="|", local=True)
    monkeypatch.setitem(pd.REGISTRY, "toy", src)
    earlier = tmp_path / "earlier.yaml"
    earlier.write_text("sources:\n  toy:\n    train_tokens: 100\n", encoding="utf-8")   # read "all" files then
    for how in ("exact", "minhash"):
        exact, minhash = pd.ExactDeduper(), pd.MinHashDeduper()
        done = pd.prime_dedupers({"prime": {"from": str(earlier), "sources": {"toy": {"dedup": how, "files": [0, 1]}}}},
                                 exact, minhash, log=lambda m: None)
        assert done["toy"]["documents_remembered"] == 5
        kept = list(pd.clean_stream("toy", {"files": [1, 2], "dedup": how}, exact, minhash, Counter()))
        assert kept == [doc(10)]
    assert pd.prime_dedupers({}, None, None, log=print) == {}
    with pytest.raises(SystemExit):                       # files must be named, never taken from the registry
        pd.prime_dedupers({"prime": {"from": str(earlier), "sources": {"toy": {"dedup": "exact"}}}},
                          pd.ExactDeduper(), pd.MinHashDeduper(), log=lambda m: None)


def test_heldout_leak_check_finds_a_copied_document(tmp_path):
    spec = importlib.util.spec_from_file_location("leak", Path(__file__).parents[1] / "scripts/check_heldout_leak.py")
    lk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lk)
    rng = np.random.default_rng(0)
    bos, eos = 1, 2

    def doc(n):
        return np.concatenate([[bos], rng.integers(10, 8000, n), [eos]]).astype(np.uint16)
    held = [doc(300), doc(300), doc(10)]                  # the last is too short to check
    train = np.concatenate([doc(5000), held[1], doc(5000), held[0][:100]])   # all of doc 1, a third of doc 0
    (tmp_path / "train.bin").write_bytes(train.tobytes())
    (tmp_path / "held.bin").write_bytes(np.concatenate(held).tobytes())
    r = lk.check(tmp_path / "train.bin", [tmp_path / "held.bin"], bos, procs=1, log=lambda m: None,
                 chunk=1000)                              # small chunks: their edges are crossed on purpose
    f = r["files"][str(tmp_path / "held.bin")]
    assert f["documents"] == 2 and r["leaked_total"] == 1
    assert f["documents with any matching window"] == 2


def test_remove_heldout_copies_drops_only_real_copies(tmp_path):
    spec = importlib.util.spec_from_file_location("rm", Path(__file__).parents[1] / "scripts/remove_heldout_copies.py")
    rm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rm)
    rng = np.random.default_rng(1)
    bos, eos = 1, 2

    def wrap(body):
        return np.concatenate([[bos], body, [eos]]).astype(np.uint16)
    held_a, held_b = rng.integers(10, 8000, 400), rng.integers(10, 8000, 400)
    near_copy = held_a.copy()
    near_copy[200:210] = 7                                  # a few changed tokens: still a copy
    train_docs = [wrap(rng.integers(10, 8000, 3000)), wrap(np.concatenate([rng.integers(10, 8000, 50), near_copy])),
                  wrap(rng.integers(10, 8000, 3000)), wrap(np.concatenate([held_b[:100], rng.integers(10, 8000, 900)])),
                  wrap(rng.integers(10, 8000, 3000))]       # doc 3 holds only a quarter of held_b: kept
    train = np.concatenate(train_docs)
    (tmp_path / "train.bin").write_bytes(train.tobytes())
    (tmp_path / "held.bin").write_bytes(np.concatenate([wrap(held_a), wrap(held_b)]).tobytes())
    starts, remove, counts = rm.find_copies(tmp_path / "train.bin", [tmp_path / "held.bin"], bos, procs=1,
                                            chunk=700, log=lambda m: None)
    assert starts.tolist() == np.cumsum([0] + [len(d) for d in train_docs[:-1]]).tolist()
    assert remove.tolist() == [1] and counts["heldout_documents_with_copies"] == 1
    tokens, cut = rm.write_without(tmp_path / "train.bin", tmp_path / "new.bin", starts, remove)
    kept = np.fromfile(tmp_path / "new.bin", dtype=np.uint16)
    assert kept.tolist() == np.concatenate([d for i, d in enumerate(train_docs) if i != 1]).tolist()
    assert cut == len(train_docs[1]) and tokens == len(kept)


def test_remove_in_place_keeps_every_other_token(tmp_path):
    spec = importlib.util.spec_from_file_location("rm", Path(__file__).parents[1] / "scripts/remove_heldout_copies.py")
    rm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rm)
    rng = np.random.default_rng(2)
    docs = [np.concatenate([[1], rng.integers(10, 8000, int(rng.integers(5, 60))), [2]]).astype(np.uint16)
            for _ in range(40)]
    data = np.concatenate(docs)
    starts = np.cumsum([0] + [len(d) for d in docs[:-1]])
    for remove in ([3, 17, 38], [0], [39], [5, 6, 7, 36, 37, 39], []):
        path = tmp_path / "train.bin"
        path.write_bytes(data.tobytes())
        holes = rm.holes_of(starts, np.array(remove, dtype=np.int64), len(data))
        tokens, cut = rm.remove_in_place(path, holes)
        out = np.fromfile(path, dtype=np.uint16)
        kept = np.concatenate([d for i, d in enumerate(docs) if i not in remove])
        assert len(out) == tokens == len(kept) and cut == len(data) - len(kept)
        assert sorted(out.tolist()) == sorted(kept.tolist())               # the same tokens, only moved
        removed = {i: d.tobytes() for i, d in enumerate(docs) if i in remove}
        for d in removed.values():                                         # no removed document survives whole
            assert d not in out.tobytes() or any(d == k.tobytes() for i, k in enumerate(docs) if i not in remove)
        new_n, moves = rm.fill_plan(holes, len(data))
        for dst, src, length in moves:                                     # every move reads past the new end
            assert src >= new_n and dst + length <= new_n
