import json
import math
import shutil
import threading

import pytest
import torch

from ultron.core.language_model import (IGNORE_INDEX, PRESETS, ModelConfig, UltronLM, backup_checkpoint,
                                        get_config, load_model, load_training_state, read_meta, rng_state,
                                        recover_checkpoint, save_checkpoint, set_aside, set_rng_state)

TINY = ModelConfig(vocab_size=300, d_model=32, n_layers=2, n_heads=4, max_seq_len=32, name="tiny")
FP = "test-fingerprint"


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


@pytest.fixture
def model():
    return UltronLM(TINY)


# ---------------------------------------------------------------- config
@pytest.mark.parametrize("name", list(PRESETS))
def test_preset_param_estimate_matches_real_model(name):
    cfg = get_config(name)
    with torch.device("meta"):  # build without allocating memory
        m = UltronLM(cfg)
    assert m.num_params() == cfg.estimated_params()


def test_preset_sizes():
    sizes = {n: get_config(n).estimated_params() / 1e6 for n in PRESETS}
    assert 1.0 < sizes["nano"] < 2.0
    assert 12 < sizes["micro"] < 16
    assert 30 < sizes["small"] < 40
    assert 85 < sizes["base"] < 115


@pytest.mark.parametrize("changes", [dict(ffn="mlp"), dict(norm="layer"), dict(tie_embeddings=False),
                                     dict(n_kv_heads=2), dict(positional="sinusoidal")])
def test_variant_param_estimates(changes):
    cfg = TINY.with_(**changes)
    assert UltronLM(cfg).num_params() == cfg.estimated_params()


def test_config_validation_and_roundtrip(tmp_path):
    with pytest.raises(ValueError):
        ModelConfig(d_model=30, n_heads=4)
    with pytest.raises(ValueError):
        ModelConfig(ffn="bogus")
    TINY.save(tmp_path / "c.json")
    assert ModelConfig.load(tmp_path / "c.json") == TINY
    with pytest.raises(ValueError):
        ModelConfig.from_dict({**TINY.to_dict(), "nonsense": 1})


# ---------------------------------------------------------------- forward
def test_forward_shapes_and_initial_loss(model):
    ids = torch.randint(0, 300, (3, 20))
    logits, loss = model(ids, targets=torch.randint(0, 300, (3, 20)))
    assert logits.shape == (3, 20, 300)
    # a fresh model should be close to uniform guessing: ln(300) = 5.70
    assert abs(loss.item() - UltronLM.random_init_loss(300)) < 0.3
    assert model(ids)[1] is None


def test_ignore_index(model):
    ids = torch.randint(0, 300, (1, 10))
    tgt = torch.randint(0, 300, (1, 10))
    logits, loss = model(ids, tgt)
    tgt2 = tgt.clone()
    tgt2[0, :5] = IGNORE_INDEX
    _, loss2 = model(ids, tgt2)
    manual = torch.nn.functional.cross_entropy(logits[0, 5:], tgt[0, 5:])
    assert torch.allclose(loss2, manual, atol=1e-5)


def test_model_is_causal(model):
    ids = torch.randint(0, 300, (1, 16))
    ids2 = ids.clone()
    ids2[0, 10:] = (ids2[0, 10:] + 1) % 300
    a, _ = model(ids)
    b, _ = model(ids2)
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-5)


def test_context_window_enforced(model):
    with pytest.raises(ValueError, match="context window"):
        model(torch.zeros(1, 33, dtype=torch.long))


def test_padding_mask_and_bf16(model):
    ids = torch.randint(0, 300, (2, 12))
    mask = torch.ones(2, 12, dtype=torch.bool)
    mask[0, :5] = False
    logits, _ = model(ids, attn_mask=mask)
    assert torch.isfinite(logits).all()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits, loss = model(ids, targets=ids)
    assert torch.isfinite(loss)


def test_untied_and_sinusoidal_models_run():
    for cfg in (TINY.with_(tie_embeddings=False), TINY.with_(positional="sinusoidal")):
        logits, loss = UltronLM(cfg)(torch.randint(0, 300, (1, 8)), torch.randint(0, 300, (1, 8)))
        assert torch.isfinite(loss)


# ---------------------------------------------------------------- checkpoints
def test_checkpoint_round_trip(model, tmp_path):
    p = save_checkpoint(tmp_path / "ck", model, FP, step=7, metrics={"val_loss": 1.5})
    loaded, meta = load_model(p, expected_tokenizer_fingerprint=FP)
    ids = torch.randint(0, 300, (2, 10))
    assert torch.equal(model(ids)[0], loaded(ids)[0])
    assert meta["step"] == 7 and meta["metrics"]["val_loss"] == 1.5
    assert meta["num_params"] == model.num_params() and meta["tokenizer_fingerprint"] == FP
    assert not (tmp_path / "ck.tmp").exists()


def test_checkpoint_tied_weights_stay_tied(model, tmp_path):
    loaded, _ = load_model(save_checkpoint(tmp_path / "ck", model, FP))
    assert loaded.head.weight is loaded.embedding.weight


def test_checkpoint_refuses_wrong_tokenizer(model, tmp_path):
    p = save_checkpoint(tmp_path / "ck", model, FP)
    with pytest.raises(ValueError, match="tokenizer mismatch"):
        load_model(p, expected_tokenizer_fingerprint="other")


def test_checkpoint_detects_corruption(model, tmp_path):
    p = save_checkpoint(tmp_path / "ck", model, FP)
    data = bytearray((p / "model.pt").read_bytes())
    data[-100] ^= 0xFF
    (p / "model.pt").write_bytes(bytes(data))
    with pytest.raises(ValueError, match="corrupted"):
        load_model(p)


def test_checkpoint_overwrite(model, tmp_path):
    p = tmp_path / "latest"
    save_checkpoint(p, model, FP, step=1)
    save_checkpoint(p, model, FP, step=2)
    assert read_meta(p)["step"] == 2
    assert sorted(x.name for x in tmp_path.iterdir()) == ["latest"]


def _saved(model, path, step):
    return save_checkpoint(path, model, FP, step=step, training_state={"step": step})


def test_recover_after_a_power_cut_at_any_point_of_a_save(model, tmp_path):
    """save_checkpoint writes X.tmp, renames X to X.old, then X.tmp to X. Cut the power between any two steps."""
    x, tmp, old = tmp_path / "latest", tmp_path / "latest.tmp", tmp_path / "latest.old"
    assert recover_checkpoint(x) is None                               # nothing saved yet: a new run

    _saved(model, x, 1)                                                # cut while X.tmp was being written
    tmp.mkdir()
    (tmp / "model.pt").write_bytes(b"half")
    assert recover_checkpoint(x) == x and load_training_state(x)["step"] == 1

    shutil.rmtree(tmp)                                                 # cut after X.tmp was complete
    _saved(model, tmp_path / "new", 2).rename(tmp)
    assert recover_checkpoint(x) == x and load_training_state(x)["step"] == 2
    assert load_training_state(old)["step"] == 1                       # the older one is kept as X.old
    shutil.rmtree(old)

    _saved(model, x, 2).rename(old)                                    # cut between the two renames
    _saved(model, tmp_path / "new", 3).rename(tmp)
    assert not x.exists()
    assert recover_checkpoint(x) == x and load_training_state(x)["step"] == 3

    _saved(model, old, 2)                                              # cut before X.old was removed
    assert recover_checkpoint(x) == x and load_training_state(x)["step"] == 3


def test_recover_falls_back_when_the_newest_is_damaged(model, tmp_path):
    x, old = tmp_path / "latest", tmp_path / "latest.old"
    _saved(model, x, 5)
    _saved(model, old, 4)
    (x / "training_state.pt").write_bytes(b"\0" * 100)                 # what an unflushed file looks like afterwards
    assert recover_checkpoint(x) == x and load_training_state(x)["step"] == 4
    assert any(p.name.startswith("latest.damaged") for p in tmp_path.iterdir())     # kept, not deleted


def test_a_file_held_open_for_a_moment_does_not_end_the_run(model, tmp_path):
    x = _saved(model, tmp_path / "latest", 1)
    held = (x / "meta.json").open("rb")                                # as a virus scanner does
    threading.Timer(1.0, held.close).start()
    _saved(model, x, 2)
    assert read_meta(x)["step"] == 2 and [p.name for p in tmp_path.iterdir()] == ["latest"]


def test_starting_over_keeps_the_old_run_but_never_resumes_it(model, tmp_path):
    x = tmp_path / "latest"
    _saved(model, x, 30_000)
    set_aside(x)
    assert recover_checkpoint(x) is None
    _saved(model, x, 50)
    assert recover_checkpoint(x) == x and read_meta(x)["step"] == 50
    assert [read_meta(p)["step"] for p in tmp_path.glob("latest.before-fresh-*")] == [30_000]


def test_recover_never_starts_over_silently(model, tmp_path):
    x = _saved(model, tmp_path / "latest", 5)
    (x / "model.pt").write_bytes(b"broken")
    with pytest.raises(ValueError, match="none of them is intact"):
        recover_checkpoint(x)


def test_checkpoints_saved_before_the_training_state_had_a_checksum_still_load(model, tmp_path):
    x = _saved(model, tmp_path / "latest", 5)
    meta = read_meta(x)
    del meta["training_state_sha256"]
    (x / "meta.json").write_text(json.dumps(meta))
    assert recover_checkpoint(x) == x


def _train_steps(model, opt, n, seed):
    g = torch.Generator().manual_seed(seed)
    for _ in range(n):
        ids = torch.randint(0, 300, (2, 16), generator=g)
        _, loss = model(ids, ids)
        opt.zero_grad()
        loss.backward()
        opt.step()


def test_resume_training_is_exact(tmp_path):
    torch.manual_seed(1)
    m = UltronLM(TINY)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    _train_steps(m, opt, 3, seed=10)
    p = save_checkpoint(tmp_path / "ck", m, FP, step=3,
                        training_state={"optimizer": opt.state_dict(), "rng": rng_state(), "data_pos": 3})
    _train_steps(m, opt, 2, seed=20)            # uninterrupted run continues

    m2, meta = load_model(p)
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
    st = load_training_state(p)
    opt2.load_state_dict(st["optimizer"])
    set_rng_state(st["rng"])
    assert st["data_pos"] == 3 and meta["resumable"]
    _train_steps(m2, opt2, 2, seed=20)          # resumed run continues the same way
    for a, b in zip(m.state_dict().values(), m2.state_dict().values()):
        assert torch.equal(a, b)


def test_backup_is_verified_copy(model, tmp_path):
    p = save_checkpoint(tmp_path / "ck", model, FP)
    dest = backup_checkpoint(p, tmp_path / "backups")
    assert (dest / "model.pt").exists()
    assert json.loads((dest / "meta.json").read_text())["model_sha256"] == read_meta(p)["model_sha256"]
