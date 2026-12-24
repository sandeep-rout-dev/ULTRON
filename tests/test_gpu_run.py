"""Driving a training on a rented GPU (MEDIUM_V1_PLAN.md), tested against a folder on this computer that stands
in for the machine: the same remote.py runs there, so only SSH itself is left for the rehearsal."""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import pytest
import yaml

from scripts.gpu_run import Local, code_tar, fetch, parse_ssh, push_data, push_file
from tests.test_training import GOOD, _make_data
from ultron.core.tokenizer import UltronTokenizer

quiet = lambda *_: None


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    b = Local(tmp_path_factory.mktemp("machine"))
    b.untar(code_tar(committed=False))
    return b


def test_the_ssh_line_from_vast_is_read():
    assert parse_ssh("ssh -p 41234 root@ssh5.vast.ai -L 8080:localhost:8080") == \
        {"host": "ssh5.vast.ai", "port": 41234, "user": "root"}
    with pytest.raises(SystemExit):
        parse_ssh("connect to the machine")


def test_the_code_arrives_with_its_commit(box):
    info = box.remote(["info"])
    assert info["code_commit"].endswith("+uncommitted") and (box.root / "ultron" / "ultron" / "paths.py").exists()
    assert info["gpus"] == [] or isinstance(info["gpus"], list)


def test_nothing_outside_the_machines_folder_is_touched(box):
    for bad in ("../outside", "/etc/passwd"):
        with pytest.raises(SystemExit, match="refused"):
            box.remote(["hash", bad])


def test_data_goes_up_in_checked_parts_and_a_broken_upload_goes_on(box, tmp_path):
    rng = np.random.default_rng(1)
    (tmp_path / "train.bin").write_bytes(rng.integers(0, 256, 3500, dtype=np.uint8).tobytes())
    (tmp_path / "val_a.bin").write_bytes(b"small")
    push_data(box, tmp_path, "data/t", part=1000, log=quiet)
    for f in ("train.bin", "val_a.bin"):
        assert (box.root / "data/t" / f).read_bytes() == (tmp_path / f).read_bytes()
    assert not list((box.root / "data/t").glob("*.part*"))
    assert push_file(box, tmp_path / "train.bin", "data/t/train.bin", 1000, quiet) == {"sent_parts": 0}

    (box.root / "data/t/train.bin").unlink()                              # cut off after the first part
    (box.root / "data/t/train.bin.part000").write_bytes((tmp_path / "train.bin").read_bytes()[:1000])
    assert push_file(box, tmp_path / "train.bin", "data/t/train.bin", 1000, quiet) == {"sent_parts": 3}
    assert (box.root / "data/t/train.bin").read_bytes() == (tmp_path / "train.bin").read_bytes()


def test_a_file_that_comes_out_different_is_not_kept(box):
    (box.root / "data/j").mkdir(parents=True)
    (box.root / "data/j/x.part000").write_bytes(b"abc")
    with pytest.raises(SystemExit, match="came out different"):
        box.remote(["join", "data/j/x", "1", hashlib.sha256(b"abd").hexdigest()])
    assert not (box.root / "data/j/x").exists() and (box.root / "data/j/x.part000").exists()


def test_a_training_runs_there_and_its_weights_come_home_checked(box, tmp_path):
    tok = UltronTokenizer.train([GOOD * 5, "Once upon a time there was a cat. " * 50], vocab_size=300, log=quiet)
    tok.save(box.root / "ultron" / "config" / "tokenizers" / "tiny_gpu_test.json")
    (tmp_path / "data").mkdir()
    _make_data(tok, tmp_path / "data")
    push_data(box, tmp_path / "data", "data/tiny", log=quiet)
    out = box.root / "runs" / "tiny"
    cfg = dict(tokenizer="config/tokenizers/tiny_gpu_test.json", run_name="tiny", data_dir=str(box.root / "data/tiny"),
               out_dir=str(out), model="nano", model_overrides=dict(d_model=32, n_layers=2, n_heads=4, max_seq_len=32),
               total_tokens=4 * 32 * 2 * 40, batch_size=4, grad_accum=2, lr=3e-3, min_lr=3e-4, warmup_steps=5,
               eval_every=10, eval_batches=2, log_every=5, checkpoint_every=10, milestone_every=1000,
               sample_every=1000, sample_prompts=["Once"], backup_dir=str(box.root / "backups"), threads=2,
               device="auto", save_minutes=1)
    (box.root / "ultron" / "config" / "train" / "tiny_gpu_test.yaml").write_text(yaml.safe_dump(cfg))

    started = box.remote(["start", "pretrain", "config/train/tiny_gpu_test.yaml"])
    assert started["started"]
    end = time.time() + 180
    while time.time() < end:
        st = box.remote(["status", str(out)])
        if st["summary"] and not st["running"]:
            break
        time.sleep(1)
    assert st["summary"]["stopped_because"] == "finished" and st["summary"]["step"] == 40, st["console"]

    home = tmp_path / "home"
    dest = fetch(box, str(out), "latest", home, log=quiet)
    from ultron.core.language_model import load_model
    model, meta = load_model(dest)
    assert meta["step"] == 40 and not (dest / "training_state.pt").exists()
    (out / "latest" / "model.pt").write_bytes(b"spoiled")               # a copy that does not match its fingerprint
    with pytest.raises(SystemExit, match="arrived changed"):
        fetch(box, str(out), "latest", home, log=quiet)
    assert json.loads((dest / "meta.json").read_text())["step"] == 40   # the good copy at home was kept
