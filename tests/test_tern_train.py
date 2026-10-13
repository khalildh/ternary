"""Training in tern on a corpus (examples/corpus.tern): examples/hybrid_train.tern train corpus=NAME takes the
vocabulary from the corpus's tokenizer and keeps the tokenizer and corpus in the run; examples/attn_model.tern
reads the run as it is (load_run: the trainer's loss to float32 rounding), so examples/chat_attn.tern and the chat
harness serve it, with token ids or text; examples/train_tiny_end_to_end.tern corpus=NAME trains the integer
model on the corpus's token files."""

import os
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from phase0 import web_data as W
from tern.compiler import build

ROOT = Path(__file__).resolve().parent.parent
on_metal = platform.machine() == "arm64" and platform.system() == "Darwin" and shutil.which("clang")
pytestmark = pytest.mark.skipif(not on_metal, reason="needs clang and Metal on Apple Silicon")

DOCS = [f"Document {i}: the {w} river flows {i % 7} miles to the sea, past {i * 3} houses."
        for i, w in enumerate(["long", "wide", "cold", "slow"] * 60)]
SMALL = ["dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=20"]


def batches(docs, size=16):
    return lambda: iter([docs[i:i + size] for i in range(0, len(docs), size)])


@pytest.fixture(scope="module")
def tmp(tmp_path_factory):
    """A working directory with the corpus data/web (vocabulary 300) and the compiled programs."""
    d = tmp_path_factory.mktemp("tt")
    W.build(d / "data" / "web", batches(DOCS[:200]), batches(DOCS[200:]), vocab_size=300, tokens=20000,
            tokenizer_bytes=6000)
    for p in ("hybrid_train", "chat_attn", "hybrid_attn_check", "train_tiny_end_to_end"):
        src = ROOT / "examples" / f"{p}.tern"
        build(src.read_text(), d / p, src)
    return d


def run(tmp, *args, t=300, ok=True, cwd=None):
    r = subprocess.run(["perl", "-e", f"alarm {t}; exec @ARGV", *map(str, args)], capture_output=True, text=True,
                       timeout=t + 30, cwd=cwd or tmp, env={**os.environ, "TERN_DEVICE": "auto"})
    if ok:
        assert r.returncode == 0, r.stdout + r.stderr
    return r


@pytest.fixture(scope="module")
def tern_run(tmp):
    run(tmp, tmp / "hybrid_train", "train", "runs/web", "corpus=web", "tokens=2000", *SMALL)
    return tmp / "runs" / "web"


def test_run_keeps_its_corpus(tmp, tern_run):
    assert np.load(tern_run / "cfg.npy").tolist() == [300, 32, 2, 2, 6, 1, 2, 20]   # V from the tokenizer
    assert (tern_run / "tokenizer.json").read_bytes() == (tmp / "data" / "web" / "tokenizer.json").read_bytes()
    assert (tern_run / "data.txt").read_text() == "data/web\n"
    log = (tern_run / "log.txt").read_text().split("\n")
    assert [ln.split()[0] for ln in log if ln][-1] == "val" and (tern_run / "params.npy").exists()


def test_missing_corpus(tmp):
    r = run(tmp, tmp / "hybrid_train", "train", "runs/none", "corpus=nope", ok=False)
    assert r.returncode != 0
    assert "corpus data/nope: tokenizer.json, train.bin, valid.bin missing" in r.stdout + r.stderr
    assert "phase0.web_data nope" in r.stdout + r.stderr


def test_attn_model_reads_the_run(tmp, tern_run):
    """attn_model.load_run's logits (the KV-cache forward of the chat programs) give the trainer's loss."""
    ids = np.fromfile(tmp / "data" / "web" / "valid.bin", dtype=np.uint16)[5:26]
    out = run(tmp, tmp / "hybrid_attn_check", tern_run, *ids.tolist()).stdout.split()
    a, b = float(out[1]), float(out[3])
    assert out[0] == "trainer" and out[2] == "attn_model" and abs(a - b) < 1e-5 and 1.0 < a < 8.0


def test_chat_attn_on_a_run(tmp, tern_run):
    assert run(tmp, tmp / "chat_attn", tern_run, "--info").stdout.startswith(
        "info vocab=300 max_len=20 dim=32 layers=2 heads=2 params=")
    lines = run(tmp, tmp / "chat_attn", tern_run, "--prompt", "0,5,9", "--max-new", "40", "--seed", "3",
                "--stop", "-1").stdout.split("\n")
    assert lines[0].startswith("prefill 3 ") and lines[-2].startswith("end length 17 ")   # the window: 20 tokens
    assert all(0 <= int(ln.split()[1]) < 300 for ln in lines[1:-2])
    text = run(tmp, tmp / "chat_attn", tern_run, "--text", "Document 7: the", "--max-new", "8", "--seed", "3",
               "--temp", "0").stdout.split("\n")
    assert text[0].startswith("Document 7: the") and text[1].startswith("[")


def test_chat_harness_serves_a_run(tmp, tern_run, monkeypatch):
    from chat import engine as E
    from chat.sampling import Params
    assert E.is_tern_run(tern_run) and E.run_tokenizer(tern_run) == tern_run / "tokenizer.json"
    monkeypatch.setattr(E, "build_binary", lambda *a, **k: tmp / "chat_attn")
    b = E.open_backend("auto", tern_run)
    assert isinstance(b, E.AttnBackend) and b.info["vocab"] == 300 and b.info["max_len"] == 20
    ev = list(b.generate([0, 5, 9], Params(max_new=5, seed=1, stop=())))
    assert [e["type"] for e in ev] == ["prefill"] + ["token"] * 5 + ["end"]


def test_integer_trainer_on_a_corpus(tmp):
    (tmp / "e2e").mkdir()
    out = run(tmp, tmp / "train_tiny_end_to_end", "out=e2e", "corpus=web", "preset=micro", "steps=4", "batch=2",
              "seq=16", "warmup=2", "eval_every=4", "eval_windows=2").stdout
    n = len(np.fromfile(tmp / "data" / "web" / "train.bin", dtype=np.uint16))
    assert f"corpus data/web: {n} train tokens" in out and "tokenizer: vocab 300" in out
    assert (tmp / "e2e" / "model_out.npz").exists() and not (tmp / "e2e" / "train.bin").exists()


def test_chat_attn_interpreter_equals_compiled(tmp, tern_run):
    import sys
    args = [tern_run, "--text", "Document 7: the", "--max-new", "4", "--seed", "5"]
    want = run(tmp, tmp / "chat_attn", *args).stdout
    got = run(tmp, sys.executable, "-m", "tern", ROOT / "examples" / "chat_attn.tern", *args, t=600,
              cwd=ROOT)
    assert got.stdout.split("\n")[0] == want.split("\n")[0]
