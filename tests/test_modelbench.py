"""The model benchmarks (tern/std/modelbench.tern, docs/modelbench.md): the suite's numbers equal an independent
numpy computation from each adapter's logits, the JSON record holds what comparisons need, the compare tool pairs
runs on the same data only, and compiled runs give the interpreter's numbers."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from test_int_forward import random_float_model
from test_train_int import native
from tern import intref as R
from tern.compiler import build

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples"
TIMING = ("speed.", )   # wall-clock metrics differ between runs


def tern(prog, *argv, binary=None):
    cmd = [str(binary)] if binary else [sys.executable, "-m", "tern", str(prog)]
    r = subprocess.run([*cmd, *map(str, argv)], capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert r.returncode == 0, r.stderr + r.stdout
    return r.stdout


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def nll_of(logits, targets):
    """Mean NLL (float64) and exact tie-aware top-1 of float32 logits (T, V) for targets (T)."""
    lg = logits.astype(np.float64)
    m = lg.max(1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(lg - m).sum(1))
    lt = lg[np.arange(len(targets)), targets]
    above = (lg > lt[:, None]).sum(1)
    equal = (lg == lt[:, None]).sum(1)
    top1 = np.where(above >= 1, 0.0, 1.0 / equal)
    return (lse - lt).mean(), top1.mean()


UNIFORM = """
import modelbench as B
from modelbench import Model, Decoder
let cfg = B.config(args())
let V = parse_int(B.opt(cfg, "vocab", "30"))
fn score(tok: tensor[int64, 1]) -> tensor[float32, 2] { return zeros("float32", [len(tok), V]) }
fn state(n: int) -> int { return 8 * n }
B.run(Model { name: "uniform", vocab: V, max_len: 0, params: 0, weight_bits: 0, state_bits: state, score: score,
              decoder: None }, cfg)
"""


def test_uniform_model_and_record(tmp_path):
    prog = tmp_path / "uniform.tern"
    prog.write_text(UNIFORM)
    data = np.random.default_rng(0).integers(0, 30, (5, 21))
    np.save(tmp_path / "d.npy", data)
    out = tmp_path / "r.jsonl"
    tern(prog, "uniform", "--data", tmp_path / "d.npy", "--seqs", 4, "--len", 20, "--reps", 1, "--out", out)
    (rec,) = records(out)
    m = rec["metrics"]
    assert rec["suite"] == "modelbench/1" and rec["model"] == "uniform"
    assert rec["data"]["seqs"] == 4 and rec["data"]["len"] == 20
    assert math.isclose(m["lm.nll"], math.log(30), rel_tol=1e-12)
    assert math.isclose(m["lm.top1"], 1 / 30, rel_tol=1e-9) and math.isclose(m["lm.top5"], 5 / 30, rel_tol=1e-9)
    assert math.isclose(m["recall.4.acc"], 1 / 30, rel_tol=1e-9)
    assert m["induction.16.gain"] == 0.0 and m["lm.nll_se"] == 0.0
    assert m["memory.state_kib@1024"] == 1.0 and m["consistency.repeat_identical"] == 1.0
    assert "consistency.decoder_max_abs_diff" not in m        # no decoder
    assert len(rec["series"]["lm.nll"]) == 4
    # the data hash depends on the tokens: another file gives another hash
    data[2, 3] = (data[2, 3] + 1) % 30
    np.save(tmp_path / "e.npy", data)
    tern(prog, "uniform", "--data", tmp_path / "e.npy", "--seqs", 4, "--len", 20, "--only", "lm", "--out", out)
    a, b = records(out)
    assert a["data"]["hash"] != b["data"]["hash"]
    table = tern(EX / "modelbench_compare.tern", out)
    assert "not comparable: different evaluation data" in table


def markov_files(tmp_path, V=24, n=6000, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.full(V, 0.2), V)
    x = [0]
    for _ in range(n - 1):
        x.append(rng.choice(V, p=P[x[-1]]))
    x = np.asarray(x, dtype=np.uint16)
    x[:4000].tofile(tmp_path / "train.bin")
    x[4000:].tofile(tmp_path / "valid.bin")
    return x[:4000].astype(np.int64), x[4000:].astype(np.int64)


def test_bigram_matches_numpy(tmp_path):
    V = 24
    train, valid = markov_files(tmp_path, V)
    out = tmp_path / "r.jsonl"
    tern(EX / "modelbench_bigram.tern", tmp_path / "train.bin", "--vocab", V, "--train-tokens", 4000,
         "--data", tmp_path / "valid.bin", "--seqs", 6, "--len", 40, "--only", "lm,consistency", "--out", out)
    (rec,) = records(out)
    uni = np.bincount(train, minlength=V)
    p1 = (uni + 1) / (len(train) + V)
    C = np.zeros((V, V))
    np.add.at(C, (train[:-1], train[1:]), 1)
    nv, cv = (C > 0).sum(1), C.sum(1)
    P = np.where(nv[:, None] > 0, (C + nv[:, None] * p1) / np.maximum(cv + nv, 1)[:, None], p1)
    win = valid[:6 * 41].reshape(6, 41)
    per_seq = []
    top1 = []
    for row in win:
        lg = np.log(P[row[:-1]]).astype(np.float32)
        nll, t1 = nll_of(lg, row[1:])
        per_seq.append(nll)
        top1.append(t1)
    assert np.allclose(rec["series"]["lm.nll"], per_seq, rtol=1e-6)
    assert math.isclose(rec["metrics"]["lm.top1"], np.mean(top1), rel_tol=1e-9)
    assert rec["metrics"]["consistency.decoder_max_abs_diff"] == 0.0


def int_model(tmp_path, vocab=37, seed=4):
    m = R.quantize_model(random_float_model(seed, vocab=vocab))
    np.savez(tmp_path / "m.npz", **m)
    return m


def test_int_transformer_matches_reference(tmp_path):
    m = int_model(tmp_path)
    data = np.random.default_rng(2).integers(0, 37, (3, 25))
    np.save(tmp_path / "d.npy", data)
    out = tmp_path / "r.jsonl"
    tern(EX / "modelbench_int.tern", tmp_path / "m.npz", "--data", tmp_path / "d.npy", "--seqs", 3, "--len", 24,
         "--only", "lm,consistency,memory", "--out", out)
    (rec,) = records(out)
    M = R.IntModel(m)
    per_seq = [nll_of((R.forward_seq(M, row[:-1]).astype(np.float32) / np.float32(65536)), row[1:])[0] for row in data]
    assert np.allclose(rec["series"]["lm.nll"], per_seq, rtol=1e-9)
    mt = rec["metrics"]
    assert mt["consistency.decoder_max_abs_diff"] == 0.0 and mt["consistency.repeat_identical"] == 1.0
    # parameters: 2 layers of 4 (64 x 64) + 3 (96 x 64) trit matrices, the embedding, its scales, the gains
    trits = 2 * (4 * 64 * 64 + 3 * 96 * 64)
    gains = 64 + 2 * (3 * 64 + 96 + 7)
    assert mt["memory.params"] == trits + 37 * 64 + 37 + gains


@native
def test_compiled_equals_interpreter(tmp_path):
    int_model(tmp_path)
    np.save(tmp_path / "d.npy", np.random.default_rng(3).integers(0, 37, (2, 65)))
    prog = EX / "modelbench_int.tern"
    build(prog.read_text(), str(tmp_path / "bench"), str(prog))
    args = [tmp_path / "m.npz", "--data", tmp_path / "d.npy", "--seqs", 2, "--len", 64, "--reps", 1]
    tern(prog, *args, "--out", tmp_path / "i.jsonl")
    tern(None, *args, "--out", tmp_path / "c.jsonl", binary=tmp_path / "bench")
    (a,), (b,) = records(tmp_path / "i.jsonl"), records(tmp_path / "c.jsonl")
    strip = lambda r: {k: v for k, v in r["metrics"].items() if not k.startswith(TIMING)}  # noqa: E731
    assert strip(a) == strip(b) and a["series"] == b["series"] and a["data"] == b["data"]


def test_files_type_check():
    """The suite and its programs pass the compiler's checker on their own (the module too, not only through an
    importer: a std module's type names must not clash with the prelude's)."""
    files = [ROOT / "tern" / "std" / "modelbench.tern", *sorted(EX.glob("modelbench_*.tern"))]
    r = subprocess.run([sys.executable, "-m", "tern.check", *map(str, files)], capture_output=True, text=True,
                       cwd=ROOT, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
