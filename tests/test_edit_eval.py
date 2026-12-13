"""The fact-editing evaluation on the compiled model (examples/edit_eval_hybrid.tern, edit/model.py int_batch) on tiny
random hybrids: score rows and greedy continuations (mixed lengths, several length buckets and batches, padded rows,
n = 0, stop ids) are the numpy spec's (tern/intref_hybrid.py, tern/intref_hybrid_decode.py) bit for bit, compiled on
the CPU and the GPU and interpreted; edited parameters are written as a checkpoint whose unchanged files are links;
and evaluate() gives the same result dict on both backends."""

import sys

import numpy as np
import pytest

from edit import evaluate as EV, facts as FS, model as M
from tern import intref_hybrid as H, target
from tern.compiler import build
from test_modelbench_hybrid import make_ckpt

on_metal = target.METAL
V = 70


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    b = tmp_path_factory.mktemp("bin") / "edit_eval_hybrid"
    build(M.EVAL_PROG.read_text(), str(b), str(M.EVAL_PROG))
    return b


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    # d32 L2 H2 F6, 9 K / V levels, window 64 (buckets 32 and 64), CQ 45
    d = make_ckpt(tmp_path_factory.mktemp("edit_eval") / "run", V=V, cfg_rest=(32, 2, 2, 6, 4, 1, 64, 45))
    cfg, par = M.load(d)
    return d, cfg, par


def queries(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for L in (1, 2, 5, 31, 32, 33, 40, 64, 7, 7, 7, 12):
        s = [int(x) for x in rng.integers(0, V, L)]
        lo = int(rng.integers(0, L))
        rows.append((s, lo, int(rng.integers(lo + 1, L + 1))))
    greedy = []
    for i in range(37):                         # two chunks of decoder rows (32 + 5, the second padded)
        L = int(rng.integers(1, 20))
        greedy.append(([int(x) for x in rng.integers(0, V, L)], int(rng.integers(0, 9)), ()))
    return rows, greedy


def with_stops(cfg, par, greedy, monkeypatch):
    """Stop ids that cut some continuations: a token from the middle of a few of the numpy continuations."""
    monkeypatch.setenv("EDIT_INT", "numpy")
    _, g = M.int_batch(cfg, par, greedy=greedy)
    out = list(greedy)
    for i in range(0, len(g), 3):
        if len(g[i]) >= 2:
            out[i] = (greedy[i][0], greedy[i][1], (g[i][len(g[i]) // 2], 1))
    return out


def same(a, b):
    ra, ga = a
    rb, gb = b
    assert len(ra) == len(rb) and len(ga) == len(gb)
    for x, y in zip(ra, rb):
        assert x.shape == y.shape and (x == y).all()
    assert ga == gb


@pytest.mark.parametrize("dev", ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(not on_metal, reason="Metal"))])
def test_compiled_equals_numpy(model, binary, dev, monkeypatch):
    _, cfg, par = model
    rows, greedy = queries()
    greedy = with_stops(cfg, par, greedy, monkeypatch)
    assert any(len(s) > 1 for _, _, s in greedy)
    monkeypatch.setenv("EDIT_INT", "numpy")
    ref = M.int_batch(cfg, par, rows, greedy)
    assert any(len(g) < n for g, (_, n, _) in zip(ref[1], greedy))          # some stop cut a continuation
    monkeypatch.setenv("TERN_DEVICE", dev)
    same(M.compiled_batch(cfg, par, rows, greedy, cmd=[str(binary)]), ref)
    # small batches: every bucket in several forward batches of fewer rows
    same(M.compiled_batch(cfg, par, rows, greedy, opts=["tokens=64", "rows=2"], cmd=[str(binary)]), ref)


def test_interpreter_equals_numpy(model, monkeypatch):
    _, cfg, par = model
    rows, greedy = queries(1)
    rows, greedy = rows[:4] + rows[6:8], greedy[:4]
    monkeypatch.setenv("EDIT_INT", "numpy")
    ref = M.int_batch(cfg, par, rows, greedy)
    monkeypatch.setenv("TERN_DEVICE", "cpu")
    same(M.compiled_batch(cfg, par, rows, greedy, cmd=[sys.executable, "-m", "tern", str(M.EVAL_PROG)]), ref)


def test_edited_params_written(model, tmp_path, monkeypatch, binary):
    d, cfg, par = model
    p2 = dict(par)
    p2["1.C"] = np.clip(par["1.C"] + 3000, -32512, 32512)
    out = M.write_params(cfg, p2, tmp_path / "run")
    assert (out / "0.C.npy").is_symlink() and not (out / "1.C.npy").is_symlink()
    cfg2, p3 = M.load(out)
    assert cfg2.vec().tolist() == cfg.vec().tolist()
    for n in par:
        assert (p3[n] == p2[n]).all(), n
    rows, greedy = queries(2)
    monkeypatch.setenv("EDIT_INT", "numpy")
    ref = M.int_batch(cfg, p2, rows, greedy)
    assert any((a != b).any() for a, b in zip(ref[0], M.int_batch(cfg, par, rows)[0]))   # the edit shows
    monkeypatch.setenv("EDIT_INT", "compiled")
    monkeypatch.setenv("EDIT_EVAL_BIN", str(binary))
    monkeypatch.setenv("TERN_DEVICE", "cpu")
    same(M.int_batch(cfg, p2, rows, greedy), ref)


@pytest.mark.parametrize("dev", ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(not on_metal, reason="Metal"))])
def test_serve_equals_numpy(model, binary, dev, monkeypatch):
    """serve: one process answers query after query, the edited matrices swapped in and out, as the numpy spec."""
    _, cfg, par = model
    rows, _ = queries(3)
    p2 = dict(par)
    p2["1.C"] = np.clip(par["1.C"] + 3000, -32512, 32512)
    rng = np.random.default_rng(4)
    tok = rng.integers(0, V, (3, 32)).astype(np.int64)
    tgt = rng.integers(0, V, (3, 32)).astype(np.int64)
    monkeypatch.setenv("EDIT_INT", "numpy")
    ref = {id(p): M.int_batch(cfg, p, rows)[0] for p in (par, p2)}
    assert any((a != b).any() for a, b in zip(ref[id(par)], ref[id(p2)]))                  # the edit shows
    tr = H.Trainer(H.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 3, 32, cfg.CQ, D0=cfg.D0), p2,
                   yarn=M.ROPE[0], yarn_t0=M.ROPE[1])
    ref_loss = np.asarray(tr.forward(tok.reshape(-1), tgt.reshape(-1))["loss"]).reshape(3, 32)
    monkeypatch.setenv("TERN_DEVICE", dev)
    S = M.IntServer(cfg, par, opts=["tokens=64", "rows=2"], cmd=[str(binary)])
    try:
        for p in (par, p2, p2, par, p2):                                    # edit, again, undo, redo
            same((S.query(p, rows)[0], []), (ref[id(p)], []))
        _, L = S.query(p2, loss=(tok, tgt))
        assert L.shape == (3, 32) and (L == ref_loss).all()
    finally:
        S.close()


def chat_tokenizer(path):
    from tokenizers import Tokenizer as T, decoders, models, pre_tokenizers, trainers

    from ternary.tokens import Tokenizer
    tok = T(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    text = ["The capital of France is Paris. What is the capital of Italy? Once upon a time there was a cat."] * 20
    tok.train_from_iterator(text, trainers.BpeTrainer(
        vocab_size=300, special_tokens=["<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.save(str(path))
    return Tokenizer(path)


def test_evaluate_same_on_both_backends(tmp_path, binary, monkeypatch):
    """The whole evaluation (Baseline, then evaluate on edited parameters) gives the same dict."""
    d = make_ckpt(tmp_path / "run", V=300, cfg_rest=(32, 2, 2, 6, 4, 1, 128, 45))
    tok = chat_tokenizer(tmp_path / "tok.json")
    cfg, par = M.load(d)
    p2 = dict(par)
    p2["1.C"] = np.clip(par["1.C"] + np.random.default_rng(0).integers(-4000, 4000, par["1.C"].shape), -32512, 32512)
    facts = [FS.make("Zorbania", "Quellport"), FS.make("Chile", "Vienna")]
    res = {}
    monkeypatch.setenv("EDIT_EVAL_BIN", str(binary))
    monkeypatch.setenv("TERN_DEVICE", "auto" if on_metal else "cpu")
    for b in ("numpy", "compiled"):
        monkeypatch.setenv("EDIT_INT", b)
        base = EV.Baseline(cfg, par, tok)
        res[b] = (EV.evaluate(base, p2, facts), base.nbr_g, base.unrel_g, base.chat_g)
    assert res["numpy"] == res["compiled"]
