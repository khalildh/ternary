"""The ternary static embedder (examples/static_embed.tern, docs/static_embed.md): its prep encodes lines as HF
tokenizers does (after ASCII lowercasing), its integer InfoNCE gradient points where a float reference's does, and the
interpreter and the compiled program train the same table on a small synthetic set."""

import re
import subprocess
import sys

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders

from tern import target
from tern.compiler import build
from ternary.paths import ROOT

SRC = ROOT / "examples" / "static_embed.tern"
PREP = ROOT / "examples" / "static_embed_prep.tern"
BEIR = ROOT / "examples" / "static_embed_beir.tern"
native = pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs the compiler target")

LINES = ["Is Toprol XL the same as Metoprolol?", "", "how are babushka dolls made?",
         "Matryoshka dolls are made of wood — from lime, balsa, alder & birch.", "ÉCOLE École école 123 4567",
         "a " * 50, "The quick brown fox jumps over the lazy dog."]


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    out = tmp_path_factory.mktemp("semb") / "static_embed"
    build(SRC.read_text(), str(out), str(SRC))
    return out


def interp(src, *a):
    return subprocess.run([sys.executable, "-m", "tern", str(src), *map(str, a)], check=True, capture_output=True,
                          text=True, cwd=ROOT).stdout


def test_prep_matches_hf(tmp_path):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    text = [s.lower() for s in LINES] * 20
    tok.train_from_iterator(text, trainers.BpeTrainer(vocab_size=300, special_tokens=["<|endoftext|>"],
                                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.save(str(tmp_path / "tok.json"))
    (tmp_path / "t.txt").write_text("\n".join(LINES) + "\n")
    T = 12
    interp(PREP, tmp_path / "tok.json", tmp_path / "t.txt", tmp_path / "p", T, 2)
    ids, lens = np.load(tmp_path / "p.ids.npy"), np.load(tmp_path / "p.len.npy")
    assert ids.shape == (len(LINES), T) and ids.dtype == np.int32
    for i, s in enumerate(LINES):
        want = tok.encode("".join(c.lower() if c.isascii() else c for c in s)).ids[:T]
        assert list(ids[i, :lens[i]]) == want and (ids[i, lens[i]:] == 0).all()


def float_grad(Q, A, s=20):
    nq = np.linalg.norm(Q, axis=1, keepdims=True)
    na = np.linalg.norm(A, axis=1, keepdims=True)
    c = (Q / nq) @ (A / na).T
    p = np.exp(s * c - (s * c).max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    g = p - np.eye(len(Q))
    dq = (g @ (A / na) - (g * c).sum(1, keepdims=True) * Q / nq) / nq
    da = (g.T @ (Q / nq) - (g * c).sum(0)[:, None] * A / na) / na
    return dq, da


@native
def test_gradient_matches_float(tmp_path, exe):
    pre = tmp_path / "g"
    subprocess.run([str(exe), f"check={pre}", "B=32", "D=48"], check=True, capture_output=True)
    Q, A = (np.load(f"{pre}.{n}.npy").astype(np.float64) for n in ("q", "a"))
    dq, da = float_grad(Q, A)
    for name, ref, tol in (("dq", dq, 1e-4), ("da", da, 1e-4), ("dq8", dq, 3e-3), ("da8", da, 3e-3)):
        t = np.load(f"{pre}.{name}.npy").astype(np.float64)
        cos = (t * ref).sum() / np.linalg.norm(t) / np.linalg.norm(ref)
        assert cos > 1 - tol, (name, cos)


def synthetic(d, n, V, seed):
    """pairs whose answers repeat their question's tokens among filler, so retrieval is learnable"""
    r = np.random.default_rng(seed)
    for split, m in (("train", n), ("test", n // 4)):
        q = np.zeros((m, 6), np.int32)
        a = np.zeros((m, 10), np.int32)
        ql = r.integers(2, 7, m).astype(np.int32)
        al = r.integers(4, 11, m).astype(np.int32)
        for i in range(m):
            q[i, :ql[i]] = r.integers(1, V, ql[i])
            a[i, :al[i]] = r.integers(1, V, al[i])
            k = min(ql[i], al[i] - 1)
            a[i, :k] = q[i, :k]
        for side, ids, lens in (("q", q, ql), ("a", a, al)):
            np.save(d / f"{split}.{side}.ids.npy", ids)
            np.save(d / f"{split}.{side}.len.npy", lens)


@native
@pytest.mark.parametrize("extra", [["eta=7864"], ["idf=2", "wmax=3", "eta_end=400"]], ids=["plain", "weights"])
def test_interpreter_and_compiled_train_alike(tmp_path, exe, extra):
    synthetic(tmp_path, 96, 40, 0)
    opts = [f"dir={tmp_path}", "V=40", "D=64", "B=16", "steps=12", "every=4", "eval_every=12", "mrl=1", *extra]
    c = subprocess.run([str(exe), *opts, f"out={tmp_path / 'c.npy'}"], check=True, capture_output=True,
                       text=True).stdout
    i = interp(SRC, *opts, f"out={tmp_path / 'i.npy'}")
    strip = lambda s: re.sub(r"\(\d+ ms/step\)", "", s)
    assert strip(c) == strip(i)
    assert (np.load(tmp_path / "c.npy") == np.load(tmp_path / "i.npy")).all()
    if extra == ["eta=7864"]:
        first, last = (float(re.search(r"D=64: MRR@10 ([\d.]+)", s).group(1)) for s in c.split("\n") if "D=64:" in s)
        assert last > first


def test_beir_scorer_matches_numpy(tmp_path):
    """examples/static_embed_beir.tern's NDCG@10 against static_embed/nanobeir.py's on exact cosines"""
    from static_embed.nanobeir import ndcg10, qrels
    r = np.random.default_rng(3)
    V, D = 30, 16
    E = r.integers(-1, 2, (V, D)).astype(np.int8)
    W = r.integers(1, 4, V).astype(np.int64)
    d = tmp_path / "Toy"
    d.mkdir()
    for side, n, T in (("queries", 12, 5), ("corpus", 40, 20)):
        ids = r.integers(1, V, (n, T)).astype(np.int32)
        lens = r.integers(1, T + 1, n).astype(np.int32)
        ids[np.arange(T)[None] >= lens[:, None]] = 0
        np.save(d / f"{side}.ids.npy", ids)
        np.save(d / f"{side}.len.npy", lens)
    (d / "qrels.tsv").write_text("".join(f"{q}\t{c}\n" for q in range(11) for c in r.choice(40, 1 + q % 3, replace=False)))
    np.save(tmp_path / "E.npy", E)
    np.save(tmp_path / "W.npy", W)
    out = interp(BEIR, f"table={tmp_path / 'E.npy'}", f"weights={tmp_path / 'W.npy'}", f"dir={tmp_path}", "sets=Toy")

    def emb(side):
        ids, lens = np.load(d / f"{side}.ids.npy"), np.load(d / f"{side}.len.npy")
        w = (np.arange(ids.shape[1])[None] < lens[:, None]) * W[ids]
        return np.einsum("nt,ntd->nd", w, E[ids].astype(np.int64))

    C = emb("corpus")
    want = ndcg10((emb("queries") @ C.T) / np.maximum(np.linalg.norm(C, axis=1), 1)[None], qrels(d))
    got = float(re.search(r"Toy: NDCG@10 ([\d.]+)", out).group(1))
    assert abs(got - round(10000 * want) / 100) < 1e-9, (got, want)     # tern int() rounds
