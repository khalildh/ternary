"""Sparse pairs of the integer hybrid's cube (tern/intref_hybrid.py sparse_pairs; docs/integer_hybrid.md "Sparse
pairs"): pair k of a token is kept iff |xy_k| a_xy >= thr[l, k], else zeroed before the C product. The decoder
(examples/hybrid_int_decode.tern: CPU tensor code, the GPU matrix-vector step's sparse cube dn_pairs / dn_cube_sp /
dn_cube_sp_epi, the GPU step's pair_mask) and the training forward with thresholds equal the reference with the pairs
zeroed, bit for bit; thresholds of zeros give the dense logits."""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tern import target
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern.compiler import build
from ternary.paths import ROOT, RUNS

PROG = ROOT / "examples" / "hybrid_int_gen.tern"
on_metal = target.METAL
PROMPT = [0, 5, 69, 12, 12, 40, 3, 7, 61, 2, 33, 18]
# the real checkpoint's test: TERN_SPARSE_CKPT=RUN/step_NNNNN (default this one, skipped when absent)
REAL = Path(os.environ.get("TERN_SPARSE_CKPT", RUNS / "mix-d768-l12-v3-decay100m" / "step_268556"))


def make_ckpt(run, cfgv, seed=3):
    """RUN/cfg.npy and RUN/step_00001: the integer parameters of a random float model (tests/test_hybrid_decode.py)."""
    V, D, NL, H, F = cfgv[:5]
    rng = np.random.default_rng(seed)
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    cfg = IH.Cfg(*cfgv)
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
    np.save(run / "cfg.npy", np.array(cfgv, dtype=np.int64))
    d = run / "step_00001"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", par[n].astype(np.int64))
    return d


def pair_scores(cfg, par, tok):
    """|xy| a_xy of every token and pair, per layer: (NL, T, F^2), from the dense training forward."""
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, len(tok), cfg.CQ, D0=cfg.D0)
    f = IH.Trainer(c, par).forward(np.asarray(tok, np.int64), np.zeros(len(tok), np.int64))
    return np.stack([np.abs(L["xy"]) * L["axy"][:, None] for L in f["layers"]])


def quantile_thr(cfg, par, tok, q):
    """Per-pair thresholds: the q-quantile of |xy| a_xy over the tokens (about a share q of the pairs dropped)."""
    return np.quantile(pair_scores(cfg, par, tok), q, axis=1, method="lower").astype(np.int64)


# V D NL H F KVQ B T CQ: the decoder tests' small shape (codes of 127 levels: the pair code in limbs on the GPU), and a
# wider F with 45 levels (one-pass pair code)
@pytest.fixture(scope="module", params=[[70, 32, 2, 2, 6, 1, 1, 16], [70, 32, 2, 2, 12, 4, 1, 16, 45]],
                ids=["f6", "f12_cq45"])
def model(tmp_path_factory, request):
    run = tmp_path_factory.mktemp("hsp")
    ck = make_ckpt(run, request.param)
    cfg, par = HD.load_params(str(ck))
    thr = quantile_thr(cfg, par, PROMPT, 0.5)
    np.save(run / "thr50.npy", thr)
    np.save(run / "thr0.npy", np.zeros_like(thr))
    return ck, cfg, par, thr, run


def test_reference(model):
    ck, cfg, par, thr, _ = model
    dense = HD.train_logits(cfg, par, PROMPT)
    # zeros: every pair kept, the dense logits
    assert np.array_equal(HD.train_logits(cfg, par, PROMPT, np.zeros_like(thr)), dense)
    sp = HD.train_logits(cfg, par, PROMPT, thr)
    assert not np.array_equal(sp, dense)
    # the decoder with thresholds is the training forward with them, position by position
    dec = HD.Decoder(cfg, par, rows=2, thr=thr)
    rows = np.stack([dec.step([t, t]) for t in PROMPT])
    assert np.array_equal(rows[:, 0], sp) and np.array_equal(rows[:, 1], sp)
    # about half the pairs zeroed (the quantile per pair on these tokens)
    s = pair_scores(cfg, par, PROMPT)
    kept = (s >= thr[:, None, :]).mean()
    assert 0.4 < kept < 0.7, kept


def run(cmd, env=None, t=600):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=t, cwd=ROOT, env=dict(os.environ, **(env or {})))
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def check(cmd, model, tmp_path, dev, rows, thr_file="thr50.npy", tok=PROMPT, tmax=None):
    ck, cfg, par, thr, rdir = model
    pre = tmp_path / f"{dev}_{rows}"
    extra = [f"tmax={tmax}"] if tmax else []
    out = run([*cmd, str(ck), "ids=" + ",".join(map(str, tok)), f"check={pre}", f"rows={rows}",
               f"sparse={rdir / thr_file}", *extra], env={"TERN_DEVICE": dev})
    assert f"{rows} rows (agree: true): decoder == training forward: true" in out, out
    ref = HD.train_logits(cfg, par, tok, np.load(rdir / thr_file))
    for k in ("dec", "train"):
        assert np.array_equal(np.load(f"{pre}_{k}.npy"), ref), (dev, rows, k)
    return ref


@pytest.mark.parametrize("dev,rows", [("cpu", 1), ("cpu", 3), ("gpu", 1), ("gpu", 5)])
def test_interpreter(model, tmp_path, dev, rows):
    check(["uv", "run", "python", "-m", "tern", str(PROG)], model, tmp_path, dev, rows)


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not on_metal:
        pytest.skip("needs clang and Metal on Apple Silicon")
    out = tmp_path_factory.mktemp("bin") / "hybrid_int_gen"
    build(PROG.read_text(), str(out), str(PROG))
    return out


# GPU: below 33 rows the matrix-vector step's sparse cube, 33 rows the GPU step (pair_mask + GEMM); tmax past 1024: the
# cache as words (the split attention: the GPU step at every position)
@pytest.mark.parametrize("dev,rows", [("cpu", 1), ("cpu", 2), ("gpu", 1), ("gpu", 6), ("gpu", 33)])
def test_compiled(exe, model, tmp_path, dev, rows):
    check([str(exe)], model, tmp_path, dev, rows)


@pytest.mark.parametrize("rows", [1, 33])
def test_compiled_long_cache(exe, model, tmp_path, rows):
    check([str(exe)], model, tmp_path, "gpu", rows, tmax=1100)


def test_zero_thresholds_are_dense(exe, model, tmp_path):
    ck, cfg, par, _, _ = model
    dense = HD.train_logits(cfg, par, PROMPT)
    for dev, rows in (("cpu", 1), ("gpu", 1), ("gpu", 33)):
        assert np.array_equal(check([str(exe)], model, tmp_path, dev, rows, "thr0.npy"), dense)


def decode_ref(cfg, par, tok, thr=None, scores=None):
    """The reference decoder's logits (T, V) of tok; scores: a list that gets |xy| a_xy of every layer and token."""
    dec = HD.Decoder(cfg, par, tmax=len(tok), thr=thr)
    cube = IH.cube
    if scores is not None:
        def rec(xy, axy, *a):
            scores.append(np.abs(xy[0]) * axy[0])
            return cube(xy, axy, *a)
        IH.cube = rec
    try:
        return np.stack([dec.step([t])[0] for t in tok])
    finally:
        IH.cube = cube


@pytest.mark.real_checkpoint
def test_real_checkpoint(exe, tmp_path):
    """A few tokens of the d768 L12 F80 checkpoint, thresholds the per-pair medians on them: the compiled GPU decoder
    (the matrix-vector step's sparse cube) and the GPU training forward equal the reference decoder. (~2 GB: the
    reference's int64 parameters, then the compiled program's.)"""
    if not (REAL / "0.C.npy").exists():
        pytest.skip("no checkpoint " + str(REAL))
    tok = [0, 1212, 318, 257, 1332, 286]
    cfg, par = HD.load_params(str(REAL))
    sc = []
    dense = decode_ref(cfg, par, tok, scores=sc)
    s = np.stack(sc).reshape(len(tok), cfg.NL, -1).transpose(1, 0, 2)       # (NL, T, F^2)
    thr = np.quantile(s, 0.5, axis=1, method="lower").astype(np.int64)
    ref = decode_ref(cfg, par, tok, thr)
    del par
    assert not np.array_equal(ref, dense)
    np.save(tmp_path / "thr.npy", thr)
    pre = tmp_path / "real"
    out = run([str(exe), str(REAL), "ids=" + ",".join(map(str, tok)), f"check={pre}", f"sparse={tmp_path / 'thr.npy'}"],
              env={"TERN_DEVICE": "gpu"})
    assert "decoder == training forward: true" in out, out
    for k in ("dec", "train"):
        assert np.array_equal(np.load(f"{pre}_{k}.npy"), ref), k


def test_modelbench_sparse(tmp_path):
    """examples/modelbench_hybrid.tern --sparse: the losses are the reference's with the pairs zeroed, the decoder
    agrees with score bit for bit; compiled CPU == GPU."""
    if not on_metal:
        pytest.skip("needs clang and Metal on Apple Silicon")
    from test_modelbench import records
    from test_modelbench_hybrid import PROG as MB, make_ckpt as mb_ckpt, nll_rows, tern as mb_tern
    ck = mb_ckpt(tmp_path / "run")
    cfg, par = HD.load_params(str(ck))
    data = np.random.default_rng(2).integers(0, 70, (2, 21))
    thr = quantile_thr(cfg, par, data[0], 0.6)
    np.save(tmp_path / "thr.npy", thr)
    np.save(tmp_path / "d.npy", data)
    exe = tmp_path / "bench"
    build(MB.read_text(), str(exe), str(MB))
    args = [ck, "--data", tmp_path / "d.npy", "--tokenizer", "none", "--seqs", 2, "--len", 20, "--reps", 1,
            "--only", "lm,consistency", "--sparse", tmp_path / "thr.npy"]
    recs = []
    for dev in ("cpu", "gpu"):
        mb_tern(*args, "--out", tmp_path / f"{dev}.jsonl", binary=exe, dev=dev)
        (r,) = records(tmp_path / f"{dev}.jsonl")
        recs.append(r)
    want = [nll_rows(HD.train_logits(cfg, par, row[:-1], thr), row[1:]) for row in data]
    dense = [nll_rows(HD.train_logits(cfg, par, row[:-1]), row[1:]) for row in data]
    assert not np.allclose(want, dense, rtol=1e-9)
    for r in recs:
        assert np.allclose(r["series"]["lm.nll"], want, rtol=1e-9)
        assert r["metrics"]["consistency.decoder_max_abs_diff"] == 0.0 and "sparse pairs" in r["model"]
    assert recs[0]["metrics"] == recs[1]["metrics"]


def test_chat_backend_sparse(exe, model):
    from chat.engine import HybridBackend, HybridRefBackend
    from chat.sampling import Params
    ck, _, _, _, rdir = model
    p = Params(max_new=8, temp=4.0, top_k=10, seed=5, stop=())
    toks = lambda b: [e["id"] for e in b.generate(PROMPT[:6], p) if e["type"] == "token"]  # noqa: E731
    thr = str(rdir / "thr50.npy")
    ref = toks(HybridRefBackend(ck, sparse=thr))
    assert ref and toks(HybridBackend(ck, compiled=True, binary=exe, sparse=thr)) == ref
