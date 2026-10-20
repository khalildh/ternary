"""A trit-E checkpoint (the tied embedding / head E's int8 values all in -1..1, as a trit-E fine-tune saves it) in the
GPU decoder: the matrix-vector step runs E as packed trits (examples/hybrid_int_decode.tern new_opts etrit; kernels
dn_pack_t, dn_lin_t, embed_t in examples/hybrid_int_kernels.tern), the same integers as the int8 path and the
reference tern/intref_hybrid_decode.py: logits (check=, dump=), sampled tokens; a non-trit E stays on the int8 path."""

import os
import subprocess

import numpy as np
import pytest

from tern import target
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern.compiler import build
from ternary.paths import ROOT

PROG = ROOT / "examples" / "hybrid_int_gen.tern"
CFG = [70, 32, 2, 2, 6, 1, 1, 16]   # V D NL H F KVQ B T
PROMPT = [0, 5, 69, 12, 12, 40, 3, 7, 61, 2, 33, 18]
TOKS = [(i * 37 + 11) % 70 for i in range(30)]


def save_ckpt(run, trit_e):
    cfg = IH.Cfg(*CFG)
    rng = np.random.default_rng(5)
    V, D, NL, H, F = CFG[:5]
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
    if trit_e:
        par["E"] = rng.choice([-1, 0, 0, 1], size=(V, D)).astype(np.int64) << 8
        par["E.e"] = np.asarray(par["E.e"], dtype=np.int64) * 64
    np.save(run / "cfg.npy", np.array(CFG, dtype=np.int64))
    d = run / "step_00001"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", np.asarray(par[n + ".e"]).astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", np.asarray(par[n]).astype(np.int64))
    return d


@pytest.fixture(scope="module")
def tck(tmp_path_factory):
    return save_ckpt(tmp_path_factory.mktemp("hybt"), True)


@pytest.fixture(scope="module")
def ick(tmp_path_factory):
    return save_ckpt(tmp_path_factory.mktemp("hyb8"), False)


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not target.METAL:
        pytest.skip("needs clang and Metal on Apple Silicon")
    out = tmp_path_factory.mktemp("bin") / "hybrid_int_gen"
    build(PROG.read_text(), str(out), str(PROG))
    return out


def run(cmd, t=600):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=t, cwd=ROOT,
                       env=dict(os.environ, TERN_DEVICE="gpu"))
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


INTERP = ["uv", "run", "python", "-m", "tern", str(PROG)]


def test_reference(tck):
    cfg, par = HD.load_params(str(tck))
    assert set(np.unique(par["E"] >> 8)) == {-1, 0, 1} and np.all(par["E"] % 256 == 0)
    assert len(np.unique(HD.train_logits(cfg, par, PROMPT))) > 100       # not degenerate


def check(cmd, ck, tmp_path, rows, extra=()):
    """The prompt's logits step by step (check=) == the training forward (the reference's), bit for bit."""
    pre = tmp_path / "c"
    out = run([*cmd, str(ck), "ids=" + ",".join(map(str, PROMPT)), f"check={pre}", f"rows={rows}", *extra])
    assert f"{rows} rows (agree: true): decoder == training forward: true" in out, out
    cfg, par = HD.load_params(str(ck))
    assert np.array_equal(np.load(f"{pre}_dec.npy"), HD.train_logits(cfg, par, PROMPT))


# 1 row (dn_lin_t's register path), 3 and 6 rows (groups of 4 rows), 33 (the GPU step: the int8 GEMM, unaffected)
@pytest.mark.parametrize("rows", [1, 3, 6, 33])
def test_compiled(exe, tck, tmp_path, rows):
    check([str(exe)], tck, tmp_path, rows)


# the kernels in the interpreter's simulation (races, divergence)
@pytest.mark.parametrize("rows", [1, 5])
def test_interpreter(tck, tmp_path, rows):
    check(INTERP, tck, tmp_path, rows, ["etrit=1"])


def gen(exe, ck, rows, extra=()):
    return run([str(exe), str(ck), "ids=" + ",".join(map(str, PROMPT)), "n=40", "temp=0.9", "topk=0", "stop=-1",
                f"rows={rows}", "prefill=5", *extra])


def body(out):
    return [ln for ln in out.splitlines() if ln.startswith("[")]


# sampled tokens (the batched prefill, then sampled steps on the GPU): packed == int8 (etrit=0); the last logits after
# a batched prefill (dump=) packed == int8 == the reference decoder's
@pytest.mark.parametrize("rows", [1, 4])
def test_tokens_and_prefill(exe, tck, tmp_path, rows):
    packed, int8 = gen(exe, tck, rows), gen(exe, tck, rows, ["etrit=0"])
    assert "E packed trits" in packed and "E int8" in int8, (packed, int8)
    assert body(packed) == body(int8) and len(body(packed)) == rows
    for et in ("1", "0"):
        run([str(exe), str(tck), "ids=" + ",".join(map(str, TOKS)), "tmax=64", f"rows={rows}", f"etrit={et}",
             f"dump={tmp_path / et}", "prefill=8"])
    cfg, par = HD.load_params(str(tck))
    dec = HD.Decoder(cfg, par, rows=rows, tmax=64)
    last = [dec.step([t] * rows) for t in TOKS][-1]
    assert np.array_equal(np.load(tmp_path / "1_last.npy"), last)
    assert np.array_equal(np.load(tmp_path / "0_last.npy"), last)


def test_not_trits(exe, ick):
    assert "E int8" in gen(exe, ick, 1)
    r = subprocess.run([str(exe), str(ick), "ids=0,5", "n=2", "etrit=1"], capture_output=True, text=True, cwd=ROOT,
                       env=dict(os.environ, TERN_DEVICE="gpu"), timeout=120)
    assert r.returncode != 0 and "not all trits" in r.stdout + r.stderr
