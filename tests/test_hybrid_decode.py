"""Incremental decoding of the integer hybrid (examples/hybrid_int_decode.tern, hybrid_int_gen.tern) against its spec
tern/intref_hybrid_decode.py on small shapes: the decoder's logits (one token at a time, ternary K / V cache) equal the
training forward's logits position by position, bit for bit, in the reference, the interpreter (tensor code, and the
simulation of the gpu kernels), and compiled on the CPU and the GPU; the integer sampler draws the same tokens; the
chat backends of a hybrid checkpoint agree."""

import os
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern.compiler import build

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "hybrid_int_gen.tern"
on_metal = platform.machine() == "arm64" and platform.system() == "Darwin" and shutil.which("clang")
SMALL = [70, 32, 2, 2, 6, 1, 1, 16]   # V D NL H F KVQ B T
PROMPT = [0, 5, 69, 12, 12, 40, 3, 7, 61, 2, 33, 18]


@pytest.fixture(scope="module", params=[(1, 70, 127), (4, 70, 127), (4, 9000, 45)], ids=["kvq1", "kvq4", "cq45_v9000"])
def ckpt(tmp_path_factory, request):
    """RUN/cfg.npy and RUN/step_00001 with the integer parameters of a random float model (as the trainer saves);
    K / V ternary (KVQ 1) or two-trit (KVQ 4: levels -4..4); the third: codes of 45 levels (codeq, cfg.npy's 9th
    entry) and a vocabulary past 8192."""
    run = tmp_path_factory.mktemp("hyb")
    kvq, V, cq = request.param
    cfgv = [V] + SMALL[1:5] + [kvq] + SMALL[6:] + ([cq] if cq != 127 else [])
    _, D, NL, H, F = cfgv[:5]
    T = cfgv[7]
    rng = np.random.default_rng(3)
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


def run(cmd, env=None, t=600):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=t, cwd=ROOT, env=dict(os.environ, **(env or {})))
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not on_metal:
        pytest.skip("needs clang and Metal on Apple Silicon")
    out = tmp_path_factory.mktemp("bin") / "hybrid_int_gen"
    build(PROG.read_text(), str(out), str(PROG))
    return out


def test_reference_decoder_is_the_training_forward(ckpt):
    cfg, par = HD.load_params(str(ckpt))
    full = HD.train_logits(cfg, par, PROMPT)
    dec = HD.Decoder(cfg, par, rows=2)
    rows = np.stack([dec.step([t, t]) for t in PROMPT])          # (T, rows, V)
    assert np.array_equal(rows[:, 0], full) and np.array_equal(rows[:, 1], full)
    assert len(np.unique(full)) > 100                           # not degenerate
    # the cache really holds levels -L..L (L = 1: trits) and one scale per head vector
    L = cfg.KVQ
    assert set(np.unique(dec.KT)) <= set(range(-L, L + 1)) and np.abs(dec.KT).max() == L and dec.KS.max() > 0


def check(cmd, ckpt, tmp_path, dev, tag, rows=1):
    pre = tmp_path / tag
    out = run([*cmd, str(ckpt), "ids=" + ",".join(map(str, PROMPT)), f"check={pre}", f"rows={rows}"],
              env={"TERN_DEVICE": dev})
    assert f"{rows} rows (agree: true): decoder == training forward: true" in out, out
    cfg, par = HD.load_params(str(ckpt))
    ref = HD.train_logits(cfg, par, PROMPT)
    for k in ("dec", "train"):
        assert np.array_equal(np.load(f"{pre}_{k}.npy"), ref), (tag, k)


# GPU below 33 rows: the matrix-vector step (dn_* kernels; 1 row, or groups of 4 rows: 6 = 4 + 2)
@pytest.mark.parametrize("dev,rows", [("cpu", 1), ("cpu", 3), ("gpu", 1), ("gpu", 3), ("gpu", 6)])
def test_interpreter(ckpt, tmp_path, dev, rows):
    check(["uv", "run", "python", "-m", "tern", str(PROG)], ckpt, tmp_path, dev, f"interp_{dev}", rows)


# 33 rows: the trainer's kernels (matrix-unit GEMMs); below, the matrix-vector step
@pytest.mark.parametrize("dev,rows", [("cpu", 1), ("gpu", 1), ("gpu", 5), ("gpu", 6), ("gpu", 9), ("gpu", 17), ("gpu", 33)])
def test_compiled(exe, ckpt, tmp_path, dev, rows):
    check([str(exe)], ckpt, tmp_path, dev, f"comp_{dev}", rows)


# a prompt past 256 positions (RoPE beyond the window T): the GPU attention's threads take several cached positions
# each; the decoder's logits == the training forward's. Interpreted 270 positions (tmax 300), compiled 1000 (tmax
# 1024, the matrix-vector step's limit)
@pytest.mark.parametrize("how", ["interp", "compiled"])
def test_long_context(ckpt, tmp_path, request, how):
    if how == "interp" and request.node.callspec.id != "kvq4-interp":
        pytest.skip("interpreted on the kvq4 checkpoint only (~45 s)")
    n, tmax = (270, 300) if how == "interp" else (1000, 1024)
    toks = [(i * 37 + 11) % 70 for i in range(n)]
    cmd = ["uv", "run", "python", "-m", "tern", str(PROG)] if how == "interp" else [str(request.getfixturevalue("exe"))]
    pre = tmp_path / "long"
    out = run([*cmd, str(ckpt), "ids=" + ",".join(map(str, toks)), f"tmax={tmax}", f"check={pre}", "rows=1"],
              env={"TERN_DEVICE": "gpu"})
    assert "decoder == training forward: true" in out, out
    cfg, par = HD.load_params(str(ckpt))
    assert np.array_equal(np.load(f"{pre}_dec.npy"), HD.train_logits(cfg, par, toks))


KCHECK = ROOT / "tests" / "hybrid_decode_kernels_check.tern"
KCHECK_OUT = "lin true true true\ncube true true true true\nsample 80 true\nsample32k true\n"
KENV = {"TERN_DEVICE": "gpu", "TERN_PATH": str(ROOT / "examples")}


# the decoder's kernels on shapes the small models don't reach (long rows, a large F), the GPU sampler on ties
def test_decode_kernels_simulated():
    assert run(["uv", "run", "python", "-m", "tern", str(KCHECK)], KENV) == KCHECK_OUT


def test_decode_kernels_compiled(tmp_path):
    if not on_metal:
        pytest.skip("needs clang and Metal on Apple Silicon")
    exe = tmp_path / "kcheck"
    run(["uv", "run", "python", "-m", "tern.compiler", str(KCHECK), "-o", str(exe)], KENV)
    assert run([str(exe)], KENV) == KCHECK_OUT


def ref_tokens(ckpt, n, temp, top_k, seed, rows):
    cfg, par = HD.load_params(str(ckpt))
    return HD.generate(HD.Decoder(cfg, par, rows=rows), [PROMPT[:4]] * rows, n, temp, top_k, seed)


def streamed(cmd, ckpt, dev, n, temp, top_k, seed, rows):
    out = run([*cmd, str(ckpt), "ids=" + ",".join(map(str, PROMPT[:4])), f"n={n}", f"temp={temp}", f"topk={top_k}",
               f"seed={seed}", f"rows={rows}", "stream=1", "stop=-1"], env={"TERN_DEVICE": dev})
    return [int(ln.split()[1]) for ln in out.splitlines() if ln.startswith("t ")]


def test_sampler(ckpt, exe):
    # 12 new tokens fill the context (4 + 12 = T): the last one is drawn from the last position's logits
    tq = HD.q16("4.0")
    assert tq == 262144 and HD.q16("1.5") == 98304 and HD.q16("0.8") == 52429 and HD.q16(".05") == 3277
    ref = ref_tokens(ckpt, 12, tq, 5, 11, 3)
    assert len(set(ref[0])) > 3 and ref[0] != ref[1]
    greedy = ref_tokens(ckpt, 12, 0, 0, 0, 1)
    assert greedy[0] == ref_tokens(ckpt, 12, 0, 7, 99, 1)[0]
    for dev in ("cpu", "gpu"):             # gpu: the sampler on the GPU (dn_sample), several steps per batch
        assert streamed([str(exe)], ckpt, dev, 12, "4.0", 5, 11, 3) == ref[0], dev
        assert streamed([str(exe)], ckpt, dev, 12, "0", 0, 0, 1) == greedy[0], dev
    interp = ["uv", "run", "python", "-m", "tern", str(PROG)]
    assert streamed(interp, ckpt, "cpu", 12, "4.0", 5, 11, 3) == ref[0]
    assert streamed(interp, ckpt, "gpu", 12, "4.0", 5, 11, 3) == ref[0]


def test_chat_backends(ckpt, exe):
    from chat.engine import HybridBackend, HybridRefBackend, open_backend
    from chat.sampling import Params
    assert isinstance(open_backend("ref", ckpt), HybridRefBackend)
    p = Params(max_new=8, temp=4.0, top_k=10, seed=5, stop=())
    toks = lambda b: [e["id"] for e in b.generate(PROMPT[:6], p) if e["type"] == "token"]  # noqa: E731
    ref = toks(HybridRefBackend(ckpt))
    assert ref and toks(HybridBackend(ckpt, compiled=True, binary=exe)) == ref


def test_inspector_trace(ckpt):
    """The chat inspector's trace of a hybrid checkpoint (the training forward with its tape) has the decoder's
    logits, position by position, and its architecture lists every matrix."""
    from chat import inspector as I
    from chat.engine import HybridRefBackend
    b = HybridRefBackend(ckpt)
    tr = I.trace(b, PROMPT)
    dec = HD.Decoder(b.cfg, b.par)
    want = np.stack([dec.step([t])[0] for t in PROMPT])
    assert np.array_equal(np.rint(tr.logits * 65536).astype(np.int64), want)
    assert np.array_equal(tr.lens[-1], tr.logits)
    assert all(np.allclose(a.sum(-1), 1, atol=1e-3) for a in tr.attn)
    arch = I.architecture(b)
    names = {t["name"] for L in arch["layers"] for blk in L["blocks"] for t in blk["tensors"]}
    assert {n for n, _, _ in IH.mat_names(b.cfg) if n != "E"} <= names
