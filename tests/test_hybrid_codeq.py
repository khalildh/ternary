"""Codes of fewer levels (cfg.npy's 9th entry CQ, `codeq=`; default 127): with CQ <= 45 the pair code |c8x c8y| <= 2025
is exact in half precision and the GPU's cube products (forward and dC) read it in one pass instead of two int8 limbs.
The integers are the spec's (tern/intref_hybrid.py with CQ) on every path: reference == interpreter (tensor code, the
gpu kernels' simulation with its race / exact-sum checks) == compiled CPU == GPU; the GEMM with the one-pass operand;
the decoder (both GPU cube paths); the default (no 9th entry) is unchanged (tests/test_hybrid_int.py)."""

import sys

import numpy as np
import pytest

from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern.compiler import build

from test_hybrid_int import PROG, ROOT, SMALL, check_state, lines_of, make_dir, needs_metal, on_metal, reference, run

GEN = ROOT / "examples" / "hybrid_int_gen.tern"
GEMM1 = ROOT / "tests" / "hybrid_int_gemm1_check.tern"
GEMM1_OUT = "onepass true\nbound true\nstride true\nsplit true\n"


def make_cq(d, cfg=SMALL, cq=45, **kw):
    make_dir(d, cfg=cfg, **kw)
    np.save(d / "cfg.npy", np.array(list(cfg) + [cq], dtype=np.int64))
    return d


def test_spec_levels(tmp_path):
    """The codes take the levels -CQ..CQ (and reach CQ), the unit scales by 127 / CQ, the losses differ from CQ 127;
    cfg.npy keeps 8 entries for CQ 127."""
    d = make_cq(tmp_path / "m")
    cfg = IH.Cfg.load(d)
    assert cfg.CQ == 45 and list(cfg.vec()) == SMALL + [45] and len(IH.Cfg(*SMALL).vec()) == 8
    tr = IH.Trainer(cfg, IH.from_float(cfg, np.load(d / "params.npy")))
    f = tr.forward(np.load(d / "tok.npy")[0], np.load(d / "tgt.npy")[0])
    c8 = f["layers"][0]["c8"]
    assert np.abs(c8).max() == 45 and np.abs(f["layers"][0]["xy"]).max() <= 2025
    d1 = make_dir(tmp_path / "d", seed=0)
    assert reference(d, 1, 10, 2)[0] != reference(d1, 1, 10, 2)[0]


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_interpreter(tmp_path, device):
    """The tensor code and the gpu kernels' simulation (pair1, the one-pass GEMMs with their 64-term flushes)."""
    d = make_cq(tmp_path / "m", seed=7)
    lines, state = reference(d, 2, 10, 2)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "2", "10", "2"], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


def test_gemm_simulated():
    env = {"TERN_DEVICE": "gpu", "TERN_PATH": str(ROOT / "examples")}
    assert run([sys.executable, "-m", "tern", str(GEMM1)], env) == GEMM1_OUT


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not on_metal:
        pytest.skip("needs clang and Metal on Apple Silicon")
    p = tmp_path_factory.mktemp("bin") / "hybrid_int_train"
    build(PROG.read_text(), p, PROG)
    return p


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_compiled(tmp_path, exe, device):
    d = make_cq(tmp_path / "m", seed=8)
    lines, state = reference(d, 3, 10, 2)
    out = run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), "steps", str(d), "3", "10", "2"], {"TERN_DEVICE": device})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
def test_full_size_step(tmp_path, exe):
    """One step at d192 (F 40: K = 1600 per output, 2048 tokens in the dC GEMM's K splits) on the GPU."""
    d = make_cq(tmp_path / "m", cfg=[8192, 192, 4, 4, 40, 4, 8, 256], batches=1, seed=3)
    lines, state = reference(d, 1, 10, 2)
    out = run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), "steps", str(d), "1", "10", "2"], {"TERN_DEVICE": "gpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
def test_train_option(tmp_path, exe):
    """train codeq=45 writes the 9-entry cfg.npy (and without it the 8-entry one)."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(4)
    rng.integers(0, 70, 4000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 1000).astype(np.uint16).tofile(data / "valid.bin")
    opts = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32", "tokens=128",
            "eval_tokens=64", f"data={data}"]
    cmd = ["perl", "-e", "alarm 300; exec @ARGV", str(exe), "train"]
    run(cmd + [str(tmp_path / "a"), "codeq=45"] + opts, {"TERN_DEVICE": "gpu"})
    run(cmd + [str(tmp_path / "b")] + opts, {"TERN_DEVICE": "gpu"})
    assert list(np.load(tmp_path / "a" / "cfg.npy")) == [70, 32, 2, 2, 6, 4, 2, 32, 45]
    assert list(np.load(tmp_path / "b" / "cfg.npy")) == [70, 32, 2, 2, 6, 4, 2, 32]


@needs_metal
def test_gemm_compiled(tmp_path):
    import os
    env = {"TERN_DEVICE": "gpu", "TERN_PATH": str(ROOT / "examples")}
    p = tmp_path / "gemm1"
    old = os.environ.get("TERN_PATH")
    os.environ["TERN_PATH"] = env["TERN_PATH"]
    try:
        build(GEMM1.read_text(), p, GEMM1)
    finally:
        if old is None:
            del os.environ["TERN_PATH"]
        else:
            os.environ["TERN_PATH"] = old
    assert run([str(p)], env) == GEMM1_OUT


# ---------------------------------------------------------------- decoding

PROMPT = [0, 5, 69, 12, 12, 40, 3, 7, 61, 2, 33, 18]


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    """A checkpoint (RUN/cfg.npy with CQ 45, RUN/step_00001) of a random float model's integer parameters."""
    run_ = tmp_path_factory.mktemp("hybcq")
    cfgv = [70, 32, 2, 2, 6, 4, 1, 16, 45]
    rng = np.random.default_rng(3)
    V, D, NL, H, F = cfgv[:5]
    parts = [rng.normal(0, 0.3, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.15, 3 * D * D), rng.normal(0, 0.05, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.05, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    cfg = IH.Cfg(*cfgv)
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
    np.save(run_ / "cfg.npy", np.array(cfgv, dtype=np.int64))
    d = run_ / "step_00001"
    d.mkdir()
    for n, _, _ in IH.mat_names(cfg):
        np.save(d / f"{n}.npy", np.ascontiguousarray(par[n], dtype=np.int16))
        np.save(d / f"{n}.e.npy", par[n + ".e"].astype(np.int64))
    for n in IH.gain_names(cfg):
        np.save(d / f"{n}.npy", par[n].astype(np.int64))
    return d


@pytest.fixture(scope="module")
def gen(tmp_path_factory):
    if not on_metal:
        pytest.skip("needs clang and Metal on Apple Silicon")
    out = tmp_path_factory.mktemp("bin") / "hybrid_int_gen"
    build(GEN.read_text(), str(out), str(GEN))
    return out


def dec_check(cmd, ckpt, tmp_path, dev, tag, rows):
    pre = tmp_path / tag
    out = run([*cmd, str(ckpt), "ids=" + ",".join(map(str, PROMPT)), f"check={pre}", f"rows={rows}"],
              env={"TERN_DEVICE": dev})
    assert f"{rows} rows (agree: true): decoder == training forward: true" in out, out
    cfg, par = HD.load_params(str(ckpt))
    assert cfg.CQ == 45
    ref = HD.train_logits(cfg, par, PROMPT)
    dec = HD.Decoder(cfg, par, rows=1)
    assert np.array_equal(np.stack([dec.step([t])[0] for t in PROMPT]), ref)
    for k in ("dec", "train"):
        assert np.array_equal(np.load(f"{pre}_{k}.npy"), ref), (tag, k)


@pytest.mark.parametrize("dev", ["cpu", "gpu"])
def test_decode_interpreter(ckpt, tmp_path, dev):
    dec_check([sys.executable, "-m", "tern", str(GEN)], ckpt, tmp_path, dev, f"interp_{dev}", 1)


@needs_metal
@pytest.mark.parametrize("dev,rows", [("cpu", 1), ("gpu", 1), ("gpu", 17)])
def test_decode_compiled(gen, ckpt, tmp_path, dev, rows):
    dec_check([str(gen)], ckpt, tmp_path, dev, f"comp_{dev}", rows)


# ---------------------------------------------------------------- the d768 width

WIDE = [200, 768, 1, 8, 80, 4, 1, 32]   # D 768, F 80: the one-pass pair code's 6400 columns


def test_wide_simulated(tmp_path):
    d = make_cq(tmp_path / "m", cfg=WIDE, batches=1, seed=12)
    lines, state = reference(d, 1, 10, 2)
    out = run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "1", "10", "2"], {"TERN_DEVICE": "gpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_metal
def test_wide_compiled(tmp_path, exe):
    d = make_cq(tmp_path / "m", cfg=WIDE[:6] + [2, 64], batches=2, seed=13)
    lines, state = reference(d, 2, 10, 2)
    out = run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), "steps", str(d), "2", "10", "2"], {"TERN_DEVICE": "gpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


def test_bounds():
    """codeq 45 is admitted at d768 (the 1024-token config) and refused at d1024 (the cube's row factor needs 46)."""
    IH.Cfg(32768, 768, 12, 8, 80, 4, 4, 1024, 45)
    IH.Cfg(32768, 1024, 12, 8, 90, 4, 16, 1024, 46)
    with pytest.raises(AssertionError):
        IH.Cfg(32768, 1024, 12, 8, 90, 4, 16, 1024, 45)
