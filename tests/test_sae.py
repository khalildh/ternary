"""Sparse autoencoders on the integer hybrid LM (docs/sae.md): the activation dump (examples/hybrid_int_train.tern
`acts`: reference == interpreter (tensor code, the gpu kernels' simulation) == compiled CPU == GPU on a toy model),
the spliced loss (`splice`: an exact dump injected back gives the model's own loss bit for bit), the SAE variants
(sae/model.py: TopK and ternary codes recover synthetic sparse data; codes are exactly k-sparse ternary), the
feature report and the triadic code export."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from sae import acts as A
from test_hybrid_int import PROG, ROOT, make_dir, needs_metal, on_metal, run

TOY = [70, 32, 3, 2, 6, 4, 2, 20]   # V D NL H F KVQ B T


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """A toy checkpoint (one training step from random parameters: d/tern, cfg d/cfg.npy) and a token file."""
    d = tmp_path_factory.mktemp("toy")
    make_dir(d, cfg=TOY, batches=1)
    run([sys.executable, "-m", "tern", str(PROG), "steps", str(d), "1", "10", "2"], {"TERN_DEVICE": "cpu"})
    np.random.default_rng(0).integers(0, TOY[0], 1000).astype(np.uint16).tofile(d / "toks.bin")
    return d


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not on_metal:
        pytest.skip("needs clang and Metal on Apple Silicon")
    from tern.compiler import build
    p = tmp_path_factory.mktemp("bin") / "hybrid_int_train"
    build(PROG.read_text(), p, PROG)
    return p


def acts(cmd, toy, out, device, **kw):
    opts = dict(dict(layer=1, tokens=150, shard_windows=3, bin=toy / "toks.bin", out=out), **kw)
    return run(cmd + ["acts", str(toy / "tern")] + [f"{k}={v}" for k, v in opts.items()], {"TERN_DEVICE": device})


def check_dump(toy, out, layer=1, site="resid", skip=0, tokens=150):
    dm = A.Dump(out)
    assert dm.site == site and dm.layer == layer and dm.skip == skip
    x, u, tok, off = A.reference(toy / "tern", toy / "toks.bin", layer, tokens, site=site, skip=skip)
    assert dm.rows == len(x) and dm.n_shards == -(-dm.windows // 3)
    got = np.concatenate([np.asarray(dm.raw(i)[0]) for i in range(dm.n_shards)]).astype(np.int64)
    units = [dm.raw(i)[1] for i in range(dm.n_shards)]
    if dm.fmt == "i16s":
        q, s = A.i16s(x)
        assert np.array_equal(got, q) and np.array_equal(np.concatenate(units), s)
        real = np.concatenate([dm.real(i) for i in range(dm.n_shards)])
        assert np.abs(real - x / 65536.0).max() <= np.abs(x / 65536.0).max(axis=1).max() * 2.0**-14
    elif dm.fmt == "int8":
        assert np.array_equal(got, x) and np.array_equal(np.concatenate(units), u)
    else:
        assert np.array_equal(got, x)
    assert np.array_equal(np.concatenate([dm.tok(i) for i in range(dm.n_shards)]), tok)
    assert np.array_equal(np.concatenate([dm.off(i) for i in range(dm.n_shards)]), off)
    assert (np.concatenate([dm.pos(i) for i in range(dm.n_shards)]) >= skip).all()
    meta = json.loads((out / "meta.json").read_text())
    assert meta["cfg"] == TOY and meta["rows"] == len(x)


VARIANTS = [dict(site="resid", fmt="i16s", layer=1), dict(site="mid", fmt="i16s", layer=0, skip=3),
            dict(site="ffn_in", layer=2), dict(site="resid", fmt="int32", layer=2)]


@pytest.mark.parametrize("v", VARIANTS, ids=lambda v: "-".join(str(x) for x in v.values()))
def test_acts_interpreter_cpu(toy, tmp_path, v):
    """The tensor code: every site and format == the reference (the int16 rows' real values within 2^-14 of the row max)."""
    acts([sys.executable, "-m", "tern", str(PROG)], toy, tmp_path / "a", "cpu", **v)
    check_dump(toy, tmp_path / "a", layer=v["layer"], site=v["site"], skip=v.get("skip", 0))


def test_acts_interpreter_gpu_kernels(toy, tmp_path):
    """The gpu kernels' simulation (TERN_DEVICE=gpu in the interpreter)."""
    acts([sys.executable, "-m", "tern", str(PROG)], toy, tmp_path / "a", "gpu", tokens=60, layer=1)
    check_dump(toy, tmp_path / "a", tokens=60)


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_acts_compiled(toy, tmp_path, exe, device):
    for i, v in enumerate(VARIANTS):
        acts([str(exe)], toy, tmp_path / f"a{i}", device, **v)
        check_dump(toy, tmp_path / f"a{i}", layer=v["layer"], site=v["site"], skip=v.get("skip", 0))


def splice(cmd, toy, inp, device, **kw):
    opts = dict({"in": inp, "bin": toy / "toks.bin"}, **kw)
    out = run(cmd + ["splice", str(toy / "tern")] + [f"{k}={v}" for k, v in opts.items()], {"TERN_DEVICE": device})
    return {ln.split()[0]: ln.split() for ln in out.splitlines() if ln.startswith(("splice ", "clean "))}


def ref_loss(toy, windows):
    """The reference's loss sum (Q16) over the first windows of toks.bin (each window's next tokens as targets)."""
    from tern import intref_hybrid as H
    from tern import intref_hybrid_decode as HD
    cfg = H.Cfg.load(toy)
    _, par = HD.load_params(toy / "tern", cfg)
    tr = H.Trainer(H.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, cfg.T, cfg.CQ), par)
    data = np.fromfile(toy / "toks.bin", np.uint16).astype(np.int64)
    T = cfg.T
    return sum(int(tr.forward(data[w * T:w * T + T], data[w * T + 1:w * T + T + 1])["loss"].sum()) for w in range(windows))


def splice_checks(cmd, toy, tmp_path, device):
    for layer in (0, 2):                    # (layer 2 = NL - 1: only the final norm and the head after it)
        d = tmp_path / f"x{layer}"
        acts(cmd, toy, d, device, layer=layer, fmt="int32", tokens=100)      # 5 windows: a partial last batch
        r = splice(cmd, toy, d, device, clean=1, losses=tmp_path / "l.npy")
        want = ref_loss(toy, 5)
        assert int(r["splice"][-1]) == want and int(r["clean"][-1]) == want
        assert np.load(tmp_path / "l.npy").sum() == want and len(np.load(tmp_path / "l.npy")) == 100
    # an altered residual changes the loss; the compact (i16s) dump nearly keeps it
    dm = A.Dump(tmp_path / "x0")
    A.write_like(dm, tmp_path / "zero", [np.zeros_like(dm.q16(i)) for i in range(dm.n_shards)])
    z = splice(cmd, toy, tmp_path / "zero", device)
    assert int(z["splice"][-1]) != want
    acts(cmd, toy, tmp_path / "c", device, layer=0, tokens=100)
    c = splice(cmd, toy, tmp_path / "c", device)
    assert abs(float(c["splice"][-3]) - want / 65536 / 100) < 0.01


def test_splice_interpreter(toy, tmp_path):
    """An exact dump spliced back == the model's loss (the reference's, bit for bit), at layer 0 and the last layer."""
    splice_checks([sys.executable, "-m", "tern", str(PROG)], toy, tmp_path, "cpu")


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_splice_compiled(toy, tmp_path, exe, device):
    splice_checks([str(exe)], toy, tmp_path, device)
