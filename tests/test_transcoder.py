"""Transcoders on the integer hybrid LM (docs/transcoder.md): the FFN dump (examples/hybrid_int_train.tern `acts
site=ffn_out`: the FFN's contribution X[L+1] - XM[L] with its input rows and XM[L], reference == interpreter (tensor
code, the gpu kernels' simulation) == compiled CPU == GPU on a toy model), the FFN splice (mid + the true FFN output
injected as the residual gives the model's own loss bit for bit; `acts in=` chains replaced layers exactly), and the
transcoders of sae/transcoder.py (a planted sparse bilinear map recovered from synthetic data; the dense one
initialized from the checkpoint reproduces the FFN)."""

import sys

import numpy as np
import pytest

from sae import acts as A
from test_hybrid_int import PROG, needs_metal
from test_sae import acts, exe, ref_loss, splice, toy  # noqa: F401  (fixtures)

INTERP = [sys.executable, "-m", "tern", str(PROG)]


def cat(dm, f):
    return np.concatenate([np.asarray(f(i)) for i in range(dm.n_shards)])


def check_ffn_dump(toy, out, layer, tokens=150):
    dm = A.Dump(out)
    assert dm.site == "ffn_out" and dm.layer == layer
    ex = {}
    x, _, tok, off = A.reference(toy / "tern", toy / "toks.bin", layer, tokens, site="ffn_out", extra=ex)
    got = cat(dm, lambda i: dm.raw(i)[0]).astype(np.int64)
    if dm.fmt == "i16s":
        q, s = A.i16s(x)
        assert np.array_equal(got, q) and np.array_equal(cat(dm, lambda i: dm.raw(i)[1]), s)
    else:
        assert np.array_equal(got, x)
        assert np.array_equal(cat(dm, dm.mid), ex["mid"])
        # mid + ffn_out is the residual after the block (the model's satc add)
        r, _, _, _ = A.reference(toy / "tern", toy / "toks.bin", layer, tokens, site="resid")
        assert np.array_equal(A.resid_rows(ex["mid"], x), r)
    assert np.array_equal(cat(dm, lambda i: dm.inp_raw(i)[0]).astype(np.int64), ex["in"])
    assert np.array_equal(cat(dm, lambda i: dm.inp_raw(i)[1]), ex["ina"])
    assert np.array_equal(cat(dm, dm.tok), tok) and np.array_equal(cat(dm, dm.off), off)
    np.testing.assert_allclose(cat(dm, dm.inp), ex["in"] * (ex["ina"][:, None] / 2.0**24), rtol=1e-6)


FFN_VARIANTS = [dict(layer=1, fmt="i16s"), dict(layer=2, fmt="int32")]


@pytest.mark.parametrize("v", FFN_VARIANTS, ids=lambda v: f"l{v['layer']}-{v['fmt']}")
def test_ffn_dump_interpreter_cpu(toy, tmp_path, v):
    acts(INTERP, toy, tmp_path / "a", "cpu", site="ffn_out", **v)
    check_ffn_dump(toy, tmp_path / "a", v["layer"])


def test_ffn_dump_interpreter_gpu_kernels(toy, tmp_path):
    acts(INTERP, toy, tmp_path / "a", "gpu", site="ffn_out", fmt="int32", layer=1, tokens=60)
    check_ffn_dump(toy, tmp_path / "a", 1, tokens=60)


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_ffn_dump_compiled(toy, tmp_path, exe, device):  # noqa: F811
    for i, v in enumerate(FFN_VARIANTS):
        acts([str(exe)], toy, tmp_path / f"a{i}", device, site="ffn_out", **v)
        check_ffn_dump(toy, tmp_path / f"a{i}", v["layer"])


def resid_of(dm, out, ffn=None):
    """mid + ffn (default: the dump's own FFN rows) written as a site resid dump for splice / acts in=."""
    rows = [A.resid_rows(dm.mid(i), dm.q16(i) if ffn is None else ffn[i]) for i in range(dm.n_shards)]
    A.write_like(dm, out, rows, site="resid")
    return out


def ffn_splice_checks(cmd, toy, tmp_path, device):
    """Layer 0's FFN output injected (mid + ffn_out as the residual) gives the reference's loss bit for bit; a chain
    (acts in= that residual, the FFN of layer 2) gives the direct dump's rows and the same loss; a zeroed FFN changes
    both."""
    want = ref_loss(toy, 5)
    d0 = tmp_path / "f0"
    acts(cmd, toy, d0, device, site="ffn_out", fmt="int32", layer=0, tokens=100)
    dm0 = A.Dump(d0)
    r0 = resid_of(dm0, tmp_path / "r0")
    assert int(splice(cmd, toy, r0, device)["splice"][-1]) == want
    d2 = tmp_path / "f2"
    acts(cmd, toy, d2, device, site="ffn_out", fmt="int32", layer=2, tokens=100)
    c2 = tmp_path / "c2"
    acts(cmd, toy, c2, device, site="ffn_out", fmt="int32", layer=2, **{"in": r0})
    dm2, dc2 = A.Dump(d2), A.Dump(c2)
    for get in (lambda d, i: d.q16(i), lambda d, i: d.mid(i), lambda d, i: d.inp_raw(i)[0],
                lambda d, i: d.inp_raw(i)[1], lambda d, i: d.tok(i), lambda d, i: d.off(i)):
        assert np.array_equal(cat(dm2, lambda i: get(dm2, i)), cat(dc2, lambda i: get(dc2, i)))
    assert int(splice(cmd, toy, resid_of(dc2, tmp_path / "r2"), device)["splice"][-1]) == want
    # layer 0's FFN removed: the chain's layer-2 rows and the loss change
    z0 = resid_of(dm0, tmp_path / "z0", [np.zeros_like(dm0.q16(i)) for i in range(dm0.n_shards)])
    assert int(splice(cmd, toy, z0, device)["splice"][-1]) != want
    cz = tmp_path / "cz"
    acts(cmd, toy, cz, device, site="ffn_out", fmt="int32", layer=2, **{"in": z0})
    assert not np.array_equal(cat(A.Dump(cz), A.Dump(cz).q16), cat(dm2, dm2.q16))


def test_ffn_splice_interpreter(toy, tmp_path):
    ffn_splice_checks(INTERP, toy, tmp_path, "cpu")


@needs_metal
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_ffn_splice_compiled(toy, tmp_path, exe, device):  # noqa: F811
    ffn_splice_checks([str(exe)], toy, tmp_path, device)
