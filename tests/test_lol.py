"""Integer Library of Layers (examples/lol_int.tern, docs/lol.md): the tern program against its numpy spec
(lol/intref.py) bit for bit, interpreted and compiled; the spec's windows, routing, forcing and balancing; and,
where JAX is installed, the integer backward against autodiff of the float twin (lol/gradcheck.py)."""

import subprocess
import sys

import numpy as np
import pytest

from lol import intref as R
from tern import target
from tern.compiler import build
from ternary.paths import ROOT

PROG = ROOT / "examples" / "lol_int.tern"
native = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)
SMALL = dict(B=8, D=32, F=64, n=7, DEPTH=3, LIB=3)


def args_of(steps, every, neval, **kw):
    return [f"steps={steps}", f"every={every}", f"neval={neval}"] + [f"{k}={v}" for k, v in kw.items()]


def run_tern(args, exe=None):
    cmd = [exe] if exe else [sys.executable, "-m", "tern", str(PROG)]
    r = subprocess.run(cmd + args, capture_output=True, text=True, cwd=ROOT, timeout=600 * target.TIME_SCALE)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


def run_spec(steps, every, neval, **kw):
    lines = []
    R.run(R.Config(**kw), steps, every, neval, log=lines.append)
    return lines


@pytest.mark.parametrize("kw", [
    SMALL,
    dict(SMALL, grow=3, NP=0, NC=2, S=3),                    # growing, no prelude, another stride
    dict(SMALL, LIB=1, DEPTH=2, noise=0),                   # a looped core: one block reused
    dict(SMALL, fixed=1),                                   # the baseline: a plain stack, no router
    dict(SMALL, fixed=1, falpha=16384),                     # ... with the updates halved
])
def test_matches_spec(kw):
    want = run_spec(4, 2, 1, **kw)
    assert run_tern(args_of(4, 2, 1, **kw)) == want
    assert any(line.startswith("force ") for line in want)


@native
def test_compiled_matches_interpreter(tmp_path):
    exe = str(tmp_path / "lol_int")
    build(PROG.read_text(), exe, str(PROG))
    args = args_of(4, 2, 1, **SMALL)
    assert run_tern(args, exe=exe) == run_tern(args)


def test_windows_partition_every_position():
    c = R.Config(**SMALL)
    net = R.IntLoL(c)
    for d in range(c.DEPTH):
        pos, valid, K = net.windows(d)
        assert sorted(pos[valid].tolist()) == list(range(c.T))
        assert pos[0, 0] == -((d * c.S) % c.W)              # boundaries shift by (d S) mod W
        assert (np.diff(pos, axis=1) == 1).all()


def test_forcing_and_routing():
    c = R.Config(**SMALL)
    net = R.IntLoL(c)
    tok, tgt, mask, op = R.batch(c.B, c.n, c.M, c.seed, 5)
    _, sels, tape = net.forward(tok, force=[2, 0, 1])
    assert [int(np.unique(s)[0]) for s in sels] == [2, 0, 1]
    _, sels, tape = net.forward(tok)
    for (d, K, idx, rq, kr, A, sel, alpha, exps) in tape["core"]:
        assert (np.abs(A.sum(-1) - 32768) <= c.LIB).all()                  # Q15 probabilities
        assert (alpha == np.take_along_axis(A, sel[..., None], -1)[..., 0]).all()
        assert sum(len(x[1]) for x in exps) == c.B * K                     # every window ran one expert


def test_loss_free_balancing_moves_toward_balance():
    c = R.Config(**SMALL)
    net = R.IntLoL(c)
    tok, tgt, mask, _ = R.batch(c.B, c.n, c.M, c.seed, 6)
    _, sels, _ = net.forward(tok, train=True)
    load = sum(np.bincount(s.reshape(-1), minlength=c.LIB) for s in sels)
    net.step(tok, tgt, mask)
    over = load * c.LIB > load.sum()
    assert (net.bias[over] < 0).all() and (net.bias[~over & (load * c.LIB < load.sum())] > 0).all()


def test_task():
    tok, tgt, mask, op = R.batch(64, 5, 8, 3, 1)
    a, b = tok[:, 1:6], tgt[:, 6:]
    for o, f in enumerate((lambda x: x, lambda x: x[::-1], lambda x: (x + 1) % 8, lambda x: np.roll(x, -1))):
        for i in np.nonzero(op == o)[0]:
            assert (b[i] == f(a[i])).all()
    assert (tok[:, 0] == 8 + op).all() and (tok[:, 6] == 12).all() and mask[:, 6:].all() and not mask[:, :6].any()


def test_backward_matches_autodiff():
    pytest.importorskip("jax")
    from lol import gradcheck

    out = gradcheck.check(R.Config(**dict(SMALL, B=4)), log=lambda s: None)
    assert min(out.values()) > 0.98, out
