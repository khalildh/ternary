"""The fully linear mixers (linear/mixers.py) and the integer gated delta rule (linear/intref.py,
examples/linear_attn_int.tern): the parallel training form equals the token-by-token loop, the integer state
update tracks the float one, and the tern program (interpreted and compiled) equals the integer spec bit for bit.
The float model needs jax (not a project dependency): those tests skip without it."""

import subprocess
import sys

import numpy as np
import pytest

from linear import intref
from tern import target
from tern.compiler import build
from ternary.paths import ROOT

PROG = ROOT / "examples" / "linear_attn_int.tern"


def streams(T=37, H=3, dk=16, dv=8, seed=0):
    """Random integer-core inputs: sparse trit q, k (some all-zero keys), Q24 values, β in Q16 (up to 2), α in Q16."""
    r = np.random.default_rng(seed)
    trits = lambda: (r.integers(-1, 2, (T, H, dk)) * (r.random((T, H, dk)) < 0.3)).astype(np.int64)
    kt = trits()
    kt[3, 0] = 0
    return dict(qt=trits(), kt=kt, V=r.integers(-3 << intref.FRAC, 3 << intref.FRAC, (T, H, dv)), B=r.integers(0, 131073, (T, H)),
                A=r.integers(40000, 65537, (T, H)))


def test_integer_core_is_the_float_delta_rule():
    """Without rounding error (exact float arithmetic on the integer inputs) the state is the float recurrence."""
    s = streams()
    o, S = intref.run(**s)
    k = s["kt"] / np.sqrt(np.maximum(np.abs(s["kt"]).sum(-1, keepdims=True), 1))
    v, beta, alpha = s["V"] / 2.0 ** intref.FRAC, s["B"] / 65536, s["A"] / 65536
    Sf = np.zeros(S.shape)
    for t in range(len(k)):
        Sf = alpha[t][:, None, None] * Sf
        Sf += beta[t][:, None, None] * k[t][:, :, None] * (v[t] - np.einsum("hk,hkv->hv", k[t], Sf))[:, None, :]
    assert np.abs(S / 2.0 ** intref.FRAC - Sf).max() < 1e-3 * np.abs(Sf).max()


@pytest.fixture(scope="module")
def stream_file(tmp_path_factory):
    d = tmp_path_factory.mktemp("lin")
    s = streams()
    np.savez(d / "s.npz", **s)
    return d, intref.run(**s)[0]


def test_tern_interpreted_equals_spec(stream_file):
    d, ref = stream_file
    r = subprocess.run([sys.executable, "-m", "tern", str(PROG), str(d / "s.npz"), str(d / "oi.npy")],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert np.array_equal(np.load(d / "oi.npy"), ref)


@pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs a target that runs compiled programs")
def test_tern_compiled_equals_spec(stream_file):
    d, ref = stream_file
    exe = d / "linear_attn_int"
    build(PROG.read_text(), exe, PROG)
    r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe), str(d / "s.npz"), str(d / "oc.npy")],
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr
    assert np.array_equal(np.load(d / "oc.npy"), ref)


def _mixer_setup(variant, tern):
    jax = pytest.importorskip("jax")
    pytest.importorskip("optax")
    from types import SimpleNamespace
    from linear.mixers import init_mixer
    jax.config.update("jax_enable_x64", True)
    a = SimpleNamespace(off=(), heads=2, dk=8, dt=4, tern=tern, vbits=2 if tern else 0, beta2=tern)
    p = init_mixer(jax.random.PRNGKey(1), variant, 32, 2, 8, 4, 0.02)
    p = jax.tree_util.tree_map(lambda z: z * 10 if z.ndim == 2 and z.shape[0] == 32 else z, p)   # sharper codes
    return a, p, jax.random.normal(jax.random.PRNGKey(2), (2, 24, 32))


@pytest.mark.parametrize("variant", ["fwp", "delta", "gdn", "tgdn"])
@pytest.mark.parametrize("tern", [False, True])
def test_parallel_equals_recurrent(variant, tern):
    a, p, h = _mixer_setup(variant, tern)
    from linear.mixers import linear_mixer, recurrent
    o1, o2 = np.asarray(linear_mixer(p, h, a, variant)), np.asarray(recurrent(p, h, a, variant))
    assert np.abs(o1 - o2).max() < 1e-9 * np.abs(o1).max()


@pytest.mark.parametrize("variant", ["delta", "gdn", "tgdn"])
def test_integer_mixer_tracks_float(variant):
    a, p, h = _mixer_setup(variant, True)
    from linear.mixers import int_mixer, recurrent
    o1, o2 = np.asarray(recurrent(p, h, a, variant)), np.asarray(int_mixer(p, h, a, variant))
    assert np.abs(o1 - o2).max() < 1e-3 * np.abs(o1).max()
