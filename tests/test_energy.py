"""Energy-based models (tern/std/energy.tern, docs/energy.md): the library against its numpy reference
(ebm/ref.py) state for state, descent lowering the energy, the Hopfield / equilibrium propagation / RBM examples,
and compiled runs against the interpreter where the native compiler runs."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ebm import ref
from tern import target
from tern.check import check_source
from tern.compiler import build
from tern.interp import Interpreter

ROOT = Path(__file__).resolve().parent.parent
native = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)


def run(src):
    out = []
    Interpreter(out=out.append).run(src)
    return "".join(line + "\n" for line in out)


def run_compiled(src, tmp_path, name="prog"):
    exe = str(tmp_path / name)
    build(src, exe)
    r = subprocess.run([exe], capture_output=True, text=True, timeout=600 * target.TIME_SCALE)
    assert r.returncode == 0, r.stderr
    return r.stdout


def ints(line):
    return [int(v) for v in line.strip().strip("[]").replace(",", " ").split()]


# The library on random instances: every result printed as a flat int list, one per line.
LIB = """
import energy as E
fn flat(t) {
    let l: list[int] = []
    for v in to_ints(t) { push(l, v) }
    return l
}
let P = E.random_trits(5, 24, 100, 3, 0)
print(flat(cast(P, "int64")))
let C = E.hebb(P)
print(flat(reshape(C, [-1])))
let net = E.ising(E.clip(C, 1), tensor([1, -1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -3], "int64"), 1)
let X = E.corrupt(P, 30, false, 4, 0)
print(flat(cast(X, "int64")))
print(flat(E.energy(net, X)))
let free = E.all_free(24)
free[5] = false
let sw = E.settle(net, X, free, 50)
print([sw])
print(flat(cast(X, "int64")))
print(flat(E.energy(net, X)))
let Y = E.corrupt(P, 40, true, 5, 0)
print(flat(cast(Y, "int64")))
let k = E.gibbs(net, Y, free, 98304, 2, 9, 7)
print([k])
print(flat(cast(Y, "int64")))
let c = E.chain([10, 8, 6, 3], 40, 1, 11)
let xs = E.chain_states(c, 7)
assign(xs[0], E.random_trits(7, 10, 100, 12, 0))
let ext = cast(E.random_trits(7, 3, 100, 13, 0), "int64") * 3
let cl = [true, false, false, false]
let n = E.chain_settle(c, xs, cl, ext, 50)
print([n])
for x in xs { print(flat(cast(x, "int64"))) }
print(flat(E.chain_energy(c, xs)))
let ys = E.copy_states(xs)
let k2 = E.chain_gibbs(c, ys, cl, ext, 65536, 21, 0)
print([k2])
for y in ys { print(flat(cast(y, "int64"))) }
for g in E.chain_grads(xs, ys) { print(flat(reshape(g, [-1]))) }
for w in c.W { print(flat(reshape(cast(w, "int64"), [-1]))) }
"""


def expected_lib():
    lines = []
    P = ref.random_trits(5, 24, 100, 3, 0)
    lines.append(P.ravel())
    C = ref.hebb(P)
    lines.append(C.ravel())
    W = ref.clip(C, 1)
    b = np.zeros(24, np.int64)
    b[[0, 1, 3, 23]] = [1, -1, 2, -3]
    X = ref.corrupt(P, 30, False, 4, 0)
    lines += [X.ravel(), ref.energy(W, b, 1, X)]
    free = [True] * 24
    free[5] = False
    X2, sw = ref.settle(W, b, 1, X, free, 50)
    lines += [[sw], X2.ravel(), ref.energy(W, b, 1, X2)]
    Y = ref.corrupt(P, 40, True, 5, 0)
    Y2, k = ref.gibbs(W, b, 1, Y, free, 98304, 2, 9, 7)
    lines += [Y.ravel(), [k], Y2.ravel()]
    sizes = [10, 8, 6, 3]
    Ws = [ref.random_trits(sizes[l + 1], sizes[l], 40, 11, l) for l in range(3)]
    bs = [np.zeros(n, np.int64) for n in sizes]
    xs = [np.zeros((7, n), np.int64) for n in sizes]
    xs[0] = ref.random_trits(7, 10, 100, 12, 0)
    ext = ref.random_trits(7, 3, 100, 13, 0) * 3
    cl = [True, False, False, False]
    xs, n = ref.chain_settle(Ws, bs, 1, xs, cl, ext, 50)
    lines += [[n], *[x.ravel() for x in xs], ref.chain_energy(Ws, bs, 1, xs)]
    ys, k2 = ref.chain_gibbs(Ws, bs, 1, xs, cl, ext, 65536, 21, 0)
    lines += [[k2], *[y.ravel() for y in ys]]
    lines += [g.ravel() for g in ref.chain_grads(xs, ys)]
    lines += [w.ravel() for w in Ws]
    return [list(map(int, l)) for l in lines]


def test_library_matches_reference():
    got = [ints(l) for l in run(LIB).splitlines()]
    want = expected_lib()
    assert len(got) == len(want)
    for i, (g, w) in enumerate(zip(got, want)):
        assert g == w, f"line {i}"
    assert not [d for d in check_source(LIB) if d.severity == "error"]


def test_descent_lowers_energy():
    rng = np.random.default_rng(0)
    for trial in range(5):
        n = 20
        A = rng.integers(-2, 3, (n, n))
        W = np.triu(A, 1) + np.triu(A, 1).T
        b = rng.integers(-2, 3, n)
        X = rng.integers(-1, 2, (6, n))
        e0 = ref.energy(W, b, 1, X)
        X2, _ = ref.settle(W, b, 1, X, [True] * n, 100)
        assert (ref.energy(W, b, 1, X2) <= e0).all()
        # a fixed point: one more sweep changes nothing
        X3, s = ref.settle(W, b, 1, X2, [True] * n, 100)
        assert s == 1 and (X3 == X2).all()


def test_sampler_follows_boltzmann():
    # one unit, field h, crystal field d, beta = 1: frequencies of +1 / 0 / -1 ~ exp(-(d - h)), 1, exp(-(d + h))
    h = np.full((1, 60000), 1, np.int64)
    s = ref.sample(h, 1, ref.BETA_ONE, 3, 0)
    p = np.array([np.exp(0.0), 1.0, np.exp(-2.0)])
    p /= p.sum()
    freq = np.array([(s == 1).mean(), (s == 0).mean(), (s == -1).mean()])
    assert np.abs(freq - p).max() < 0.01
    # beta = 0: uniform
    s0 = ref.sample(h, 1, 0, 3, 1)
    assert abs((s0 == 0).mean() - 1 / 3) < 0.01


def test_level_steps():
    src = """
import energy as E
let a = [tensor([[1, 0, -1], [1, 1, 0]], "trit")]
let b = [tensor([[-1, 0, -1], [-1, 1, 1]], "trit")]
let g = E.chain_bias_grads(a, b)
let bias = tensor([0, 8, -3], "int64")
E.level_step(bias, tensor([5, 9, -2], "int64"), 4, -8, 8)
let dg = E.chain_crystal_grads(a, b)
let d = tensor([0, 2, 1], "int64")
E.level_step(d, tensor([-5, 9, 0], "int64"), 4, 0, 3)
print(g[0], bias, dg[0], d)
"""
    assert run(src) == ("<tensor int64 [3]: [4, 0, -1]> <tensor int64 [3]: [-1, 7, -3]> "
                        "<tensor int64 [3]: [0, 0, 1]> <tensor int64 [3]: [1, 1, 1]>\n")


def test_errors():
    for src, msg in [
        ("import energy as E\nE.ising(tensor([[0, 1], [0, 0]], \"int64\"), zeros(\"int64\", [2]), 0)", "symmetric"),
        ("import energy as E\nE.ising(tensor([[1, 0], [0, 0]], \"int64\"), zeros(\"int64\", [2]), 0)", "zero diagonal"),
        ("import energy as E\nE.chain([3, 2], 30, -1, 1)", "crystal field"),
    ]:
        with pytest.raises(Exception, match=msg):
            run(src)


def example(name, *argv, timeout=900):
    r = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples" / name), *map(str, argv)],
                       capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_hopfield_example():
    out = example("energy_hopfield.tern", 48, 1)
    lines = out.splitlines()
    assert lines[2].split()[1:3] == ["100/100"] * 2  # 1 pattern: hebb and clip0 recall it (clip2 has no couplings)
    assert "complete" in out


def test_ep_example_learns():
    out = example("energy_ep.tern", "proto", "ep", 6, 1, 64)
    last = out.splitlines()[-1]
    test_acc = int(last.split("test ")[1].split("%")[0])
    assert test_acc >= 90, out


def test_rbm_detects_anomalies(tmp_path):
    from anomaly import data
    from ebm.rbm_anomaly import auroc, code, run_rbm

    sp = data.synth(0, n_normal=1500, n_anom=150)[0]
    th = [0.25, 1.0]
    s, out = run_rbm(code(sp.train, th), code(sp.test, th), 32, 8, 1, 65536)
    assert auroc(s, sp.labels) > 0.8, out


@native
def test_compiled_matches_interpreter(tmp_path):
    assert run_compiled(LIB, tmp_path) == run(LIB)


@native
def test_examples_compiled(tmp_path):
    for name, argv in [("energy_ep.tern", ["proto", "chl", "2", "1", "16"]), ("energy_hopfield.tern", ["32", "1"])]:
        path = ROOT / "examples" / name
        exe = str(tmp_path / name.removesuffix(".tern"))
        build(path.read_text(), exe, str(path))
        r = subprocess.run([exe, *argv], capture_output=True, text=True, timeout=600 * target.TIME_SCALE)
        assert r.returncode == 0, r.stderr
        assert r.stdout == example(name, *argv)


def test_digits_inpainting_keeps_known_pixels(tmp_path):
    rng = np.random.default_rng(0)
    protos = np.where(rng.random((3, 64)) < 0.3, 1, -1).astype(np.int8)
    def draw(n):
        x = protos[rng.integers(0, 3, n)].copy()
        flip = rng.random(x.shape) < 0.05
        return np.where(flip, -x, x).astype(np.int8)
    train, test = draw(128), draw(20)
    masks = np.zeros((2, 64), np.int8)
    masks[0, 32:] = 1
    masks[1, ::2] = 1
    for name, a in (("train", train), ("test", test), ("masks", masks)):
        np.save(tmp_path / f"{name}.npy", a)
    out = example("energy_digits.tern", tmp_path / "train.npy", tmp_path / "test.npy", tmp_path / "masks.npy",
                  tmp_path, 32, 20, 1, 8192)
    assert "dreams" in out
    for m in range(2):
        filled = np.load(tmp_path / f"inpaint_{m}.npy")
        known = masks[m] == 0
        assert filled.shape == test.shape and (filled[:, known] == test[:, known]).all()
        # three well-separated prototypes: the erased pixels mostly come back
        assert (filled[:, ~known] == test[:, ~known]).mean() > 0.8
    assert np.load(tmp_path / "dreams.npy").shape == (32, 64)


def test_two_trit_couplings():
    src = """
import energy as E
fn flat(t) {
    let l: list[int] = []
    for v in to_ints(t) { push(l, v) }
    return l
}
let c = E.with_two_trits(E.chain([6, 5], 60, 1, 3))
let one = cast(E.random_trits(5, 6, 100, 4, 0), "ptrit")
for k in 0..6 { E.step_couplings(c, 0, one) }      # walk every coupling up to 6 steps one way
print(flat(reshape(E.couplings(c, 0), [-1])))
print(flat(reshape(cast(c.W[0], "int64"), [-1])))
print(flat(reshape(cast(c.W3[0], "int64"), [-1])))
let xs = E.chain_states(c, 4)
assign(xs[0], E.random_trits(4, 6, 100, 5, 0))
assign(xs[1], E.random_trits(4, 5, 100, 6, 0))
print(flat(E.chain_energy(c, xs)))
print(flat(reshape(E.chain_fields(c, xs, 1), [-1])))
"""
    lines = [ints(l) for l in run(src).splitlines()]
    w0 = ref.random_trits(5, 6, 60, 3, 0)
    step = ref.random_trits(5, 6, 100, 4, 0)
    w = np.clip(w0 + 6 * step, -4, 4)                 # saturates at ±4
    assert lines[0] == w.ravel().tolist()
    hi = np.round(w / 3).astype(np.int64)
    assert lines[1] == (w - 3 * hi).ravel().tolist() and lines[2] == hi.ravel().tolist()
    assert set(lines[1]) <= {-1, 0, 1} and set(lines[2]) <= {-1, 0, 1}
    xs = [ref.random_trits(4, 6, 100, 5, 0), ref.random_trits(4, 5, 100, 6, 0)]
    bs = [np.zeros(6, np.int64), np.zeros(5, np.int64)]
    assert lines[3] == ref.chain_energy([w], bs, 1, xs).tolist()
    assert lines[4] == ref.chain_fields([w], bs, xs, 1).ravel().tolist()
