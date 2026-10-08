"""Backward kernels and the integer trit update (tern/rt_train.c, tern/trainops.py).

compiled == interpreted == numpy reference, bit-exact; the fused update against the unfused
one (and against an independent scalar Python version of docs/integer_update.md)."""

import math
import platform
import shutil
import subprocess

import numpy as np
import pytest

from tern import trainops
from tern.compiler import build
from tern.interp import Interpreter
from tern.runtime import TernError

needs_arm64 = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)

ETA, GAMMA = 1 << 16, 6554


def run_interp(src):
    out = []
    Interpreter(out=out.append).run(src)
    return out


def run_compiled(src, tmp_path):
    build(src, tmp_path / "prog")
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(tmp_path / "prog")],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


def program(d, o, steps, rows):
    """Every op on the files in d, results saved to o."""
    lines = [f'let W = load_trits("{d}/w.npy")', f'let X = load_ints("{d}/x.npy")',
             f'let E = load_trits("{d}/e.npy")', f'let s = load_ints("{d}/s.npy")',
             f'let Ei = load_ints("{d}/ei.npy")',
             f'save_ints("{o}/fwd.npy", matvec_batch(W, X))',
             f'save_ints("{o}/dx_walk.npy", matvec_t(W, Ei))',
             f'save_ints("{o}/dx_copy.npy", matvec_batch(transpose_trits(W), Ei))',
             f'save_ints("{o}/wt.npy", trits_ints(transpose_trits(W)))',
             f'save_ints("{o}/dw.npy", outer_acc(E, s, X))',
             f'save_ints("{o}/dw8.npy", outer_acc8(Ei, X, {rows}))',
             f'let W1 = load_trits("{d}/w.npy")', 'let S1 = train_state(W1, 987654321987)',
             f'let W2 = load_trits("{d}/w.npy")', 'let S2 = train_state(W2, 987654321987)']
    for k in range(steps):
        lines += [f'let E{k} = load_trits("{d}/e{k}.npy")', f'let s{k} = load_ints("{d}/s{k}.npy")',
                  f'let X{k} = load_ints("{d}/x{k}.npy")',
                  f'let a{k} = trit_update(W1, S1, outer_acc(E{k}, s{k}, X{k}), {ETA}, {GAMMA})',
                  f'let b{k} = trit_update_fused(W2, S2, E{k}, s{k}, X{k}, {ETA}, {GAMMA})',
                  f'print(a{k}, b{k})',
                  f'save_ints("{o}/w1_{k}.npy", trits_ints(W1))', f'save_ints("{o}/w2_{k}.npy", trits_ints(W2))',
                  f'save_ints("{o}/a1_{k}.npy", acc_ints(S1))', f'save_ints("{o}/a2_{k}.npy", acc_ints(S2))',
                  f'save_ints("{o}/st1_{k}.npy", train_stats(S1))', f'save_ints("{o}/st2_{k}.npy", train_stats(S2))']
    return "\n".join(lines) + "\n"


def make_case(d, rows, cols, T, steps, rng, scale_max=1, extreme=False):
    w = rng.integers(-1, 2, (rows, cols)).astype(np.int8)
    def acts(n):
        if extreme:
            return rng.choice(np.array([-128, 127, -1, 0], np.int8), (n, cols))
        return rng.integers(-128, 128, (n, cols)).astype(np.int8)
    def scales(n):
        return rng.integers(-scale_max, scale_max + 1, n).astype(np.int64) if scale_max > 1 else np.ones(n, np.int64)
    np.save(d / "w.npy", w)
    data = dict(w=w, x=acts(T), e=rng.integers(-1, 2, (T, rows)).astype(np.int8), s=scales(T),
                ei=rng.choice(np.array([-128, 127, 5, -3, 0], np.int8), (T, rows)))
    for k, v in data.items():
        if k != "w":
            np.save(d / f"{k}.npy", v)
    data["steps"] = []
    for k in range(steps):
        Tk = int(rng.integers(1, T + 1))
        e = rng.integers(-1, 2, (Tk, rows)).astype(np.int8)
        s, x = scales(Tk), acts(Tk)
        np.save(d / f"e{k}.npy", e), np.save(d / f"s{k}.npy", s), np.save(d / f"x{k}.npy", x)
        data["steps"].append((e, s, x))
    return data


# ---- independent scalar reference of docs/integer_update.md (pure Python ints)

def lowbias32(x):
    x &= 0xFFFFFFFF
    x ^= x >> 16
    x = x * 0x7FEB352D & 0xFFFFFFFF
    x ^= x >> 15
    x = x * 0x846CA68B & 0xFFFFFFFF
    return x ^ x >> 16


class ScalarRef:
    def __init__(self, w, seed):
        self.w = [[int(v) for v in r] for r in w]
        self.rows, self.cols = len(w), len(w[0])
        self.acc = [[0] * self.cols for _ in range(self.rows)]
        self.seed, self.t, self.r2, self.c = seed, 0, 0, 0

    def ema(self, sumsq):
        msq = (sumsq << 8) // (self.rows * self.cols)
        self.r2 += (msq >> 7) - (self.r2 >> 7)
        self.c += (1 << 25) - (self.c >> 7)

    def step(self, G, eta, gamma):
        sat = lambda v: max(-(1 << 31), min((1 << 31) - 1, v))
        sumsq = sum(g * g for r in G for g in r)
        self.t += 1
        if self.t == 1:
            self.ema(sumsq)
        rms = math.isqrt(((self.r2 << 32) // self.c) << 8)
        K = S = 0
        if rms and eta:
            S = next(s for s in range(62, -1, -1) if (eta << (s + 8)) // rms < 1 << 31)
            K = (eta << (S + 8)) // rms
        key = lowbias32((self.seed & 0xFFFFFFFF) ^ lowbias32(self.t)) ^ (self.seed >> 32)
        flips = 0
        for o in range(self.rows):
            for c in range(self.cols):
                u = sat(self.acc[o][c] * (65536 - gamma) + sat((G[o][c] * K) >> S))
                d = (u > 131072) - (u < -131072)
                t = self.w[o][c]
                nt = max(-1, min(1, t - d))
                if nt != t:
                    self.w[o][c], u, flips = nt, 0, flips + 1
                r = lowbias32((o * self.cols + c) + key) >> 16
                self.acc[o][c] = max(-4, min(4, (u + r) >> 16))
        if self.t >= 2:
            self.ema(sumsq)
        return flips, [self.t, K, S, rms]


def check_all(d, o, data, rows, cols, steps):
    ld = lambda name: np.load(o / f"{name}.npy")
    w, x, e, s, ei = (data[k].astype(np.int64) for k in ("w", "x", "e", "s", "ei"))
    assert ld("fwd").tolist() == (x @ w.T).reshape(-1).tolist()
    dx = (ei @ w).reshape(-1).tolist()
    assert ld("dx_walk").tolist() == dx
    assert ld("dx_copy").tolist() == dx
    assert ld("wt").tolist() == w.T.reshape(-1).tolist()
    assert ld("dw").tolist() == (e.T @ (s[:, None] * x)).reshape(-1).tolist()
    assert ld("dw8").tolist() == (ei.T @ x).reshape(-1).tolist()
    ref = ScalarRef(data["w"], 987654321987)
    total = 0
    for k, (ek, sk, xk) in enumerate(data["steps"]):
        G = (ek.T.astype(np.int64) @ (sk[:, None] * xk.astype(np.int64))).tolist()
        flips, (t, K, S, rms) = ref.step(G, ETA, GAMMA)
        total += flips
        for which in "12":
            assert ld(f"w{which}_{k}").reshape(rows, cols).tolist() == ref.w, (k, which)
            assert ld(f"a{which}_{k}").reshape(rows, cols).tolist() == ref.acc, (k, which)
            assert ld(f"st{which}_{k}").tolist() == [t, total, rms, K, S]


CASES = [  # rows (out), cols (in), T, steps, scale_max, extreme
    (1, 1, 1, 2, 1, False),
    (5, 7, 1, 3, 1, False),
    (64, 3, 3, 3, 1, True),
    (65, 13, 16, 4, 1, False),
    (130, 50, 7, 3, 255, False),
    (17, 4, 40, 3, 200, True),
    (63, 2, 13, 2, 3, False),
]


@pytest.mark.parametrize("rows, cols, T, steps, smax, extreme", CASES)
def test_interp_vs_numpy(rows, cols, T, steps, smax, extreme, tmp_path):
    rng = np.random.default_rng(rows * 1000 + cols * 10 + T)
    data = make_case(tmp_path, rows, cols, T, steps, rng, smax, extreme)
    (tmp_path / "i").mkdir()
    out = run_interp(program(tmp_path, tmp_path / "i", steps, rows))
    check_all(tmp_path, tmp_path / "i", data, rows, cols, steps)
    assert all(a == b for a, b in (line.split() for line in out))


@needs_arm64
@pytest.mark.parametrize("rows, cols, T, steps, smax, extreme", CASES)
def test_compiled_vs_numpy(rows, cols, T, steps, smax, extreme, tmp_path):
    rng = np.random.default_rng(rows * 1000 + cols * 10 + T)
    data = make_case(tmp_path, rows, cols, T, steps, rng, smax, extreme)
    (tmp_path / "c").mkdir()
    out = run_compiled(program(tmp_path, tmp_path / "c", steps, rows), tmp_path)
    check_all(tmp_path, tmp_path / "c", data, rows, cols, steps)
    flips = [line.split() for line in out]
    assert all(a == b for a, b in flips)
    assert any(a != "0" for a, _ in flips) or rows * cols < 10  # the update does something


@needs_arm64
@pytest.mark.parametrize("smax", [1, 255])
def test_many_tokens_int16_chunks(smax, tmp_path):
    # more than 1360 groups of 3 tokens (int16 accumulator chunks), worst-case magnitudes
    T, rows, cols = 3 * 1360 + 20, 66, 2
    e = np.ones((T, rows), np.int8)
    e[:, 1::2] = -1
    e[:, 5] = np.random.default_rng(0).integers(-1, 2, T)
    x = np.full((T, cols), -128, np.int8)
    x[:, 1] = 127
    s = np.full(T, smax, np.int64)
    np.save(tmp_path / "e.npy", e), np.save(tmp_path / "x.npy", x), np.save(tmp_path / "s.npy", s)
    src = f"""
    let E = load_trits("{tmp_path}/e.npy")
    save_ints("{tmp_path}/dw.npy", outer_acc(E, load_ints("{tmp_path}/s.npy"), load_ints("{tmp_path}/x.npy")))
    """
    run_compiled(src, tmp_path)
    expect = e.T.astype(np.int64) @ (s[:, None] * x.astype(np.int64))
    assert np.load(tmp_path / "dw.npy").tolist() == expect.reshape(-1).tolist()


@needs_arm64
def test_matvec_t_large(tmp_path):
    rng = np.random.default_rng(3)
    rows, cols, T = 200, 37, 9
    w = rng.integers(-1, 2, (rows, cols)).astype(np.int8)
    e = rng.integers(-128, 128, (T, rows)).astype(np.int8)
    e[0] = -128
    w[:, 0] = -1
    np.save(tmp_path / "w.npy", w), np.save(tmp_path / "e.npy", e)
    src = f"""
    let W = load_trits("{tmp_path}/w.npy")
    let e = load_ints("{tmp_path}/e.npy")
    save_ints("{tmp_path}/a.npy", matvec_t(W, e))
    save_ints("{tmp_path}/b.npy", matvec_batch(transpose_trits(W), e))
    """
    run_compiled(src, tmp_path)
    expect = (e.astype(np.int64) @ w).reshape(-1).tolist()
    assert np.load(tmp_path / "a.npy").tolist() == expect
    assert np.load(tmp_path / "b.npy").tolist() == expect


def test_errors():
    W = trainops.from_dense(np.zeros((2, 3), np.int8))
    from tern.tensors import IntVector
    with pytest.raises(TernError):
        trainops.matvec_t(W, IntVector([1, 2, 3]))
    with pytest.raises(TernError):
        trainops.matvec_t(W, IntVector([1, 200]))
    E = trainops.from_dense(np.ones((1, 2), np.int8))
    with pytest.raises(TernError):  # s * x beyond int16
        trainops.outer_acc(E, IntVector([1000]), IntVector([100, 1, 1]))
    S = trainops.train_state(W, 1)
    with pytest.raises(TernError):
        trainops.trit_update(W, S, IntVector([0] * 6), 1, 70000)


@needs_arm64
def test_compiled_errors(tmp_path):
    np.save(tmp_path / "w.npy", np.zeros((2, 3), np.int8))
    np.save(tmp_path / "e.npy", np.zeros(5, np.int8))
    build(f'let W = load_trits("{tmp_path}/w.npy")\nprint(matvec_t(W, load_ints("{tmp_path}/e.npy")))\n',
          tmp_path / "prog")
    r = subprocess.run([str(tmp_path / "prog")], capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "matvec_t" in r.stderr


def test_prng_deterministic_and_uniformish():
    v = trainops.lowbias32(np.arange(1 << 16, dtype=np.uint32) + np.uint32(12345)) >> np.uint32(16)
    assert [int(a) for a in v[:5]] == [lowbias32(i + 12345) >> 16 for i in range(5)]
    hist = np.bincount((v >> np.uint32(12)).astype(np.int64), minlength=16)
    assert hist.min() > 0.9 * (1 << 12) and hist.max() < 1.1 * (1 << 12)


def test_integer_update_tracks_float_math():
    # the integer step against the float formulation (phase2/train.py trit_update, trit2 format,
    # in level units) with the same normalizer: same flips except near the threshold, and the
    # stochastically rounded accumulator is unbiased
    rng = np.random.default_rng(7)
    rows, cols, eta, gamma = 256, 256, 3 * (1 << 16) // 2, 6554
    W = rng.integers(-1, 2, (rows, cols)).astype(np.int8)
    st = trainops.TrainState(rows, cols, 5)
    st.acc[:] = rng.integers(-4, 5, (rows, cols))
    A0, W0 = st.acc.astype(np.float64), W.copy()
    G = rng.normal(0, 3000, (rows, cols)).round().astype(np.int64)
    trainops.apply_update(W, st, G, eta, gamma)
    rms = math.sqrt((G.astype(np.float64) ** 2).mean())
    assert abs(st.rms_q / 256 / rms - 1) < 1e-3
    u = (1 - gamma / 65536) * A0 + eta / 65536 * G / rms
    nt = np.clip(W0 - np.where(np.abs(u) > 2, np.sign(u), 0), -1, 1)
    near = np.abs(np.abs(u) - 2) < 1e-3
    assert (W == nt)[~near].all()
    u = np.where(nt != W0, 0, u)
    inside = (np.abs(u) < 3.9)  # away from the clip at +-4
    assert abs((st.acc[inside] - u[inside]).mean()) < 0.01
