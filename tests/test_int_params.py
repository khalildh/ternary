"""Integer update of the non-ternary parameters (tern/intref_params.py, docs/integer_params.md)."""

import math
import platform
import shutil
import subprocess

import numpy as np
import pytest

from tern import intref_params as R
from tern import trainops
from tern.compiler import build
from tern.interp import Interpreter
from tern.runtime import TernError

needs_arm64 = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)

LR = round(1.5e-3 * 2**32)


def scalar_lion(P, m, G, K, S, L, key, lrwd=0, b1=58982, b2=64881, base=0):
    """docs/integer_params.md, one fixed-point element at a time with Python ints."""
    outP, outm = [], []
    for j, (p, mm, g) in enumerate(zip(P, m, G)):
        z = max(-(1 << 31), min((1 << 31) - 1, (g * K) >> S))
        c = b1 * mm * 65536 + (65536 - b1) * z
        vm = b2 * mm * 65536 + (65536 - b2) * z
        h = trainops.lowbias32((base + j + key) & 0xFFFFFFFF)
        outm.append(max(-4, min(4, (vm + ((h >> 17) << 17)) >> 32)))
        d = (c > 0) - (c < 0)
        v = (p << 16) - d * L - ((p * lrwd) >> 16)
        outP.append((v + (h & 0xFFFF)) >> 16)
    return outP, outm


def test_normalizer_matches_trit_rule():
    rng = np.random.default_rng(0)
    G = rng.integers(-(1 << 20), 1 << 20, size=(8, 16))
    st = R.ParamState(np.zeros((8, 16)), seed=5, f=16)
    ts = trainops.TrainState(8, 16, 5)
    W = np.zeros((8, 16), np.int8)
    for k in range(3):
        g = G * (k + 1)
        trainops.apply_update(W, ts, g, 1 << 17, 0)
        R.update(st, g, LR)
        assert (st.norm.r2[0], st.norm.c) == (ts.r2, ts.c)
    assert R.step_key(st.seed, 3) == trainops.upd_params(ts, 1, 0)[2]


@pytest.mark.parametrize("rule", ["lion", "sr"])
def test_fixed_point_matches_scalar_transcription(rule):
    rng = np.random.default_rng(1)
    P0 = rng.integers(60000, 70000, size=40)  # gains near 1.0 in Q16
    st = R.ParamState(P0, seed=123456789123, rule=rule, f=16)
    for t in range(1, 5):
        G = rng.integers(-(1 << 24), 1 << 24, size=40)
        P, m = st.P.tolist(), st.m.astype(int).tolist()
        msq = st.norm.msq(G.reshape(1, -1))
        if t == 1:
            st.norm.fold(msq)
        (K, S), = st.norm.mult((1 << 17) if rule == "lion" else 1 << 16)
        if t == 1:  # undo: update() folds step 1 itself
            st.norm = R.Normalizer(1)
        key = R.step_key(st.seed, t)
        R.update(st, G, LR)
        if rule == "lion":
            eP, em = scalar_lion(P, m, G.tolist(), K, S, LR, key)
            assert st.m.tolist() == em
        else:
            eP = []
            for j, (p, g) in enumerate(zip(P, G.tolist())):
                z = max(-(1 << 31), min((1 << 31) - 1, (g * K) >> S))
                h = trainops.lowbias32((j + key) & 0xFFFFFFFF)
                eP.append(((p << 16) - ((z * LR) >> 16) + (h & 0xFFFF)) >> 16)
        assert st.P.tolist() == eP


def test_no_lag_bounds_the_step():
    """Without the lag a gradient spike is normalized by a mean square that includes it:
    |z| <= 2^16 sqrt(c / (msq share)) ~ 11.3 2^16, while the lagged normalizer passes the spike through."""
    for lag, bound in ((False, 12 * 1.5e-3 * 65536), (True, None)):
        st = R.ParamState(np.full(1, 1 << 16), seed=1, rule="sr", f=16)
        for _ in range(50):
            R.update(st, np.array([1000]), LR, lag=lag)
        p0 = int(st.P[0])
        R.update(st, np.array([1000 * 1000]), LR, lag=lag)  # a 1000x spike
        step = p0 - int(st.P[0])
        if bound:
            assert 0 < step <= bound
        else:
            assert step > 100 * 1.5e-3 * 65536


def test_gmul_scales_the_gradient():
    a = R.ParamState(np.full(8, 1 << 16), seed=2, rule="sr", f=16)
    b = R.ParamState(np.full(8, 1 << 16), seed=2, rule="sr", f=16)
    G = np.arange(-4, 4) * 1001
    R.update(a, G, LR, lag=False, gmul=1 << 15)
    R.update(b, (G + 1) >> 1, LR, lag=False)  # rshr(G / 2)
    assert a.P.tolist() == b.P.tolist() and a.norm.r2 == b.norm.r2


def test_sr_is_unbiased():
    n = 200000
    st = R.ParamState(np.full(n, 1 << 16), seed=7, rule="sr", f=16)
    G = np.full(n, 1000)  # g_hat = 1 everywhere
    R.update(st, G, LR)
    # expected step: lr * 2^16 LSBs = 1.5e-3 * 65536 = 98.3
    mean = (1 << 16) - st.P.mean()
    assert abs(mean - 1.5e-3 * 65536) < 0.01


def test_lion_tracks_float_rule():
    rng = np.random.default_rng(2)
    n = 100000
    st = R.ParamState(np.zeros(n), seed=9, rule="lion", f=24)
    st.m = rng.integers(-4, 5, size=n).astype(np.int8)
    m0 = st.m.astype(float)
    G = rng.integers(-(1 << 20), 1 << 20, size=n)
    R.update(st, G, LR)
    rms = math.sqrt(np.mean(G.astype(float) ** 2))
    gh = G / rms
    q = 0.5
    c = 0.9 * m0 * q + 0.1 * gh
    step = -np.sign(c) * 1.5e-3 * 2**24
    ok = np.abs(c) > 1e-3
    assert np.mean(np.abs(st.P[ok] - step[ok]) <= 1) == 1.0  # same direction, SR within one LSB
    want = np.clip(0.99 * m0 + 0.01 * gh / q, -4, 4)
    assert abs(np.mean(st.m) - np.mean(want)) < 0.01  # unbiased momentum rounding
    assert np.all(np.abs(st.m - want) < 1)


def test_embedding_rows_renormalize():
    P, e = R.quantize_embedding(np.array([[0.1, -0.05, 0.02, 0.0], [0.001, 0.0005, 0.0, -0.001]]))
    assert P[0, 0] == 127 and P[1, 0] == 127
    st = R.ParamState(P, seed=3, rule="lion", e=e)
    before = R.real(st)
    G = np.array([[-1000, 1000, 0, 0], [0, 0, 0, 0]])  # row 0 pushed outward: must halve
    R.update(st, G, round(0.01 * 2**32))
    assert st.n_up == 1 and st.e[0] == 2 * e[0]
    assert np.abs(st.P).max() <= 127
    after = R.real(st)
    assert after[0, 0] > before[0, 0] and after[0, 1] < before[0, 1]
    assert np.allclose(after[1], before[1], atol=e[1] / 2**32)  # zero gradient: m stays 0, no step


def test_embedding_row_doubles_when_small():
    st = R.ParamState(np.array([[20, -10, 3, 0]]), seed=4, rule="sr", e=np.array([1 << 20]))
    R.update(st, np.zeros((1, 4), np.int64), LR)
    assert st.n_down == 1 and st.e[0] == 1 << 19 and st.P.tolist() == [[40, -20, 6, 0]]


def test_deterministic_and_order_free():
    rng = np.random.default_rng(5)
    P, e = R.quantize_embedding(rng.normal(0, 0.02, size=(16, 32)))
    G = rng.integers(-(1 << 16), 1 << 16, size=(16, 32))
    a, b = R.ParamState(P, 11, e=e), R.ParamState(P, 11, e=e)
    R.update(a, G, LR, lrwd=round(1.5e-4 * 2**32))
    R.update(b, G, LR, lrwd=round(1.5e-4 * 2**32))
    assert (a.P == b.P).all() and (a.m == b.m).all() and (a.e == b.e).all()
    c = R.ParamState(P, 12, e=e)
    R.update(c, G, LR)
    assert (c.P != a.P).any()


def test_range_errors():
    st = R.ParamState(np.zeros(4), seed=0, f=16)
    with pytest.raises(ValueError):
        R.update(st, np.full(4, 1 << 31), LR)
    with pytest.raises(ValueError):
        R.update(R.ParamState(np.zeros(4), seed=0, f=40), np.ones(4, np.int64), LR)  # step >= 2^31
    with pytest.raises(ValueError):
        R.ParamState(np.array([[200]]), seed=0, e=np.array([1]))


# ---- tern builtins: interpreter (tern/intops_params.py) and compiled (tern/rt_int_params.c)

STEPS = 4
SEED = -8765432123456789  # negative: the seed is a 64-bit pattern
LRWD = round(1.5e-4 * 2**32)
HP = {"emb_lion": [1, 0, LR * 7, LRWD, 1 << 17, 58982, 64881],
      "emb_sr": [0, 0, LR * 7, LRWD, 1 << 16, 58982, 64881],
      "gain_lion": [1, 16, LR, 0, 1 << 17, 58982, 64881],
      "scale_sr": [0, 24, LR, 0, 1 << 16, 58982, 64881],
      # optional [nolag, gmul]: normalizer without lag, gradient pre-multiplied (global clipping)
      "emb_srnl": [0, 0, LR * 7, LRWD, 1 << 16, 58982, 64881, 1, 40000],
      "gain_srnl": [0, 16, LR, 0, 1 << 16, 58982, 64881, 1, 65536],
      "scale_lionnl": [1, 24, LR, 0, 1 << 17, 58982, 64881, 1, 123]}


def make_case(d, rng):
    Pe, e = R.quantize_embedding(rng.normal(0, 0.02, size=(6, 10)))
    Pe[0, :3] = [127, -127, 126]  # a row that will halve
    Pe[1] = rng.integers(-20, 21, size=10)  # a row that will double
    cases = {"emb_lion": (Pe, e), "emb_sr": (Pe, e),
             "gain_lion": (rng.integers(50000, 80000, size=12), None),
             "scale_sr": (rng.integers(100000, 300000, size=1), None),
             "emb_srnl": (Pe, e), "gain_srnl": (rng.integers(50000, 80000, size=12), None),
             "scale_lionnl": (rng.integers(100000, 300000, size=3), None)}
    for name, (P, E) in cases.items():
        P = np.asarray(P, np.int64).reshape(-1)
        np.save(d / f"{name}_P.npy", P)
        np.save(d / f"{name}_M.npy", rng.integers(-4, 5, size=P.size).astype(np.int64))
        np.save(d / f"{name}_E.npy", np.zeros(0, np.int64) if E is None else E)
        np.save(d / f"{name}_hp.npy", np.array(HP[name], np.int64))
        for k in range(STEPS):
            g = rng.integers(-(1 << 30), 1 << 30, size=P.size) >> int(rng.integers(0, 20))
            if name.startswith("emb") and k == 1:
                g[:10] = -(1 << 29)  # push row 0 hard
            if name.startswith("emb") and k == 0:
                g[10:20] = 0  # row 1 (small) does not move: it doubles (sr)
            np.save(d / f"{name}_G{k}.npy", g.astype(np.int64))


def program(d, o):
    lines = []
    for name in HP:
        groups = f"len(E_{name})" if name.startswith("emb") else "1"
        lines += [f'let P_{name} = load_ints("{d}/{name}_P.npy")', f'let M_{name} = load_ints("{d}/{name}_M.npy")',
                  f'let E_{name} = load_ints("{d}/{name}_E.npy")', f'let H_{name} = load_ints("{d}/{name}_hp.npy")',
                  f'let S_{name} = pstate({groups}, {SEED})']
        for k in range(STEPS):
            lines += [f'let c{k}_{name} = param_update(P_{name}, M_{name}, E_{name}, S_{name}, '
                      f'load_ints("{d}/{name}_G{k}.npy"), H_{name})', f'print(c{k}_{name})']
        for v in "PMES":
            lines.append(f'save_ints("{o}/{name}_{v}.npy", {v}_{name})')
    return "\n".join(lines) + "\n"


def reference(d):
    out = {}
    for name, hp in HP.items():
        P, E = np.load(d / f"{name}_P.npy"), np.load(d / f"{name}_E.npy")
        rule = ("sr", "lion")[hp[0]]
        st = (R.ParamState(P.reshape(len(E), -1), SEED, rule, e=E) if E.size
              else R.ParamState(P, SEED, rule, f=hp[1]))
        st.m = np.load(d / f"{name}_M.npy").astype(np.int8).reshape(st.P.shape)
        for k in range(STEPS):
            extra = dict(lag=hp[7] == 0, gmul=hp[8]) if len(hp) == 9 else {}
            R.update(st, np.load(d / f"{name}_G{k}.npy").reshape(st.P.shape), *hp[2:7], **extra)
        out[name] = st
    return out


def check(o, ref):
    for name, st in ref.items():
        assert np.load(o / f"{name}_P.npy").tolist() == st.P.reshape(-1).tolist(), name
        if name.endswith("lion"):
            assert np.load(o / f"{name}_M.npy").tolist() == st.m.reshape(-1).tolist(), name
        S = [int(v) for v in np.load(o / f"{name}_S.npy")]
        assert S[:3] == [STEPS, st.norm.c, SEED], name
        r2 = [S[6 + 2 * k] % (1 << 64) | (S[7 + 2 * k] % (1 << 64)) << 64 for k in range(len(st.norm.r2))]
        assert r2 == st.norm.r2, name
        if name.startswith("emb"):
            assert np.load(o / f"{name}_E.npy").tolist() == st.e.tolist(), name
    emb = [ref["emb_lion"], ref["emb_sr"], ref["emb_srnl"]]
    assert sum(s.n_up for s in emb) > 0 and sum(s.n_down for s in emb) > 0  # both renormalizations exercised


def test_builtins_interpreted_match_reference(tmp_path):
    d, o = tmp_path / "in", tmp_path / "out"
    d.mkdir(), o.mkdir()
    make_case(d, np.random.default_rng(10))
    Interpreter(out=lambda *_: None).run(program(d, o))
    check(o, reference(d))


@needs_arm64
def test_builtins_compiled_match_reference(tmp_path):
    d, o = tmp_path / "in", tmp_path / "out"
    d.mkdir(), o.mkdir()
    make_case(d, np.random.default_rng(11))
    build(program(d, o), tmp_path / "prog")
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(tmp_path / "prog")],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    check(o, reference(d))


@pytest.mark.parametrize("src", [
    "let S = pstate(0, 1)\n",
    "let P = [1, 2]\n",  # placeholder replaced below
])
def test_builtin_errors(src, tmp_path):
    if src.startswith("let P"):  # gradient length mismatch
        src = ('let H = load_ints("{0}/h.npy")\nlet P = load_ints("{0}/p.npy")\n'
               'let r = param_update(P, P, load_ints("{0}/z.npy"), pstate(1, 0), load_ints("{0}/g.npy"), H)\n'
               ).format(tmp_path)
        np.save(tmp_path / "h.npy", np.array(HP["gain_lion"], np.int64))
        np.save(tmp_path / "p.npy", np.array([65536, 65536], np.int64))
        np.save(tmp_path / "z.npy", np.zeros(0, np.int64))
        np.save(tmp_path / "g.npy", np.array([1, 2, 3], np.int64))
    with pytest.raises(TernError):
        Interpreter(out=lambda *_: None).run(src)
