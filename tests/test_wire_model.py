"""The integer hybrid compiled into exact wire nets (docs/wire_model.md): examples/wire/wgad.tern's gadgets and
examples/wire/wnet.tern's model ops, built and run by examples/wire/wmodel_run.tern (compiled), checked bit for bit
against the Python spec (tern/intref.py, tern/intref_hybrid.py) on edge cases and random inputs inside each gadget's
assumed range (asserted here, and every claimed interval is checked by the net's evaluator on every run). The
next6 tests take real layer-0 activations of runs/next6 (read only) on a next-pile validation window."""

import math
import subprocess
import sys

import numpy as np
import pytest

from tern import intref as R
from tern import intref_bwd as B
from tern import intref_hybrid as H
from tern import target
from tern.compiler import build
from ternary.paths import DATA, ROOT, RUNS

WIRE = ROOT / "examples" / "wire"
I64 = np.int64
I32MAX = (1 << 31) - 1
NEXT6 = RUNS / "next6"
CKPT = NEXT6 / "step_198400"

native = pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs compiled tern (clang, ARM64)")


@pytest.fixture(scope="module")
def runner(tmp_path_factory):
    exe = tmp_path_factory.mktemp("wmodel") / "wmodel_run"
    path = WIRE / "wmodel_run.tern"
    build(path.read_text(), exe, path)
    return exe


def run(exe, *args, timeout=1800):
    r = subprocess.run(["nice", str(exe), *map(str, args)], capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def run_gadget(exe, tmp_path, spec, rows):
    inp, out = tmp_path / "in.txt", tmp_path / "out.txt"
    inp.write_text("".join(" ".join(str(int(x)) for x in row) + "\n" for row in rows))
    log = run(exe, "gadget", spec, inp, out)
    got = [[int(t) for t in line.split()] for line in out.read_text().splitlines()]
    assert len(got) == len(rows)
    return got, log


def edges(lo, hi, extra=(), n=200, seed=0):
    """lo, hi, 0, the values next to every power of two and extra, and n random values, all inside [lo, hi]."""
    rng = np.random.default_rng(seed)
    vs = {lo, hi, 0, 1, -1}
    for k in range(64):
        for d in (-1, 0, 1):
            vs |= {(1 << k) + d, -(1 << k) + d}
    for x in extra:
        for d in (-1, 0, 1):
            vs.add(x + d)
    vs |= {int(lo + (hi - lo) * f) for f in rng.random(n)}
    vs |= {int(x) for x in rng.integers(max(lo, -1000), min(hi, 1000) + 1, size=n)}
    out = sorted(v for v in vs if lo <= v <= hi)
    assert out and all(lo <= v <= hi for v in out)          # the gadget's input range
    return out


@native
@pytest.mark.parametrize("s,lo,hi", [(1, -5000, 5000), (8, -(1 << 40), 1 << 40), (16, -(1 << 45), 0),
                                     (24, 0, 1 << 61), (34, 0, 1 << 60)])
def test_rshr(runner, tmp_path, s, lo, hi):
    xs = edges(lo, hi, extra=[k << (s - 1) for k in range(-9, 10)])
    got, _ = run_gadget(runner, tmp_path, f"rshr {s} {lo} {hi}", [[x] for x in xs])
    assert [g[0] for g in got] == [int(R.rshr(x, s)) for x in xs]


@native
def test_rshr_clamp(runner, tmp_path):
    s, lim, lo, hi = 20, H.QKV_MAX, -(1 << 55), 1 << 55
    xs = edges(lo, hi, extra=[lim << s, -(lim << s), (lim << s) + (1 << 19), -(lim << s) - (1 << 19)])
    got, _ = run_gadget(runner, tmp_path, f"rshr_clamp {s} {lim} {lo} {hi}", [[x] for x in xs])
    assert [g[0] for g in got] == [int(np.clip(R.rshr(x, s), -lim, lim)) for x in xs]


@native
def test_clamp(runner, tmp_path):
    xs = edges(-(1 << 40), 1 << 40, extra=[I32MAX, -I32MAX])
    got, _ = run_gadget(runner, tmp_path, f"clamp {-I32MAX} {I32MAX} {-(1 << 40)} {1 << 40}", [[x] for x in xs])
    assert [g[0] for g in got] == [int(B.satc(x)) for x in xs]


@native
def test_divk(runner, tmp_path):
    xs = edges(-(1 << 33), 1 << 33, extra=[127 * k for k in range(-5, 6)])
    got, _ = run_gadget(runner, tmp_path, f"divk 127 {-(1 << 33)} {1 << 33}", [[x] for x in xs])
    assert got == [[x // 127, x % 127] for x in xs]


@native
def test_lin_rescale(runner, tmp_path):
    """lin's per-row scale multiply and rounding, with o's real row scale range and quant's unit bound."""
    e, s2, lim = 104029440, 16, I32MAX
    amax, accmax = (I32MAX << 8) // 127, 127 * 127 * 768
    rng = np.random.default_rng(1)
    rows = [[a, b] for a in (0, 1, -1, accmax, -accmax, 4096, -4096) for b in (0, 1, 2 ** 24, amax, amax - 1)]
    rows += [[int(rng.integers(-accmax, accmax + 1)), int(rng.integers(0, amax + 1))] for _ in range(300)]
    rows += [[int(rng.integers(-3000, 3000)), int(rng.integers(0, 1 << 26))] for _ in range(300)]
    assert all(abs(a) <= accmax and 0 <= b <= amax for a, b in rows)
    got, _ = run_gadget(runner, tmp_path, f"scale {e} {s2} {lim} {amax} {accmax}", rows)
    want = [int(np.clip(R.rshr(a * int(R.rshr(b * e, 24)), s2), -lim, lim)) for a, b in rows]
    assert [g[0] for g in got] == want


@native
def test_rdiv_softmax(runner, tmp_path):
    """The softmax's rounded division p = ((e << 15) + (S >> 1)) // S with 0 <= e <= S (Lean rdivp_le: p <= 2^15)
    and S >= iexp(0) (row_sum_bounds), over up to 1024 keys."""
    smin, smax = int(R.iexp(0)), 1024 * int(R.iexp(0))
    rng = np.random.default_rng(2)
    rows = []
    for S in [smin, smin + 1, 1 << 30, smax, smax - 1] + [int(x) for x in rng.integers(smin, smax, 40)]:
        for e in [0, 1, S, S - 1, S // 2, smin] + [int(x) for x in rng.integers(0, S + 1, 6)]:
            if 0 <= e <= S:
                rows.append([e << 15, S])
    assert all(0 <= n <= (d << 15) and smin <= d <= smax for n, d in rows)
    got, _ = run_gadget(runner, tmp_path, f"rdiv {smax << 15} {smin} {smax} {1 << 15}", rows)
    assert [g[0] for g in got] == [(n + (d >> 1)) // d for n, d in rows]


@native
def test_rdivs(runner, tmp_path):
    xs = edges(-(1 << 50), 1 << 50, extra=[63, -63, 64, -64, 127 * 5 + 63])
    got, _ = run_gadget(runner, tmp_path, f"rdivs 127 {-(1 << 50)} {1 << 50}", [[x] for x in xs])
    assert [g[0] for g in got] == [int(B.rdivs(x, 127)) for x in xs]


@native
def test_isqrt(runner, tmp_path):
    amax = (1 << 62) - 1
    sq = [k * k for k in (1, 2, 3, 1 << 15, (1 << 20) + 7, (1 << 31) - 1, 3037000499)]
    xs = edges(0, amax, extra=sq)
    got, _ = run_gadget(runner, tmp_path, f"isqrt {amax}", [[x] for x in xs])
    assert [g[0] for g in got] == [int(R.isqrt(x)) for x in xs]


@native
@pytest.mark.parametrize("lean", [1, 0])
def test_iexp(runner, tmp_path, lean):
    """iexp on d in [-2^40, 0]: with the Lean cutoff (iexp_eq_zero: 0 once -d >= 1408206) and without it (the
    code's own z > 40)."""
    dmax = 1 << 40
    xs = edges(-dmax, 0, extra=[-k * R.LN2_S for k in range(45)] + [-1408206, -1862466])
    got, log = run_gadget(runner, tmp_path, f"iexp {lean} {dmax}", [[x] for x in xs])
    assert [g[0] for g in got] == [int(R.iexp(x)) for x in xs]


@native
def test_quant(runner, tmp_path):
    n = 16
    rng = np.random.default_rng(3)
    rows = [[0] * n, [1] + [0] * (n - 1), [I32MAX] * n, [-I32MAX] + [1] * (n - 1), list(range(-8, 8))]
    rows += [list(rng.integers(-I32MAX, I32MAX + 1, n)) for _ in range(40)]
    rows += [list(rng.integers(-200, 200, n)) for _ in range(40)]
    got, _ = run_gadget(runner, tmp_path, f"quant {n}", rows)
    q, a = H.quant(np.array(rows, dtype=I64))
    assert got == [list(map(int, qq)) + [int(aa)] for qq, aa in zip(q, a)]


@native
@pytest.mark.parametrize("lean", [1, 0])
def test_softmax(runner, tmp_path, lean):
    """One query's integer softmax over 8 keys (scores in +-2^36, as rshr(q.k isq, 23) can be): iexp(S - max S), the
    sum, and p = ((e << 15) + (Ss >> 1)) // Ss, with the Lean bounds (Ss >= iexp(0), p <= 2^15) and without."""
    n, smax = 8, 1 << 36
    rng = np.random.default_rng(6)
    rows = [[0] * n, [smax] * n, [-smax] * n, [smax] + [-smax] * (n - 1), [k * R.LN2_S for k in range(n)],
            [-k * 200000 for k in range(n)], [1408206 - k for k in range(n)]]
    rows += [list(rng.integers(-smax, smax + 1, n)) for _ in range(20)]
    rows += [list(rng.integers(-3000000, 3000000, n)) for _ in range(40)]
    got, log = run_gadget(runner, tmp_path, f"softmax {lean} {n} {smax}", rows)
    S = np.array(rows, dtype=I64)
    e = R.iexp(S - S.max(axis=1, keepdims=True))
    Ss = e.sum(axis=1, keepdims=True)
    assert got == (((e << 15) + (Ss >> 1)) // Ss).tolist()


@native
def test_inorm(runner, tmp_path):
    """The fused RMSNorm + int8 quantizer (tern/intref_train.py inorm) with gains of next6's range, including rows that
    need every shift s = 0..7 and the all-zero row."""
    from tern import intref_train as RT
    n = 24
    rng = np.random.default_rng(7)
    g = rng.integers(-1375, 29725, n)
    rows = [[0] * n, [1] + [0] * (n - 1), [I32MAX] + [0] * (n - 1), [-I32MAX] * n]
    rows += [[min((1 << (23 + s)) + 5, I32MAX)] + list(rng.integers(-1000, 1000, n - 1)) for s in range(9)]
    rows += [list(rng.integers(-I32MAX, I32MAX + 1, n)) for _ in range(15)]
    rows += [list(rng.integers(-(1 << 20), 1 << 20, n)) for _ in range(15)]
    got, log = run_gadget(runner, tmp_path, f"inorm {n} {n} " + " ".join(map(str, g)), rows)
    q, a, _ = RT.inorm(np.array(rows, dtype=I64), g, n)
    assert got == [list(map(int, qq)) + [int(aa)] for qq, aa in zip(q, a)]


class _CodesCfg:
    def __init__(self, F, CQ):
        self.F, self.CQ = F, CQ


@native
def test_codes(runner, tmp_path):
    F, CQ = 8, 45
    rng = np.random.default_rng(4)
    rows = [[0] * (2 * F), [H.P_MAX] * (2 * F), [-H.P_MAX] + [0] * (2 * F - 1), list(range(-F, F))]
    rows += [list(rng.integers(-H.P_MAX, H.P_MAX + 1, 2 * F)) for _ in range(30)]
    rows += [list(rng.integers(-50, 50, 2 * F)) for _ in range(30)]
    got, _ = run_gadget(runner, tmp_path, f"codes {F} {CQ}", rows)
    c8, ac, _ = H.codes(np.array(rows, dtype=I64), _CodesCfg(F, CQ))
    assert got == [list(map(int, a)) + list(map(int, b)) for a, b in zip(c8, ac)]


# ------------------------------------------------------------------ runs/next6: real weights and activations

need_next6 = pytest.mark.skipif(not (CKPT / "0.o.npy").exists() or not (DATA / "next-pile" / "valid.bin").exists(),
                                reason="needs runs/next6/step_198400 and data/next-pile")


def layer0_trace(T=8, start=4096):
    """Layer 0 of runs/next6 on T tokens of next-pile's validation set, through the spec's own decoder
    (tern/intref_hybrid_decode.py, a 1-layer copy of the checkpoint with the window's embedding rows): the inputs
    and outputs of every H.lin and H.cube call, recorded."""
    from tern import intref_hybrid_decode as HD
    tok = np.fromfile(DATA / "next-pile" / "valid.bin", dtype=np.uint32)[start:start + T].astype(I64)
    cfg = H.Cfg.load(str(NEXT6))
    uniq, inv = np.unique(tok, return_inverse=True)
    small = H.Cfg(len(uniq), cfg.D, 1, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, 0, cfg.D0, 0)
    par = {}
    E = np.load(CKPT / "E.npy", mmap_mode="r")
    Ee = np.load(CKPT / "E.e.npy")
    par["E"], par["E.e"] = np.asarray(E[uniq], I64), Ee[uniq].astype(I64)
    for n in ("qkv", "o", "xy", "C"):
        par[f"0.{n}"] = np.load(CKPT / f"0.{n}.npy").astype(I64)
        par[f"0.{n}.e"] = np.load(CKPT / f"0.{n}.e.npy").astype(I64)
    for n in ("0.ga", "0.gm", "gf"):
        par[n] = np.load(CKPT / f"{n}.npy").astype(I64)
    yarn, t0 = HD.rope_of(str(CKPT))
    dec = HD.Decoder(small, par, rows=1, tmax=T, qlevels=HD.qlevels_of(str(CKPT)), yarn=yarn, yarn_t0=t0)
    rec = {"lin": [], "cube": [], "x0": H.embed(H.w8(par["E"]), par["E.e"], inv)}
    lin0, cube0 = H.lin, H.cube

    def lin(q8, a, W8, e, s2, lim, res=None):
        y = lin0(q8, a, W8, e, s2, lim, res)
        rec["lin"].append((q8.copy(), np.asarray(a).copy(), None if res is None else np.asarray(res).copy(), y.copy(),
                           len(e)))
        return y

    def cube(xy, axy, C8, eC, xm, cfg_, thr=None):
        y = cube0(xy, axy, C8, eC, xm, cfg_, thr)
        rec["cube"].append((np.asarray(xm).copy(), y.copy()))
        return y

    H.lin, H.cube = lin, cube
    try:
        for t in inv:
            dec.step([int(t)])
    finally:
        H.lin, H.cube = lin0, cube0
    return rec


@pytest.fixture(scope="module")
def trace():
    return layer0_trace()


@native
@need_next6
def test_lin_o_next6(runner, tmp_path, trace):
    """Layer 0's o projection (768 x 768) with the residual add, on 8 positions: the wire net's outputs are the
    spec's bit for bit."""
    calls = [c for c in trace["lin"] if c[4] == 768 and c[2] is not None]       # lin(o8, a_o, Wo, e, 16, I32MAX, res=x)
    assert len(calls) == 8
    rows = [list(map(int, q[0])) + [int(a[0])] + list(map(int, r[0])) for q, a, r, _, _ in calls]
    amax = (I32MAX << 8) // 127                  # a_o = (m << 8) // 127 with m <= 2^31 - 1
    assert all(0 <= row[768] <= amax and max(map(abs, row[:768])) <= 127 for row in rows)
    inp, out = tmp_path / "in.txt", tmp_path / "out.txt"
    inp.write_text("".join(" ".join(map(str, row)) + "\n" for row in rows))
    log = run(runner, "lin", CKPT, "0.o", 16, I32MAX, 1, inp, amax, out)
    print(log)
    got = [[int(t) for t in line.split()] for line in out.read_text().splitlines()]
    assert got == [list(map(int, y[0])) for _, _, _, y, _ in calls]


@native
@need_next6
def test_ffn_next6(runner, tmp_path, trace):
    """Layer 0's triadic FFN (norm, xy projection, codes, the 6400 pair products, the 768 x 6400 cube, residual)
    for one token at a time, on 8 positions: bit for bit."""
    calls = trace["cube"]
    assert len(calls) == 8
    inp, out = tmp_path / "in.txt", tmp_path / "out.txt"
    inp.write_text("".join(" ".join(map(str, xm[0])) + "\n" for xm, _ in calls))
    log = run(runner, "ffn", CKPT, 0, inp, out, 768, 45)
    print(log)
    got = [[int(t) for t in line.split()] for line in out.read_text().splitlines()]
    assert got == [list(map(int, y[0])) for _, y in calls]


@native
@need_next6
def test_block_next6(runner, tmp_path, trace):
    """Layer 0 of next6 as one net for the last of 8 positions: the norm, q / k / v of every position (YaRN RoPE, K / V
    and the query on 4 levels), the attention of the last query over the 8 keys (8 heads: scores, iexp, the integer
    softmax, the weighted values), quant, o with the residual, and the FFN: the residual stream after the block, bit
    for bit."""
    from tern import intref_hybrid_decode as HD
    T = 8
    cfg = H.Cfg.load(str(NEXT6))
    yarn, t0 = HD.rope_of(str(CKPT))
    tk, tq = H.rope_tables(T, cfg.DH, t0, yarn)
    tables = tmp_path / "rope.npy"
    np.save(tables, np.stack([tk.reshape(-1), tq.reshape(-1)]).astype(I64))
    inp, out = tmp_path / "in.txt", tmp_path / "out.txt"
    inp.write_text(" ".join(map(str, trace["x0"].reshape(-1))) + "\n")
    log = run(runner, "block", CKPT, 0, tables, inp, out, cfg.D0, cfg.CQ, HD.qlevels_of(str(CKPT)), 1, "-", cfg.H,
              cfg.KVQ, T)
    print(log)
    got = [int(t) for t in out.read_text().split()]
    assert got == list(map(int, trace["cube"][T - 1][1][0]))


TINY = (81, 32, 2, 2, 6, 4, 2, 8, 45, 0, 0, 9)   # V D NL H F KVQ B T CQ DI D0 NG: next6's options at d32, 2 layers


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A d32 2-layer hybrid with next6's features (trit E, two-level head 9 x 9, queries and K / V on 4 levels, CQ 45,
    YaRN tables) after 3 steps of the spec's trainer on random tokens, saved as a checkpoint."""
    from grow import core as G
    from tern import intref_head2 as H2
    from test_grow import float_params
    rng = np.random.default_rng(0)
    cfg = H.Cfg(*TINY)
    groups = H2.balanced_groups(cfg.V, cfg.NG)
    par = H.from_float(cfg, float_params(TINY, rng), groups=groups)
    par["E"], par["E.e"] = H.ternarize_rows(par["E"], par["E.e"])
    tr = H.Trainer(cfg, par, seed=0, steps=20, warmup=2, groups=groups, etrit=1, qlevels=4, yarn=16, yarn_t0=8)
    for _ in range(3):
        w = rng.integers(0, cfg.V, (cfg.N + 1,))
        tr.step(w[:-1], w[1:])
    step = tmp_path_factory.mktemp("tiny") / "run" / "step_00003"
    G.save_trainer(tr, step)
    return step


@native
def test_tiny_model(runner, tmp_path, tiny):
    """A whole model as one net: token ids in, every position's 81 logits and 9 group logits out (embedding lookup, 2
    blocks with causal attention over 8 positions, final norm, trit head, group scorer), equal to the spec decoder's."""
    from tern import intref_hybrid_decode as HD
    cfg, par = HD.load_params(str(tiny))
    T = cfg.T
    yarn, t0 = cfg.yarn
    assert (yarn, t0) == (16, 8) and cfg.qlevels == 4
    tk, tq = H.rope_tables(T, cfg.DH, t0, yarn)
    tables = tmp_path / "rope.npy"
    np.save(tables, np.stack([tk.reshape(-1), tq.reshape(-1)]).astype(I64))
    rng = np.random.default_rng(5)
    wins = [rng.integers(0, cfg.V, T) for _ in range(3)] + [np.zeros(T, I64), np.full(T, cfg.V - 1)]
    want = []
    for w in wins:
        dec = HD.Decoder(cfg, par, rows=1, tmax=T, qlevels=cfg.qlevels, yarn=yarn, yarn_t0=t0)
        row = []
        for t in w:
            lg = dec.step([int(t)])
            row += list(map(int, lg[0])) + list(map(int, dec.gl[0]))
        want.append(row)
    inp, out = tmp_path / "in.txt", tmp_path / "out.txt"
    inp.write_text("".join(" ".join(map(str, w)) + "\n" for w in wins))
    log = run(runner, "model", tiny, tables, inp, out)
    print(log)
    got = [[int(t) for t in line.split()] for line in out.read_text().splitlines()]
    assert got == want


def tern_test(*flags):
    r = subprocess.run(["nice", sys.executable, "-m", "tern.test", *flags, str(WIRE / "test_wgad.tern")],
                       capture_output=True, text=True, timeout=900, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


@native
def test_wgad_tern_compiled():
    """The gadgets against plain-tern transcriptions of the spec, every input of small ranges (compiled)."""
    assert "6 passed, 0 failed" in tern_test("--compiled")


def test_wgad_tern_interpreted():
    """The same in the interpreter (the clamp test only: the whole file takes 4 minutes interpreted)."""
    assert "1 passed, 0 failed" in tern_test("-k", "test_rshr_clamp")
