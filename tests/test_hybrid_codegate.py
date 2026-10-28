"""The sparse gate on the triadic FFN's codes (the trainer's codegate=topk:K | relu, codegate_pos=post | pre;
docs/next_pretraining.md "Sparse gate on the FFN codes"): per half-row of the code projections p keep the K largest |p|
(equal values in index order) or p > 0, after the l2norm (post: c8 := 0 off the kept coordinates) or before it (pre: p
:= 0 there, the codes of the gated p); the backward only through the kept coordinates. The spec
(tern/intref_hybrid.py gated_codes / codes_bwd, Trainer(codegate=)); off is today's integers bit for bit; the trainer
(the CPU tensor code, the kernels' simulation, compiled CPU) against the spec bit for bit; a run keeps the gate in
RUN/codegate.npy, read on a resume and by eval. CPU only (no Metal run here)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern import target
from tern.compiler import build

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "hybrid_int_train.tern"
GEN = ROOT / "examples" / "hybrid_int_gen.tern"
needs_compiled = pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs clang on Apple Silicon")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_hybrid_int import make_dir, check_state, lines_of, run  # noqa: E402
from test_hybrid_qtrain import reference, trainer  # noqa: E402

TOPK3_POST, TOPK2_POST, RELU_PRE, TOPK3_PRE, RELU_POST = [1, 3, 0], [1, 2, 0], [2, 0, 1], [1, 3, 1], [2, 0, 0]
POLY_PRE, POLY_POST = [3, 128, 1], [3, -77, 0]          # poly:0.5 (pre, the default), poly:-0.3 post (A8 -77)
LEAKY = [4, 0, 1]                                       # leaky (pre only)


# ---------------------------------------------------------------- the spec

def test_parse():
    assert IH.parse_codegate("") == [0, 0, 0] and IH.parse_codegate("off") == [0, 0, 0]
    assert IH.parse_codegate("topk:40") == [1, 40, 0] and IH.parse_codegate("topk:20", "pre") == [1, 20, 1]
    assert IH.parse_codegate("relu", "pre") == [2, 0, 1]
    assert IH.parse_codegate("poly") == [3, 128, 1] and IH.parse_codegate("poly:0.5") == [3, 128, 1]
    assert IH.parse_codegate("poly:-0.3", "post") == [3, -77, 0] and IH.parse_codegate("poly:2") == [3, 512, 1]
    assert IH.parse_q8("0.001953125") == 1 and IH.parse_q8(".25") == 64 and IH.parse_q8("-1.5") == -384
    assert IH.parse_codegate("leaky") == [4, 0, 1]
    with pytest.raises(AssertionError):
        IH.parse_codegate("poly:0")
    with pytest.raises(AssertionError):
        IH.parse_codegate("leaky", "post")
    assert [IH.ramp_u(t, 4, 10) for t in (1, 11, 12, 13, 15, 99)] == [0, 0, 16384, 32768, 65536, 65536]
    assert IH.ramp_u(5, 0, 0) == 65536


def test_strength_ends():
    """The strength U: 0 is no gate bit for bit (poly pre / post, leaky: the codes and the backward); leaky at U = 2^16
    is relu pre bit for bit; leaky between: g = p where p > 0, (1 - U / 2^16) p else, the backward the same factor."""
    cfg = IH.Cfg(70, 32, 1, 2, 8, 4, 1, 4)
    rng = np.random.default_rng(5)
    p = rng.integers(-50000, 50000, (6, 16)).astype(np.int64)
    dxy = rng.integers(-2 ** 26, 2 ** 26, (6, 64)).astype(np.int64)
    off = IH.gated_codes(p, cfg, None)
    doff = IH.codes_bwd(dxy, *off[1:3], p, off[3], cfg)
    for gate in ([3, 128, 1, 0], [3, -77, 0, 0], [4, 0, 1, 0]):
        g = IH.gated_codes(p, cfg, gate)
        assert all(np.array_equal(a, b) for a, b in zip(g, off)), gate
        assert np.array_equal(IH.codes_bwd(dxy, *g[1:3], g[0], g[3], cfg, gate, p0=p), doff), gate
    lk, rl = IH.gated_codes(p, cfg, LEAKY), IH.gated_codes(p, cfg, RELU_PRE)
    assert all(np.array_equal(a, b) for a, b in zip(lk, rl))
    assert np.array_equal(IH.codes_bwd(dxy, *lk[1:3], lk[0], lk[3], cfg, LEAKY),
                          IH.codes_bwd(dxy, *rl[1:3], rl[0], rl[3], cfg, RELU_PRE))
    g = IH.gated_codes(p, cfg, [4, 0, 1, 16384])[0]
    assert np.array_equal(g[p > 0], p[p > 0]) and np.abs(g[p <= 0] - 0.75 * p[p <= 0]).max() <= 1
    d = rng.integers(-2 ** 24, 2 ** 24, p.shape).astype(np.int64)
    db = IH.leaky_bwd(d, g, 16384)
    assert np.array_equal(db[g > 0], d[g > 0]) and np.abs(db[g <= 0] - 0.75 * d[g <= 0]).max() <= 1


def float_poly(p, F, a):
    """g(p) = p + a sqrt(F) p^2 / n0 per half in floats, and the transposed Jacobian's product J^T dg (full: through
    n0 too; else the diagonal at c = p / n0, post's factor)."""
    def g(p):
        out = np.zeros(p.shape)
        for h in range(2):
            P = p[:, h * F:(h + 1) * F]
            out[:, h * F:(h + 1) * F] = P + a * np.sqrt(F) * P * P / np.sqrt((P * P).sum(-1, keepdims=True))
        return out

    def jt(p, dg, full):
        out = np.zeros(p.shape)
        k = a * np.sqrt(F)
        for h in range(2):
            P, d = p[:, h * F:(h + 1) * F], dg[:, h * F:(h + 1) * F]
            c = P / np.sqrt((P * P).sum(-1, keepdims=True))
            out[:, h * F:(h + 1) * F] = d * (1 + 2 * k * c) - (k * c * (d * c * c).sum(-1, keepdims=True) if full else 0)
        return out
    return g, jt


def test_poly_spec():
    """poly:A: g = p + a p^2 / s, s the half's RMS (n0 / sqrt F): the integers within 2^-16 of the float function,
    scale-free (g(4p) = 4 g(p) up to rounding), pre = the codes of g, post = c8 / ac of g over the raw norm (the code is
    g / n0); poly_bwd = the float Jacobian (full: through s as well)."""
    cfg = IH.Cfg(70, 32, 1, 2, 8, 4, 1, 4)
    rng = np.random.default_rng(3)
    p = rng.integers(-50000, 50000, (6, 16)).astype(np.int64)
    for a8 in (128, -77, 512):
        g, n0 = IH.poly_g(p, cfg, a8)
        fg, jt = float_poly(p.astype(float), 8, a8 / 256)
        assert np.abs(g - fg(p.astype(float))).max() <= np.abs(g).max() * 2 ** -16
        g4, _ = IH.poly_g(4 * p, cfg, a8)
        assert np.abs(g4 - 4 * g).max() <= 8
        assert np.array_equal(n0, IH.codes(p, cfg)[2])
        pp, c8, ac, n = IH.gated_codes(p, cfg, [3, a8, 1])
        assert np.array_equal(pp, g) and all(np.array_equal(x, y) for x, y in zip((c8, ac, n), IH.codes(g, cfg)))
        pp, c8, ac, n = IH.gated_codes(p, cfg, [3, a8, 0])
        assert np.array_equal(pp, p) and np.array_equal(n, n0)
        real = c8 * np.repeat(ac, 8, axis=1) / 2.0 ** 32
        assert np.abs(real - g / np.repeat(n0, 8, axis=1)).max() < 0.02
        dg = rng.integers(-2 ** 24, 2 ** 24, p.shape).astype(np.int64)
        for full in (False, True):
            want = jt(p.astype(float), dg.astype(float), full)
            assert np.abs(IH.poly_bwd(dg, p, 8, a8, full) - want).max() <= np.abs(want).max() * 2 ** -16


def test_poly_backward_is_the_derivative():
    """codes_bwd through poly (pre and post) against central differences of the float function it differentiates:
    the codes (pre: l2norm(g(p)); post: g(p) / |p|) per half, their pair code contracted with dXY; within 2% (the
    integer backward reads the int8 codes)."""
    cfg = IH.Cfg(70, 32, 1, 2, 8, 4, 1, 4)
    rng = np.random.default_rng(4)
    p = rng.integers(-2 ** 22, 2 ** 22, (1, 16)).astype(np.int64)
    dxy = rng.integers(-2 ** 20, 2 ** 20, (1, 64)).astype(np.int64)

    def f(q, a, pre):
        hs = []
        for h in range(2):
            P = q[h * 8:(h + 1) * 8]
            n = np.sqrt((P * P).sum())
            g = P + a * np.sqrt(8) * P * P / n
            hs.append(g / np.sqrt((g * g).sum()) if pre else g / n)
        return float((np.outer(hs[0], hs[1]).reshape(-1) * dxy[0]).sum())

    for gate in ([3, 128, 1], [3, 128, 0], [3, -77, 1], [3, 300, 0]):
        pp, c8, ac, n = IH.gated_codes(p, cfg, gate)
        dp = IH.codes_bwd(dxy, c8, ac, pp, n, cfg, gate, p0=p)[0].astype(float)
        q, h = p[0].astype(float), 1.0
        fd = np.array([(f(q + h * e, gate[1] / 256, gate[2] == 1) - f(q - h * e, gate[1] / 256, gate[2] == 1)) / (2 * h)
                       for e in np.eye(16)])
        assert np.abs(dp / np.abs(dp).max() - fd / np.abs(fd).max()).max() < 0.02, gate


def test_gated_codes():
    """off: codes(p); topk post: the K largest |p| of each half keep their codes (ties in index order), the units
    unchanged; pre: p zeroed off the kept ones, the codes (and the l2norm) of the gated p; relu: p > 0."""
    cfg = IH.Cfg(70, 32, 1, 2, 8, 4, 1, 4)
    rng = np.random.default_rng(1)
    p = rng.integers(-5000, 5000, (6, 16)).astype(np.int64)
    p[0, :4] = [7, -7, 7, 1]             # ties: index order
    base = IH.codes(p, cfg)
    off = IH.gated_codes(p, cfg, None)
    assert all(np.array_equal(a, b) for a, b in zip(off, (p,) + base))
    assert all(np.array_equal(a, b) for a, b in zip(IH.gated_codes(p, cfg, [0, 0, 0]), off))
    pp, c8, ac, n = IH.gated_codes(p, cfg, [1, 3, 0])
    assert np.array_equal(pp, p) and np.array_equal(ac, base[1]) and np.array_equal(n, base[2])
    for h in range(2):
        a = np.abs(p[:, h * 8:(h + 1) * 8])
        keep = np.zeros(a.shape, bool)
        for r in range(len(a)):
            keep[r, sorted(range(8), key=lambda j: (-a[r, j], j))[:3]] = True
        assert np.array_equal(c8[:, h * 8:(h + 1) * 8], np.where(keep, base[0][:, h * 8:(h + 1) * 8], 0))
    pp, c8, ac, n = IH.gated_codes(p, cfg, [1, 3, 1])
    assert ((pp != 0).reshape(6, 2, 8).sum(-1) <= 3).all()
    assert all(np.array_equal(a, b) for a, b in zip((c8, ac, n), IH.codes(pp, cfg)))
    pp, c8, _, _ = IH.gated_codes(p, cfg, [2, 0, 1])
    assert np.array_equal(pp, np.maximum(p, 0)) and (c8 >= 0).all()
    _, c8, _, n = IH.gated_codes(p, cfg, [2, 0, 0])
    assert np.array_equal(c8, np.maximum(base[0], 0)) and np.array_equal(n, base[2])


def test_backward_through_kept():
    """codes_bwd with the gate: post = the plain l2norm backward of dc masked where c8 = 0; pre = the plain backward
    at the gated p, masked where it is 0; off = codes_bwd as before."""
    cfg = IH.Cfg(70, 32, 1, 2, 8, 4, 1, 4)
    rng = np.random.default_rng(2)
    p = rng.integers(-50000, 50000, (5, 16)).astype(np.int64)
    dxy = rng.integers(-2 ** 26, 2 ** 26, (5, 64)).astype(np.int64)
    c8, ac, n = IH.codes(p, cfg)
    assert np.array_equal(IH.codes_bwd(dxy, c8, ac, p, n, cfg), IH.codes_bwd(dxy, c8, ac, p, n, cfg, [0, 0, 0]))
    pp, g8, gac, gn = IH.gated_codes(p, cfg, [1, 3, 1])
    dp = IH.codes_bwd(dxy, g8, gac, pp, gn, cfg, [1, 3, 1])
    assert np.array_equal(dp, np.where(pp != 0, IH.codes_bwd(dxy, g8, gac, pp, gn, cfg), 0))
    assert (dp[pp == 0] == 0).all() and (dp[pp != 0] != 0).any()
    pp, g8, gac, gn = IH.gated_codes(p, cfg, [1, 3, 0])
    dp = IH.codes_bwd(dxy, g8, gac, pp, gn, cfg, [1, 3, 0])
    assert not np.array_equal(dp, IH.codes_bwd(dxy, g8, gac, pp, gn, cfg))
    assert (dp[g8 == 0] != 0).any()      # (post: the dropped coordinates still move through the l2norm's mean)


def test_off_is_today_and_gates_train(tmp_path):
    """Trainer(codegate=None / [0, 0, 0]) steps as before; each gate steps differently, and recompute = stored."""
    d = make_dir(tmp_path / "m", cfg=[70, 32, 1, 2, 6, 4, 2, 40], batches=2, seed=31)
    a = reference(d, 2, 10, 2)
    z = reference(d, 2, 10, 2, codegate=[0, 0, 0])
    assert a[0] == z[0] and all(np.array_equal(a[1][k], z[1][k]) for k in a[1])
    seen = {tuple(a[0])}
    for g in (TOPK3_POST, TOPK2_POST, RELU_PRE, TOPK3_PRE, POLY_PRE, POLY_POST):
        b = reference(d, 2, 10, 2, codegate=g)
        assert tuple(b[0]) not in seen, g
        seen.add(tuple(b[0]))
    for g in (RELU_PRE, POLY_PRE):
        b = reference(d, 2, 10, 2, codegate=g)
        c = reference(d, 2, 10, 2, codegate=g, attn="recompute", attn_chunk=32)
        assert b[0] == c[0]


def test_ramp_trainer(tmp_path):
    """Trainer(codegate_ramp=(R, t0)): U = ramp_u(t) per step. Its first step is no gate's (U = 0), then it differs;
    a constant U = 0 trains as no gate; leaky trains as relu pre; poly with a ramp reaches the unramped gate's
    integers' update rule (steps after the ramp use U = 2^16: the same forward as poly on the same parameters)."""
    d = make_dir(tmp_path / "m", cfg=[70, 32, 1, 2, 6, 4, 2, 40], batches=2, seed=38)
    a = reference(d, 3, 10, 2)
    for g in ([3, 128, 1, 0], [4, 0, 1, 0]):
        b = reference(d, 3, 10, 2, codegate=g)
        assert b[0] == a[0] and all(np.array_equal(a[1][k], b[1][k]) for k in a[1]), g
    lk, rl = reference(d, 3, 10, 2, codegate=LEAKY), reference(d, 3, 10, 2, codegate=RELU_PRE)
    assert lk[0] == rl[0] and all(np.array_equal(lk[1][k], rl[1][k]) for k in lk[1])
    for g in (POLY_PRE, LEAKY):
        r = reference(d, 3, 10, 2, codegate=g, codegate_ramp=(2, 0))
        assert r[0][0] == a[0][0] and r[0][1] != a[0][1], g
        full = reference(d, 3, 10, 2, codegate=g)
        assert r[0][1] != full[0][1], g
    tr = trainer(d, codegate=POLY_PRE, codegate_ramp=(2, 0))
    toks, tgts = np.load(d / "tok.npy"), np.load(d / "tgt.npy")
    for s in range(3):
        tr.step(toks[s % 2], tgts[s % 2])
    assert tr.codegate == POLY_PRE + [65536]
    f1 = tr.forward(toks[0], tgts[0])
    tr.codegate = list(POLY_PRE)
    assert np.array_equal(tr.forward(toks[0], tgts[0])["logits"], f1["logits"])


def test_topk_all_is_off_post(tmp_path):
    """topk:F post keeps every coordinate: the same integers as no gate (dc is masked only where c8 is 0 already,
    whose dc reaches nothing but the l2norm's mean: the step lines may differ there, so compare the forward)."""
    d = make_dir(tmp_path / "m", cfg=[70, 32, 1, 2, 6, 4, 2, 40], batches=1, seed=32)
    tok, tgt = np.load(d / "tok.npy")[0], np.load(d / "tgt.npy")[0]
    f0 = trainer(d).forward(tok, tgt)
    f1 = trainer(d, codegate=[1, 6, 0]).forward(tok, tgt)
    assert np.array_equal(f0["logits"], f1["logits"]) and np.array_equal(f0["loss"], f1["loss"])


# ---------------------------------------------------------------- the trainer in the interpreter

def steps_cmd(d, steps, extra):
    return [sys.executable, "-m", "tern", str(PROG), "steps", str(d), str(steps), "10", "2", "0", str(IH.LR)] + extra


SIM = [("cpu", ["codegate=topk:3"], TOPK3_POST),
       ("cpu", ["codegate=relu", "codegate_pos=pre"], RELU_PRE),
       ("cpu", ["codegate=topk:2", "codegate_pos=pre"], [1, 2, 1]),
       ("cpu", ["codegate=relu"], RELU_POST),
       ("cpu", ["codegate=off"], None),
       ("cpu", ["codegate=poly"], POLY_PRE),
       ("cpu", ["codegate=poly:-0.3", "codegate_pos=post"], POLY_POST),
       ("gpu", ["codegate=topk:3"], TOPK3_POST),
       ("gpu", ["codegate=relu", "codegate_pos=pre"], RELU_PRE),
       ("gpu", ["codegate=topk:2", "codegate_pos=pre"], [1, 2, 1]),
       ("gpu", ["codegate=poly:0.5"], POLY_PRE),
       ("gpu", ["codegate=poly:-0.3", "codegate_pos=post"], POLY_POST)]


@pytest.mark.parametrize("device,extra,gate", SIM,
                         ids=["cpu-top3", "cpu-relu-pre", "cpu-top2-pre", "cpu-relu", "cpu-off", "cpu-poly-pre",
                              "cpu-poly-post", "sim-top3", "sim-relu-pre", "sim-top2-pre", "sim-poly-pre",
                              "sim-poly-post"])
def test_interpreter_matches_reference(tmp_path, device, extra, gate):
    """codegate= in the tensor code and in the kernels' simulation (TERN_DEVICE=gpu in the interpreter: no GPU): 2
    steps, the step lines and every state array equal the spec's."""
    d = make_dir(tmp_path / "m", cfg=[70, 32, 2, 2, 6, 4, 2, 40], batches=2, seed=33)
    lines, state = reference(d, 2, 10, 2, codegate=gate)
    out = run(steps_cmd(d, 2, extra), {"TERN_DEVICE": device, "TERN_NO_GPU": "1"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


# ---------------------------------------------------------------- compiled (CPU)

@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not target.RUNS_COMPILED:
        pytest.skip("needs clang on Apple Silicon")
    p = tmp_path_factory.mktemp("bin") / "hybrid_int_train"
    build(PROG.read_text(), p, PROG)
    return p


def cap(exe, t=300):
    return ["perl", "-e", f"alarm {t}; exec @ARGV", str(exe)]


CPU = {"TERN_DEVICE": "cpu", "TERN_NO_GPU": "1"}


RAMP = [("cpu", ["codegate=poly", "codegate_ramp=160"], POLY_PRE),
        ("cpu", ["codegate=leaky", "codegate_ramp=160"], LEAKY),
        ("cpu", ["codegate=leaky"], LEAKY),
        ("gpu", ["codegate=poly:-0.3", "codegate_pos=post", "codegate_ramp=160"], POLY_POST),
        ("gpu", ["codegate=leaky", "codegate_ramp=160"], LEAKY),
        ("gpu", ["codegate=leaky"], LEAKY)]


@pytest.mark.parametrize("device,extra,gate", RAMP,
                         ids=["cpu-poly-ramp", "cpu-leaky-ramp", "cpu-leaky", "sim-poly-post-ramp", "sim-leaky-ramp",
                              "sim-leaky"])
def test_interpreter_ramp_matches_reference(tmp_path, device, extra, gate):
    """codegate_ramp= (160 tokens: 2 steps of 2 x 40) and leaky in the tensor code and the kernels' simulation: 3
    steps (U 0, 1/2, 1) equal the spec's."""
    d = make_dir(tmp_path / "m", cfg=[70, 32, 2, 2, 6, 4, 2, 40], batches=2, seed=39)
    ramp = (2, 0) if any(e.startswith("codegate_ramp=") for e in extra) else None
    lines, state = reference(d, 3, 10, 2, codegate=gate, codegate_ramp=ramp)
    out = run(steps_cmd(d, 3, extra), {"TERN_DEVICE": device, "TERN_NO_GPU": "1"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_compiled
@pytest.mark.parametrize("extra,gate", [(["codegate=topk:3"], TOPK3_POST), (["codegate=relu", "codegate_pos=pre"], RELU_PRE),
                                        (["codegate=poly"], POLY_PRE),
                                        (["codegate=poly:-0.3", "codegate_pos=post"], POLY_POST)],
                         ids=["top3", "relu-pre", "poly-pre", "poly-post"])
def test_compiled_matches_reference(tmp_path, exe, extra, gate):
    d = make_dir(tmp_path / "m", cfg=[70, 32, 2, 2, 6, 4, 2, 40], batches=2, seed=34)
    lines, state = reference(d, 2, 10, 2, codegate=gate)
    out = run(cap(exe) + ["steps", str(d), "2", "10", "2", "0", str(IH.LR)] + extra, CPU)
    assert lines_of(out) == lines
    check_state(state, d / "tern")


needs_metal = pytest.mark.skipif(not target.METAL, reason="needs clang and Metal on Apple Silicon")


@needs_metal
@pytest.mark.parametrize("extra,gate,F", [(["codegate=poly"], POLY_PRE, 6),
                                          (["codegate=poly:-0.3", "codegate_pos=post"], POLY_POST, 6),
                                          (["codegate=poly"], POLY_PRE, 80),
                                          (["codegate=poly", "codegate_ramp=160"], POLY_PRE, 80),
                                          (["codegate=leaky", "codegate_ramp=160"], LEAKY, 80)],
                         ids=["poly-pre", "poly-post", "poly-pre-F80", "poly-ramp-F80", "leaky-ramp-F80"])
def test_metal_poly_matches_reference(tmp_path, exe, extra, gate, F):
    """poly and leaky on Metal (the kernels cpoly / pcodes / dpoly / cleaky / dleaky, compiled): 3 steps equal the
    spec's (F 80: the A/B's; the ramps over 2 steps)."""
    d = make_dir(tmp_path / "m", cfg=[70, 32, 2, 2, F, 4, 2, 40], batches=2, seed=37)
    ramp = (2, 0) if any(e.startswith("codegate_ramp=") for e in extra) else None
    lines, state = reference(d, 3, 10, 2, codegate=gate, codegate_ramp=ramp)
    out = run(cap(exe) + ["steps", str(d), "3", "10", "2", "0", str(IH.LR)] + extra, {"TERN_DEVICE": "gpu"})
    assert lines_of(out) == lines
    check_state(state, d / "tern")


@needs_compiled
def test_run_keeps_codegate_resume_eval(tmp_path, exe):
    """train codegate=topk:3 keeps codegate.npy = [1, 3, 0]; stopped and resumed (without the option) it writes the
    same checkpoints as one not stopped; eval reproduces the logged val loss (the gate from codegate.npy) and
    codegate=off changes it; a run without the option has no codegate.npy."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(35)
    rng.integers(0, 70, 30000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 5000).astype(np.uint16).tofile(data / "valid.bin")
    shape = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32"]
    common = ["eval_tokens=256", f"data={data}", "tokens=640", "ckpt_every=4"]
    a, b, o = tmp_path / "a", tmp_path / "b", tmp_path / "o"
    out = run(cap(exe) + ["train", str(a), "codegate=topk:3"] + shape + common, CPU)
    assert "codes: sparse gate topk:3 post" in out
    assert np.load(a / "codegate.npy").tolist() == [1, 3, 0]
    run(cap(exe) + ["train", str(b), "codegate=topk:3", "stop=4"] + shape + common, CPU)
    out = run(cap(exe) + ["train", str(b)] + shape + common, CPU)
    assert "resumed" in out and "sparse gate topk:3 post" in out
    for f in sorted((a / "step_00010").iterdir()):
        assert f.read_bytes() == (b / "step_00010" / f.name).read_bytes(), f.name
    val = [ln.split() for ln in (a / "log.txt").read_text().splitlines() if ln.startswith("val 10 ")][0][3]
    out = run(cap(exe) + ["eval", str(a / "step_00010")] + common, CPU)
    assert float(out.split()[-1]) == float(val)
    out = run(cap(exe) + ["eval", str(a / "step_00010"), "codegate=off"] + common, CPU)
    assert float(out.split()[-1]) != float(val)
    run(cap(exe) + ["train", str(o)] + shape + common, CPU)
    assert not (o / "codegate.npy").exists()


@needs_compiled
def test_ramp_from_resume_eval(tmp_path, exe):
    """A gate switched on in a trained model (from= a no-gate run's checkpoint) with codegate_ramp=256 (4 steps of
    64): RUN/codegate.npy = [3, 128, 1, 65536, 4, 0], each checkpoint's own with its step's U; stopped mid-ramp and
    resumed (the same command) it writes the same checkpoints as one not stopped; eval of the mid-ramp checkpoint
    reproduces its logged val loss (its U), and the reference decoder reads that U. A from= of the ramped run without
    codegate_ramp= keeps the gate at full strength (no ramp)."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(40)
    rng.integers(0, 70, 30000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 5000).astype(np.uint16).tofile(data / "valid.bin")
    shape = ["vocab=70", "dim=32", "layers=2", "heads=2", "ffn_dk=6", "batch=2", "seq=32"]
    common = ["eval_tokens=256", f"data={data}", "tokens=640", "ckpt_every=4"]
    a, b, c, e = tmp_path / "a", tmp_path / "b", tmp_path / "c", tmp_path / "e"
    run(cap(exe) + ["train", str(a)] + shape + common, CPU)
    gate = ["codegate=poly", "codegate_ramp=256", f"from={a / 'step_00008'}"]
    out = run(cap(exe) + ["train", str(b)] + gate + shape + common, CPU)
    assert "poly:0.5 pre, ramp over 4 steps from step 0" in out
    assert np.load(b / "codegate.npy").tolist() == [3, 128, 1, 65536, 4, 0]
    assert np.load(b / "step_00004" / "codegate.npy").tolist() == [3, 128, 1, 49152, 4, 0]
    assert np.load(b / "step_00008" / "codegate.npy").tolist() == [3, 128, 1, 65536, 4, 0]
    run(cap(exe) + ["train", str(c), "stop=4"] + gate + shape + common, CPU)
    out = run(cap(exe) + ["train", str(c)] + gate + shape + common, CPU)
    assert "resumed" in out
    for f in sorted((b / "step_00010").iterdir()):
        assert f.read_bytes() == (c / "step_00010" / f.name).read_bytes(), f.name
    val = [ln.split() for ln in (b / "log.txt").read_text().splitlines() if ln.startswith("val 4 ")][0][3]
    out = run(cap(exe) + ["eval", str(b / "step_00004")] + common, CPU)
    assert float(out.split()[-1]) == float(val)
    assert HD.codegate_of(b / "step_00004") == [3, 128, 1, 49152]
    run(cap(exe) + ["train", str(e), f"from={b / 'step_00008'}", "tokens=128"] + shape + common[:2] + ["ckpt_every=2"], CPU)
    assert np.load(e / "codegate.npy").tolist() == [3, 128, 1]


@needs_compiled
@pytest.mark.parametrize("opts,gate", [(["codegate=topk:3", "codegate_pos=pre"], [1, 3, 1]),
                                       (["codegate=poly"], [3, 128, 1]),
                                       (["codegate=leaky", "codegate_ramp=1280"], [4, 0, 1, 65536 * 9 // 20])],
                         ids=["top3-pre", "poly", "leaky-mid-ramp"])
def test_decoders_read_codegate(tmp_path, exe, opts, gate):
    """A gated run's checkpoint: the reference decoder (HD.load_params reads codegate.npy into cfg.codegate) equals
    the gated training forward position by position, and the compiled CPU decoder (hybrid_int_gen, the tensor code's
    codes) equals it; the GPU decoder refuses the model (it does not gate yet). Mid-ramp (leaky, 20 steps: step 10 at U
    = 2^16 9 / 20): the checkpoint's own codegate.npy gives its U."""
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(36)
    rng.integers(0, 70, 30000).astype(np.uint16).tofile(data / "train.bin")
    rng.integers(0, 70, 5000).astype(np.uint16).tofile(data / "valid.bin")
    a = tmp_path / "a"
    run(cap(exe) + ["train", str(a)] + opts + ["vocab=70", "dim=32", "layers=2",
                    "heads=2", "ffn_dk=6", "batch=2", "seq=32", "eval_tokens=256", f"data={data}", "tokens=640",
                    "ckpt_every=10"], CPU)
    ck = a / "step_00010"
    cfg = IH.Cfg.load(a)
    cfg, par = HD.load_params(str(ck), cfg)
    assert cfg.codegate == gate
    toks = np.fromfile(data / "valid.bin", np.uint16)[:32].astype(np.int64)
    dec = HD.Decoder(cfg, par, tmax=32)
    want = np.stack([dec.step(np.array([t]))[0] for t in toks])
    c1 = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, 32, cfg.CQ)
    assert np.array_equal(IH.Trainer(c1, par, codegate=gate).forward(toks, toks)["logits"], want)
    assert not np.array_equal(IH.Trainer(c1, par).forward(toks, toks)["logits"], want)
    gen = tmp_path / "gen"
    build(GEN.read_text(), gen, GEN)
    pre = tmp_path / "dec_cpu"
    run(cap(gen) + [str(ck), "ids=" + ",".join(map(str, toks)), f"check={pre}"], CPU)
    assert np.array_equal(np.load(f"{pre}_dec.npy"), want)
