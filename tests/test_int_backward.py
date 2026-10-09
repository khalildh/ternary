"""Integer backward of the non-BitLinear ops (tern/intref_bwd.py, the spec): per-op agreement with
float autodiff (MLX on CPU), unbiasedness of the error quantizers, and the interpreter
(tern/intops_bwd.py) and compiled code (tern/rt_int_bwd.c) against the reference, bit for bit."""

import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tern import intref as R
from tern import intref_bwd as B
from tern.interp import Interpreter

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def _mlx_on_cpu():
    """Float references on the CPU, for this module's tests only: setting the default device at
    import time leaked into every other test in the same pytest worker (xdist imports all modules)."""
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)

ROOT = Path(__file__).resolve().parent.parent
native = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)
D24 = 2.0**B.F_D


def q(x, f):
    return np.round(np.asarray(x, np.float64) * 2**f).astype(np.int64)


def vjp(f, primals, cot):
    """Float32 reverse-mode gradients of f at primals (numpy) against cotangent cot."""
    _, g = mx.vjp(f, [mx.array(p.astype(np.float32)) for p in primals], [mx.array(cot.astype(np.float32))])
    return [np.array(v, dtype=np.float64) for v in g]


def relerr(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


# ------------------------------------------------------------------ per-op agreement with float


def test_ice_bwd_vs_float():
    rng = np.random.default_rng(0)
    L = q(rng.normal(0, 3, (17, 301)), 16)
    t = rng.integers(0, 301, 17)
    lf = mx.array((L / 2**16).astype(np.float32))

    def loss(z):
        return (mx.logsumexp(z, axis=-1) - z[mx.arange(17), mx.array(t)]).sum()

    ref = np.array(mx.grad(loss)(lf), np.float64)
    d = B.ice_bwd(L, t)
    assert np.abs(d / D24 - ref).max() < 1.2e-4  # integer exp: 1e-4 relative
    assert np.abs(d.sum(-1)).max() <= 301  # rows of p - onehot sum to ~0
    d5 = B.ice_bwd(L, t, 5)  # mean over 32 "tokens": a shift
    assert np.abs(d5 - R.rshr(B.ice_bwd(L, t), 5)).max() <= 1
    # shift 0 is the training tape's dlogits (tern/intref_train.py loss), bit for bit
    e = R.iexp(L - L.max(-1, keepdims=True))
    S = e.sum(-1, keepdims=True)
    tape = ((e << 24) + (S >> 1)) // S - ((np.arange(301) == t[:, None]).astype(np.int64) << 24)
    assert np.array_equal(d, tape)


def _head(rng, T=9, V=53, D=40):
    E = rng.normal(0, 0.05, (V, D))
    e = np.abs(E).max(1) / 127
    E8 = np.clip(np.round(E / e[:, None]), -127, 127).astype(np.int64)
    Es = np.round(e * 2**32).astype(np.int64)
    x = q(rng.normal(0, 1, (T, D)), 16)
    g = q(rng.uniform(0.8, 1.2, D), 16)
    q8, a = R.inorm(x, g)
    return E8, Es, q8, a


def test_ihead_bwd_vs_float():
    rng = np.random.default_rng(1)
    E8, Es, q8, a = _head(rng)
    dl = q(rng.normal(0, 0.01, (9, 53)), 24)
    dh, dE = B.ihead_bwd(E8, Es, q8, a, dl)
    Ef = E8 * Es[:, None] / 2**32
    hf = q8 * a[:, None] / 2**24
    gE, gh = vjp(lambda E, h: h @ E.T, [Ef, hf], dl / D24)
    assert relerr(dh / D24, gh) < 2e-5
    assert relerr(dE / D24, gE) < 2e-5
    # embedding lookup: scatter-add
    dE2 = B.iembed_bwd(dE, np.array([3, 3, 0]), np.ones((3, 40), np.int64))
    assert (dE2[3] - dE[3] == 2).all() and (dE2[0] - dE[0] == 1).all() and (dE2[1] == dE[1]).all()


@pytest.mark.parametrize("scale", [0.02, 1.0, 40.0, 3000.0])
def test_inorm_bwd_vs_float(scale):
    rng = np.random.default_rng(2)
    x = q(rng.normal(0, scale, (6, 96)), 16)
    g = q(rng.uniform(0.5, 1.5, 96), 16)
    dy = q(rng.normal(0, 0.1, (6, 96)), 24)
    dx, dg = B.inorm_bwd(x, g, dy)

    def f(x, g):
        return x * mx.rsqrt((x * x).mean(-1, keepdims=True) + 1e-5) * g

    gx, gg = vjp(f, [x / 2**16, g / 2**16], dy / D24)
    assert relerr(dx / D24, gx) < 3e-4  # Q16 xhat and Q24 rounding; float32 reference
    assert relerr(dg / D24, gg) < 3e-5


def test_inorm_bwd_zero_input():
    dx, dg = B.inorm_bwd(np.zeros((1, 8), np.int64), np.full(8, 1 << 16), np.full((1, 8), 1 << 20))
    # x = 0: dx = g dy / sqrt(eps)
    assert np.abs(dx / D24 - (1 << 20) / D24 / np.sqrt(1e-5)).max() < 1e-4 * (1 << 20) / D24 / np.sqrt(1e-5)
    assert not dg.any()


def test_isilu_imul_bwd_vs_float():
    rng = np.random.default_rng(3)
    dt = B.dsilu_table()
    gate = q(rng.normal(0, 3, 500), 11)
    up = q(rng.normal(0, 2, 500), 11)
    dy = q(rng.normal(0, 0.1, 500), 24)
    sg = R.isilu(gate, R.tables(64)[1])
    dsg, dup = B.imul_bwd(sg, up, dy, 11, 11)
    dgate = B.isilu_bwd(gate, dsg, dt)

    def f(gt, u):
        return gt * mx.sigmoid(gt) * u

    gg, gu = vjp(f, [gate / 2**11, up / 2**11], dy / D24)
    assert relerr(dup / D24, gu) < 5e-4  # silu table rounding (0.5 LSB of Q11)
    assert relerr(dgate / D24, gg) < 3e-4
    xs = np.arange(-32768, 32768) / 2**11
    sgm = 1 / (1 + np.exp(-xs))
    assert np.abs(dt / 2**14 - sgm * (1 + xs * (1 - sgm))).max() <= 0.5 / 2**14 + 1e-12


def test_irope_bwd_vs_float():
    rope, _ = R.tables(16)
    rng = np.random.default_rng(4)
    T, H, hd = 7, 3, 16
    dy = q(rng.normal(0, 0.1, (T, H * hd)), 24)
    pos = np.arange(3, 3 + T)
    dx = B.irope_bwd(dy, pos, H, rope.reshape(-1))
    th = pos[:, None] * 10000.0 ** (-np.arange(hd // 2) * 2 / hd)
    c, s = mx.array(np.cos(th)[:, None].astype(np.float32)), mx.array(np.sin(th)[:, None].astype(np.float32))

    def f(x):
        v = x.reshape(T, H, hd)
        a, b = v[..., :hd // 2], v[..., hd // 2:]
        return mx.concatenate([a * c - b * s, a * s + b * c], -1).reshape(T, H * hd)

    (gx,) = vjp(f, [np.zeros((T, H * hd))], dy / D24)
    assert relerr(dx / D24, gx) < 1e-4  # Q14 table


def _attn_inputs(rng, T, H, hd, sd=1.5):
    return [R.sat(q(rng.normal(0, sd, (T, H * hd)), 11), 16) for _ in range(3)]


@pytest.mark.parametrize("T,H,hd", [(1, 1, 4), (13, 2, 8), (40, 4, 16)])
def test_iattn_bwd_vs_float(T, H, hd):
    rng = np.random.default_rng(5 + T)
    Q, K, V = _attn_inputs(rng, T, H, hd)
    dO = q(rng.normal(0, 0.1, (T, H * hd)), 24)
    dQ, dK, dV = B.iattn_bwd(Q, K, V, dO, H)
    mask = mx.array(np.triu(np.full((T, T), -np.inf), 1).astype(np.float32))

    def f(q_, k_, v_):
        sh = lambda a: a.reshape(T, H, hd).transpose(1, 0, 2)  # noqa: E731
        s = sh(q_) @ sh(k_).transpose(0, 2, 1) / np.sqrt(hd) + mask
        return (mx.softmax(s, axis=-1) @ sh(v_)).transpose(1, 0, 2).reshape(T, H * hd)

    gq, gk, gv = vjp(f, [Q / 2**11, K / 2**11, V / 2**11], dO / D24)
    assert relerr(dV / D24, gv) < 3e-4
    if T > 1:  # T = 1: softmax of one score, dQ = dK = 0
        assert relerr(dQ / D24, gq) < 3e-3  # Q15 probabilities
        assert relerr(dK / D24, gk) < 3e-3
    else:
        assert not dQ.any() and not dK.any()


def test_iaddc_counts_saturation():
    B.sat_count()
    y = B.iaddc(np.array([2**31 - 10, -2**31 + 1, 5]), np.array([20, -5, 6]))
    assert y.tolist() == [2**31 - 1, -(2**31 - 1), 11]  # symmetric: never -2^31
    assert B.sat_count() == 2 and B.sat_count() == 0


SAT_QUANT_SRC = '''let a = ints_zeros(4)
let b = ints_zeros(4)
a[0] = -2147483000
b[0] = -2000
a[1] = 2147483000
b[1] = 5000
a[2] = 7
a[3] = -3
let e = iaddc(a, b)
let u = ints_zeros(2)
u[0] = 1000
u[1] = 16777215
let q = iqerr8(e, 2, 5, 1)
let w = iqerr8w(e, u, 5, 2)
let t = iqerr3(e, u, 5, 3)
print(e[0], e[1], isat_count())
print(q.a[0], q.a[1], q.a[2], q.a[3], q.b[0], q.b[1])
print(w[0], w[1], w[2], w[3])
print(t.s[0], t.s[1], t.scale)
'''


def _sat_quant_ref():
    B.sat_count()
    e = B.iaddc(np.array([-2147483000, 2147483000, 7, -3]), np.array([-2000, 5000, 0, 0]))
    sat = B.sat_count()
    u = np.array([1000, 16777215])
    q, m = B.iqerr8(e.reshape(2, 2), 5, 1)
    w = B.iqerr8w(e.reshape(2, 2), u, 5, 2)
    _, s, P = B.iqerr3(e.reshape(2, 2), u, 5, 3)
    rows = [[*e[:2], sat], [*q.reshape(-1), *m], list(w.reshape(-1)), [*s, P]]
    return "".join(" ".join(str(int(v)) for v in r) + "\n" for r in rows)


def test_saturated_gradients_feed_the_quantizers():
    """A gradient saturated at the negative end (-(2^31 - 1)) is accepted by iqerr8 / iqerr8w / iqerr3,
    identically in the reference and the interpreter."""
    ref = _sat_quant_ref()
    assert ref.startswith(f"{-(2**31 - 1)} {2**31 - 1} 2")
    out = []
    Interpreter(out=out.append).run(SAT_QUANT_SRC)
    assert "".join(o if o.endswith("\n") else o + "\n" for o in out) == ref


@native
def test_saturated_gradients_feed_the_quantizers_compiled(tmp_path):
    from tern.compiler import build
    build(SAT_QUANT_SRC, tmp_path / "prog")
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(tmp_path / "prog")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout == _sat_quant_ref()


# ------------------------------------------------------------------ error quantizers


def test_prng_key_matches_trit_update():
    from tern.trainops import lowbias32 as lb

    seed, t = 0x123456789ABCDEF0, 77
    assert B.prng_key(seed, t) == lb((seed & B.M32) ^ lb(t)) ^ (seed >> 32)


def test_iqerr8_unbiased():
    rng = np.random.default_rng(6)
    e = q(rng.normal(0, 0.05, (3, 50)), 24)
    e[1] = 0
    draws = np.stack([B.iqerr8(e, 11, c)[0] for c in range(4000)])
    qq, m = B.iqerr8(e, 11, 0)
    assert np.abs(draws).max() <= 127 and not draws[:, 1].any()
    assert (m == np.abs(e).max(-1)).all()
    exact = 127 * e / np.maximum(m, 1)[:, None]
    assert (np.abs(draws - exact) < 1).all()  # floor or ceil
    se = 0.5 / np.sqrt(len(draws))
    assert np.abs(draws.mean(0) - exact).max() < 5 * se


def test_iqerr3_unbiased():
    rng = np.random.default_rng(7)
    T, n = 6, 40
    e = q(rng.normal(0, 0.05, (T, n)), 24)
    a = rng.integers(1 << 18, 1 << 20, T)
    draws = [B.iqerr3(e, a, 5, c) for c in range(4000)]
    tau, s, P = draws[0]
    assert set(np.unique(tau)) <= {-1, 0, 1} and s.max() <= B.S_MAX and P > 0
    m = np.abs(e).max(-1)
    # E[s_t tau_t] = S_MAX p_t / P * e / m : the token-weighted error, unbiased
    st = np.stack([d[1][:, None] * d[0] for d in draws]).astype(np.float64)
    p = R.rshr(m * a, 16)
    exact = B.S_MAX * p[:, None] / P * e / m[:, None]
    se = B.S_MAX / np.sqrt(len(draws))
    assert np.abs(st.mean(0) - exact).max() < 5 * se
    # and the dW estimate: outer(tau * s, q) * P / (S_MAX 2^32) ~= sum_t e_t (x) h_t
    x8 = rng.integers(-127, 128, (T, 9))
    G = np.mean([(d[0] * d[1][:, None]).T @ x8 for d in draws], axis=0) * P / (B.S_MAX * 2.0**32)
    ref = (e / D24).T @ (x8 * a[:, None] / 2**24)
    assert relerr(G, ref) < 0.05


# ------------------------------------------------------------------ interpreter / compiled == reference


def _model(rng, vocab=13, dim=18, heads=3, ffn=10):
    z = {"n_layers": np.array(1), "n_heads": np.array(heads),
         "embed.weight": rng.normal(0, 0.5, (vocab, dim)), "norm.weight": rng.uniform(0.8, 1.2, dim)}
    for n in ("attn_norm", "attn.subln", "mlp_norm"):
        z[f"layers.0.{n}.weight"] = rng.uniform(0.8, 1.2, dim)
    z["layers.0.mlp.subln.weight"] = rng.uniform(0.8, 1.2, ffn)
    for n, shp in {"attn.q_proj": (dim, dim), "attn.k_proj": (dim, dim), "attn.v_proj": (dim, dim),
                   "attn.o_proj": (dim, dim), "mlp.gate_proj": (ffn, dim), "mlp.up_proj": (ffn, dim),
                   "mlp.down_proj": (dim, ffn)}.items():
        z[f"layers.0.{n}.codes"] = rng.integers(-1, 2, shp).astype(np.int8)
        z[f"layers.0.{n}.scale"] = np.array(0.1)
    return R.quantize_model(z)


def _ops_case(d, seed):
    """Inputs on awkward shapes (incl. saturating values), the program, and the reference outputs."""
    rng = np.random.default_rng(seed)
    m = _model(rng)
    np.savez(d / "m.npz", **m)
    M = R.IntModel(m)
    T, V, D, H, n, Ta = 5, 13, 18, 3, 37, 7  # attention / RoPE: 2 sequences of Ta tokens
    big = lambda shape, f, sd: q(rng.normal(0, sd, shape), f)  # noqa: E731
    inp = {
        "L": big((T, V), 16, 4.0), "tg": rng.integers(0, V, T),
        "hx": big((T, D), 16, 1.0), "dx": big((T, D), 24, 0.1),
        "x": np.concatenate([big((T - 1, n), 16, 3.0), np.zeros((1, n), np.int64)]), "g": big(n, 16, 1.0),
        "dy": big((T, n), 24, 0.2), "gate": rng.integers(-40000, 40000, T * n),
        "sg": rng.integers(-32768, 32768, T * n), "up": rng.integers(-32768, 32768, T * n),
        "dyf": np.concatenate([big(T * n - 2, 24, 0.5), [2**31 - 1, -2**31]]).reshape(T, n),
        "Q": R.sat(big((2, Ta, D), 11, 2.0), 16), "K": R.sat(big((2, Ta, D), 11, 2.0), 16),
        "V": R.sat(big((2, Ta, D), 11, 2.0), 16), "dO": big((2, Ta, D), 24, 0.3),
        "e": np.concatenate([big((T - 1, n), 24, 0.05), np.zeros((1, n), np.int64)]),
        "acc": rng.integers(-(1 << 21), 1 << 21, (T, n)), "dt": B.dsilu_table(),
    }
    inp["x"][0, :3] = [2**31 - 1, -2**31, 2**30]  # big residual: the pre-shift path
    hq, ha = R.inorm(inp["hx"], M["norm"])
    inp["hq"], inp["ha"] = hq, ha
    for k, v in inp.items():
        np.save(d / f"{k}.npy", np.asarray(v, np.int64).reshape(-1))
    B.sat_count()
    ref = [B.ice_bwd(inp["L"], inp["tg"]), B.ice_bwd(inp["L"], inp["tg"], 3)]
    dh, dE = B.ihead_bwd(M.E8, M.Escale, hq, ha, B.ice_bwd(inp["L"], inp["tg"]))
    ref += [dh, dE, B.iembed_bwd(dE, inp["tg"], inp["dx"]), *B.inorm_bwd(inp["x"], inp["g"], inp["dy"]),
            B.isilu_bwd(inp["gate"], inp["dyf"].reshape(-1), inp["dt"]),
            *B.imul_bwd(inp["sg"], inp["up"], inp["dyf"].reshape(-1), 11, 6),
            B.irope_bwd(inp["dO"], np.arange(Ta)[None], H, M["rope"]),
            *B.iattn_bwd(inp["Q"], inp["K"], inp["V"], inp["dO"], H),
            B.iaddc(inp["x"], inp["dyf"])]
    q8, m8 = B.iqerr8(inp["e"], 12345, 7)
    tau, s3, P = B.iqerr3(inp["e"], ha, -98765, 9)
    ref += [q8, m8, B.ierr_rescale(inp["acc"], m8, 200000), tau, s3, np.array([P, B.sat_count()])]
    exprs = ["ice_bwd(L, tg, 0)", "ice_bwd(L, tg, 3)", "hb.a", "hb.b", "iembed_bwd(hb.b, tg, dx)", "nb.a", "nb.b",
             "isilu_bwd(gate, dyf, dt)", "mb.a", "mb.b", "irope_bwd(dO, 18, 7, 3, M.rope)", "ab.a", "ab.b", "ab.c",
             "iaddc(x, dyf)", "q8.a", "q8.b", "ierr_rescale(acc, q8.b, 200000)", "trits_ints(q3.e)", "q3.s"]
    src = [f'let {k} = load_ints("{d}/{k}.npy")' for k in inp]
    src += [f'let M = load_imodel("{d}/m.npz")', "let hb = ihead_bwd(M, hq, ha, ice_bwd(L, tg, 0))",
            "let nb = inorm_bwd(x, g, dy)", "let mb = imul_bwd(sg, up, dyf, 11, 6)",
            "let ab = iattn_bwd(Q, K, V, dO, 18, 7, 3)", "let q8 = iqerr8(e, 5, 12345, 7)",
            "let q3 = iqerr3(e, ha, -98765, 9)"]
    src += [f'save_ints("{d}/o{i}.npy", {ex})' for i, ex in enumerate(exprs)]
    src += ["let last = [q3.scale, isat_count()]", f'save_ints("{d}/o{len(exprs)}.npy", last)']
    return "\n".join(src) + "\n", ref


def _check(d, ref):
    for i, r in enumerate(ref):
        got = np.load(d / f"o{i}.npy")
        assert np.array_equal(got, np.asarray(r).reshape(-1)), i
    assert ref[-1][1] > 0  # saturations were exercised (and counted identically)


@pytest.mark.parametrize("seed", [0, 1])
def test_interpreter_matches_reference(tmp_path, seed):
    src, ref = _ops_case(tmp_path, seed)
    B.sat_count()
    Interpreter(out=lambda s: None).run(src)
    _check(tmp_path, ref)


@native
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_compiled_matches_reference(tmp_path, seed):
    from tern.compiler import build
    src, ref = _ops_case(tmp_path, seed)
    build(src, tmp_path / "prog")
    r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(tmp_path / "prog")], capture_output=True,
                       text=True, timeout=150)
    assert r.returncode == 0, r.stderr
    _check(tmp_path, ref)


def test_ierr_rescale_vs_float():
    rng = np.random.default_rng(8)
    W = rng.integers(-1, 2, (30, 20))
    ws = round(0.013 * 2**24)
    e = q(rng.normal(0, 0.02, (4, 30)), 24)
    qe, m = B.iqerr8(e, 3, 1)
    dx = B.ierr_rescale(qe @ W, m, ws)
    ref = (qe * m[:, None] / 127 / D24) @ (W * ws / 2**24)  # the dequantized errors through W^T
    assert relerr(dx / D24, ref) < 1e-4


# ------------------------------------------------------------------ whole model vs MLX autodiff


def _smoke_model(seed=0, vocab=512, T=48):
    """phase0's "smoke" Transformer (latent-free ternary, float32) and the integer model built from it;
    the float model is then given exactly the integer model's parameters (int8 embedding, Q16
    gains, Q24 scales), so both compute the same function up to forward rounding."""
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from phase0.model import PRESETS, ModelConfig, Transformer

    mx.random.seed(seed)
    cfg = ModelConfig(vocab_size=vocab, **PRESETS["smoke"], ternary=True, latent_free=True, compute_dtype="float32")
    model = Transformer(cfg)
    rng = np.random.default_rng(seed)
    model.embed.weight = mx.array(rng.normal(0, 0.05, (vocab, cfg.dim)).astype(np.float32))
    norms = {n: mod for n, mod in model.named_modules() if isinstance(mod, nn.RMSNorm)}
    for mod in norms.values():
        mod.weight = mx.array(rng.uniform(0.7, 1.3, mod.weight.shape).astype(np.float32))
    lins = model.bitlinears()
    z = {"n_layers": np.array(cfg.n_layers), "n_heads": np.array(cfg.n_heads)}
    for key, w in tree_flatten(model.parameters()):
        name = key.removesuffix(".weight")
        if name in lins:
            z[name + ".codes"] = np.array(w).astype(np.int8)
            z[name + ".scale"] = np.array(lins[name].scale.item())
        elif not key.endswith(".scale"):
            z[key] = np.array(w, np.float64)
    m = R.quantize_model(z)
    M = R.IntModel(m)
    model.embed.weight = mx.array((M.E8 * M.Escale[:, None] / 2**32).astype(np.float32))
    for n, mod in norms.items():
        mod.weight = mx.array((m[n.replace(".attn.subln", ".attn_subln").replace(".mlp.subln", ".mlp_subln")] / 2**16)
                              .astype(np.float32))
    for n, lin in lins.items():
        k = next(k for k, v in R.LAYER_LINEARS.items() if n.endswith(v))
        lin.scale = mx.array([m[f"layers.{n.split('.')[1]}.{k}.scale"] / 2**24], dtype=mx.float32)
    tokens = rng.integers(0, vocab, T + 1)
    return model, M, m, tokens[:-1], tokens[1:]


def _model_grads(seed, quant):
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from phase0.model import loss_fn

    model, M, m, x, y = _smoke_model(seed)
    T = len(x)
    _, g = nn.value_and_grad(model, loss_fn)(model, mx.array(x)[None], mx.array(y)[None])
    gf = dict(tree_flatten(g))
    logits, tape = B.forward_tape(M, x)
    assert np.array_equal(logits, R.forward_seq(M, x, exact=True))
    gi = B.model_backward(M, tape, y, quant=quant, seed=seed + 7)
    pairs = {"embed": (gi["embed"] / D24 / T, gf["embed.weight"]), "norm": (gi["norm"] / D24 / T, gf["norm.weight"])}
    for i in range(M.n_layers):
        for k, n in R.LAYER_NORMS.items():
            pairs[f"{i}.{k}"] = (gi[f"layers.{i}.{k}"] / D24 / T, gf[f"layers.{i}.{n}.weight"])
        for k, n in R.LAYER_LINEARS.items():
            G, gs = gi[f"layers.{i}.{k}"]
            # MLX's gradient of the trits w is scale * dL/dW_eff (W_eff = w * scale)
            pairs[f"{i}.{k}"] = (G * gs * m[f"layers.{i}.{k}.scale"] / 2**24 / T, gf[f"layers.{i}.{n}.weight"])
    out = {}
    for k, (a, f) in pairs.items():
        a, f = np.asarray(a, np.float64).reshape(-1), np.asarray(f, np.float64).reshape(-1)
        big_ = np.abs(f) > 0.01 * np.sqrt(np.mean(f * f))  # signs of elements above float noise / integer underflow
        out[k] = (a @ f / (np.linalg.norm(a) * np.linalg.norm(f)), np.mean(np.sign(a[big_]) == np.sign(f[big_])),
                  np.linalg.norm(a) / np.linalg.norm(f))
    return out


def test_model_backward_vs_mlx_deterministic():
    """Integer backward with full-precision BitLinear errors: the integer pipeline's own accuracy."""
    for k, (cos, sign, ratio) in _model_grads(0, False).items():
        assert cos > 0.999 and sign > 0.98 and abs(ratio - 1) < 0.02, (k, cos, sign, ratio)


def test_model_backward_vs_mlx_quantized():
    """The training path: ternary errors for dW, int8 errors for dx. Non-ternary gradients stay
    accurate; one draw of a ternary dW is noisy (T = 48 tokens) but aligned with the float one."""
    for k, (cos, sign, ratio) in _model_grads(1, True).items():
        if "_" in k or k in ("embed", "norm"):  # embedding and norm gains
            assert cos > 0.998, (k, cos)
        else:
            assert cos > 0.35 and sign > 0.6, (k, cos, sign)
