"""Fully linear sequence mixers (no softmax anywhere), JAX on CPU, from the 1991 fast-weight programmer to a gated
delta rule with ternary and triadic keys.

Every mixer keeps, per head, a fixed-size state S (dk x dv) and costs the same per token at any context length:

  fwp     Schmidhuber 1991 (ULTRA): S_t = S_{t-1} + k_t v_tᵀ, o_t = S_tᵀ q_t (q, k unit vectors, no normalizer)
  delta   + the delta rule (Schlag et al. 2021, DeltaNet): S_t = S_{t-1} + β_t k_t (v_t − S_{t-1}ᵀ k_t)ᵀ
  gdn     + a decay gate α_t in (0, 1] (Gated DeltaNet, Yang et al. 2024): S_t = α_t (I − β_t k_t k_tᵀ) S_{t-1}
          + β_t k_t v_tᵀ; a causal depthwise convolution (width 4) + SiLU on q, k, v; o = RMSNorm(o) ⊙ SiLU(x W_g)
  tgdn    gdn with triadic keys: k = kx ⊗ ky and q = qx ⊗ qy (dk = dt²), the triadic memory's cube as the state
          (triadic/README.md), now gated and convolved

Options (mixer args): `tern` threshold-ternary q and k codes (|x| > rms(x), straight-through, annealed by `mix`;
the update S −= β k (kᵀS) is then additions only), `vbits=2` ternary values (absmean, straight-through),
`beta2` β in (0, 2) (negative eigenvalues: state tracking, Grazzi et al. 2024).

Training uses the exact parallel form (README section 3's kernel form, with the gate): S starts empty, so
S_t = Σ_{s<=t} exp(g_t − g_s) k_s u_sᵀ with g_t = Σ_{r<=t} log α_r, and the writes u solve the triangular system
(I + diag(β) L) u = β v, L[t, s] = exp(g_t − g_s) (k_t·k_s) for s < t; o_t = Σ_{s<=t} exp(g_t − g_s)(q_t·k_s) u_s.
`recurrent` is the token-by-token loop (the O(1)-per-token decode), equal to it (tests/test_linear_attn.py).
"""

import math

import jax
import jax.numpy as jnp

VARIANTS = ("fwp", "delta", "gdn", "tgdn")
CONV = 4


def rmsnorm(x, g):
    return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6) * g


def l2norm(x):
    return x * jax.lax.rsqrt(jnp.sum(x * x, -1, keepdims=True) + 1e-6)


def code(x, tern, mix):
    """Unit code; tern: threshold-ternary unit code (|x| > rms(x)), straight-through, blended in by mix in [0, 1]."""
    soft = l2norm(x)
    if not tern:
        return soft
    rms = jnp.sqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-12)
    t = jnp.where(jnp.abs(x) > rms, jnp.sign(x), 0.0)
    hard = t * jax.lax.rsqrt(jnp.maximum(jnp.sum(t * t, -1, keepdims=True), 1.0))
    return soft + mix * jax.lax.stop_gradient(hard - soft)


def ternary_vec(z):
    """Absmean ternary per vector (BitNet): sign · [|z| > mean|z| / 2] · mean|z|, straight-through."""
    sc = jnp.mean(jnp.abs(z), -1, keepdims=True) + 1e-12
    return z + jax.lax.stop_gradient(jnp.clip(jnp.round(z / sc), -1, 1) * sc - z)


PARTS = ("delta", "gate", "conv", "ogate")


def features(variant, off=()):
    """(delta rule, gate, conv, output gate) of each variant, without the parts named in `off` (ablations)."""
    f = {"fwp": (0, 0, 0, 0), "delta": (1, 0, 0, 0), "gdn": (1, 1, 1, 1), "tgdn": (1, 1, 1, 1)}[variant]
    return tuple(0 if n in off else x for n, x in zip(PARTS, f))


def init_mixer(key, variant, D, H, dk, dt, out_std, off=(), gate_init="mamba"):
    ks = iter(jax.random.split(key, 16))
    nrm = lambda shape, std=0.02: jax.random.normal(next(ks), shape) * std
    delta, gate, conv, ogate = features(variant, off)
    dq = 2 * dt if variant == "tgdn" else dk           # projected q (and k) width per head
    p = {"wq": nrm((D, H * dq)), "wk": nrm((D, H * dq)), "wv": nrm((D, D)), "on": jnp.ones(D // H),
         "wo": nrm((D, D), out_std)}
    if delta:
        p.update(wb=nrm((D, H)), bb=jnp.zeros(H))
    if gate:   # log α = −A softplus(x W_a + b_a). "mamba": Mamba-2's init, dt = softplus(b_a) in [1e-3, 1e-1], A in
        # [1, 16] (some heads forget within a few tokens); "slow": A = 1, dt in [1e-4, 1e-2] (α in [0.99, 0.9999])
        lo, hi, amax = (1e-4, 1e-2, 1.0) if gate_init == "slow" else (1e-3, 1e-1, 16.0)
        dts = jnp.exp(jax.random.uniform(next(ks), (H,)) * (math.log(hi) - math.log(lo)) + math.log(lo))
        p.update(wa=nrm((D, H)), ba=dts + jnp.log(-jnp.expm1(-dts)),
                 alog=jnp.log(jax.random.uniform(next(ks), (H,), minval=1.0, maxval=amax)))
    if conv:   # starts near the identity (tap 0 = 1)
        for n, w in (("cq", H * dq), ("ck", H * dq), ("cv", D)):
            p[n] = jnp.zeros((CONV, w)).at[0].set(1.0) + nrm((CONV, w), 0.1)
    if ogate:
        p["wg"] = nrm((D, D), D ** -0.5)   # gate ~ silu(N(0, 1)) at init: std 0.02 shrinks the output ~10x and stalls
                                          # learning (fused MQAR stayed at chance)
    return p


def causal_conv(x, w):
    """Depthwise causal convolution along T: y_t = Σ_j w_j x_{t-j}. x (B, T, C), w (CONV, C)."""
    T = x.shape[1]
    xp = jnp.pad(x, ((0, 0), (CONV - 1, 0), (0, 0)))
    return sum(w[j] * xp[:, CONV - 1 - j:CONV - 1 - j + T] for j in range(CONV))


def project(p, h, a, variant, mix):
    """Per-head q, k (B, T, H, dk), v (B, T, H, dv), β and log α (B, T, H)."""
    B, T, D = h.shape
    H = a.heads
    delta, gate, conv, ogate = features(variant, a.off)
    q, k, v = h @ p["wq"], h @ p["wk"], h @ p["wv"]
    if conv:
        q, k, v = causal_conv(q, p["cq"]), causal_conv(k, p["ck"]), jax.nn.silu(causal_conv(v, p["cv"]))
        if getattr(a, "qk_silu", False):   # Gated DeltaNet's SiLU on q, k too: non-negative keys overlap
            q, k = jax.nn.silu(q), jax.nn.silu(k)
    hd = lambda z: z.reshape(B, T, H, -1)
    q, k, v = hd(q), hd(k), hd(v)
    tern = getattr(a, "tern", False)
    if variant == "tgdn":   # triadic: the outer product of two unit codes is a unit code of dt² entries
        dt = q.shape[-1] // 2
        pair = lambda z: (code(z[..., :dt], tern, mix)[..., :, None] * code(z[..., dt:], tern, mix)[..., None, :]
                          ).reshape(B, T, H, dt * dt)
        q, k = pair(q), pair(k)
    else:
        q, k = code(q, tern, mix), code(k, tern, mix)
    if getattr(a, "vbits", 0) == 2:
        v = ternary_vec(v)
    beta = (jax.nn.sigmoid(h @ p["wb"] + p["bb"]) * (2.0 if getattr(a, "beta2", False) else 1.0)
            if delta else jnp.ones((B, T, H)))
    logalpha = (-jnp.exp(p["alog"]) * jax.nn.softplus(h @ p["wa"] + p["ba"]) if gate else jnp.zeros((B, T, H)))
    return q, k, v, beta, logalpha


def finish(p, h, o, a, variant):
    B, T, D = h.shape
    o = rmsnorm(o, p["on"]).reshape(B, T, D)
    if features(variant, a.off)[3]:
        o = o * jax.nn.silu(h @ p["wg"])
    return o @ p["wo"]


def linear_mixer(p, h, a, variant, mix=1.0):
    """The parallel (training) form: exact, O(T²) work, the numbers of `recurrent`."""
    q, k, v, beta, logalpha = project(p, h, a, variant, mix)
    T = h.shape[1]
    g = jnp.cumsum(logalpha, 1).transpose(0, 2, 1)                       # B, H, T
    lower = jnp.tril(jnp.ones((T, T), bool))
    decay = jnp.exp(jnp.where(lower, g[..., :, None] - g[..., None, :], -jnp.inf))   # [t, s] = exp(g_t − g_s)
    kk = jnp.einsum("bthk,bshk->bhts", k, k) * decay
    qk = jnp.einsum("bthk,bshk->bhts", q, k) * decay
    vh = v.transpose(0, 2, 1, 3)                                           # B, H, T, dv
    bh = beta.transpose(0, 2, 1)[..., None]
    if features(variant, a.off)[0]:
        M = jnp.eye(T) + bh * jnp.tril(kk, -1)
        u = jax.scipy.linalg.solve_triangular(M, bh * vh, lower=True)
    else:
        u = vh
    o = jnp.einsum("bhts,bhsv->bthv", qk, u)
    return finish(p, h, o, a, variant)


def recurrent(p, h, a, variant, mix=1.0):
    """Token by token with the state S (B, H, dk, dv): what decoding does, O(1) work and memory per token."""
    q, k, v, beta, logalpha = project(p, h, a, variant, mix)
    B, T, H, dk = q.shape
    S0 = jnp.zeros((B, H, dk, v.shape[-1]))
    delta = features(variant, a.off)[0]

    def step(S, x):
        qt, kt, vt, bt, lat = x
        S = S * jnp.exp(lat)[..., None, None]
        err = vt - jnp.einsum("bhk,bhkv->bhv", kt, S) if delta else vt
        S = S + bt[..., None, None] * kt[..., :, None] * err[..., None, :]
        return S, jnp.einsum("bhk,bhkv->bhv", qt, S)

    xs = tuple(z.swapaxes(0, 1) for z in (q, k, v, beta, logalpha))
    _, o = jax.lax.scan(step, S0, xs)
    return finish(p, h, o.swapaxes(0, 1), a, variant)


def int_mixer(p, h, a, variant, mix=1.0):
    """`recurrent` with the state update in integers (linear/intref.py: Q16 state, trit q and k, β in Q16, α in
    Q16); the projections and the output stay float. Needs ternary codes (a.tern) and the delta rule."""
    import numpy as np
    from linear import intref
    q, k, v, beta, logalpha = (np.asarray(z, np.float64) for z in project(p, h, a, variant, mix))
    qt, *rest = intref.quantize(q, k, v, beta, np.exp(logalpha))
    o, _ = intref.run(qt, *rest)
    m = np.sqrt(np.maximum(np.abs(qt).sum(-1, keepdims=True), 1))   # o = sqrt(m) q̂ᵀS: back to q̂ᵀS (RMSNorm's eps)
    return finish(p, h, jnp.asarray(o / (float(1 << intref.FRAC) * m), jnp.float32), a, variant)


def softmax_attn(p, h, a):
    B, T, D = h.shape
    H, dh = a.heads, D // a.heads
    hd = lambda z: z.reshape(B, T, H, dh)
    q, k, v = hd(h @ p["wq"]), hd(h @ p["wk"]), hd(h @ p["wv"])
    s = jnp.einsum("bthd,bshd->bhts", q, k) / math.sqrt(dh)
    s = jnp.where(jnp.tril(jnp.ones((T, T), bool)), s, -1e9)
    return jnp.einsum("bhts,bshd->bthd", jax.nn.softmax(s, -1), v).reshape(B, T, D) @ p["wo"]


def mlp(p, h):
    return (jax.nn.silu(h @ p["w1"]) * (h @ p["w3"])) @ p["w2"]


def init(a, vocab, T, key):
    """Pre-norm blocks: mixer + SwiGLU MLP. Learned positions only when a layer is softmax attention (the linear
    mixers get order from their convolution and decay)."""
    D, H, L = a.dim, a.heads, len(a.mixer_list)
    ks = iter(jax.random.split(key, 16 * L + 8))
    nrm = lambda shape, std=0.02: jax.random.normal(next(ks), shape) * std
    out_std = 0.02 / math.sqrt(2 * L)
    F = int(D * 8 / 3) // 32 * 32
    layers = []
    for m in a.mixer_list:
        if m == "attn":
            p = {"wq": nrm((D, D)), "wk": nrm((D, D)), "wv": nrm((D, D)), "wo": nrm((D, D), out_std)}
        elif m == "dual":   # gdn's parameters; softmax mode reads the same wq, wk, wv, wo (needs dk = D / H)
            assert a.dk == D // H, "dual layers share q, k between the modes: --dk must be dim / heads"
            p = init_mixer(next(ks), "gdn", D, H, a.dk, a.dt, out_std, a.off, getattr(a, "gate_init", "mamba"))
        else:
            p = init_mixer(next(ks), m, D, H, a.dk, a.dt, out_std, a.off, getattr(a, "gate_init", "mamba"))
        p.update(n1=jnp.ones(D), n2=jnp.ones(D), w1=nrm((D, F)), w3=nrm((D, F)), w2=nrm((F, D), out_std))
        layers.append(p)
    params = {"emb": nrm((vocab, D)), "norm": jnp.ones(D), "layers": layers}
    if "attn" in a.mixer_list or "dual" in a.mixer_list:
        params["pos"] = nrm((T, D))
    return params


def forward(params, tok, a, mix=1.0, mixer_fn=linear_mixer, modes=None):
    """modes: for `dual` layers, one letter per layer, "s" (softmax attention on the shared q, k, v, wo) or "l" (the
    gated delta rule on them); default all "l"."""
    W = params["emb"]
    x = W[tok[..., 0]] + W[tok[..., 1]] if tok.ndim == 3 else W[tok]
    if "pos" in params:
        x = x + params["pos"][:tok.shape[1]]
    for i, (p, m) in enumerate(zip(params["layers"], a.mixer_list)):
        h = rmsnorm(x, p["n1"])
        if m == "dual":
            m = "attn" if modes and modes[i] == "s" else "gdn"
        x = x + (softmax_attn(p, h, a) if m == "attn" else mixer_fn(p, h, a, m, mix))
        x = x + mlp(p, rmsnorm(x, p["n2"]))
    return rmsnorm(x, params["norm"]) @ W.T
