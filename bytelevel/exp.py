"""Tokens vs byte patches vs trit-coded byte patches, ternary (BitNet b1.58) weights, CPU/JAX.

Variants (all with the same global transformer: dim D, L layers):
  tok   BPE tokens (vocab V), tied float embedding / head.
  byte  MEGABYTE-style: global model over patches of P bytes, local model per byte,
        byte embedding table, 256-way softmax.
  trit  same, but bytes enter as their 6-trit balanced-ternary code through a small
        ternary MLP (no table), and leave as six sequential 3-way choices.
  tritin  trit input, 256-way softmax output (isolates the input change).
  tritlin tritin with a purely linear trit encoder (embeddings confined to a 7-dim subspace).
  trit2   trit input, trit output through a deeper head that sees h and the trit prefix jointly.
Metric: bits per byte on a held-out tail of the corpus.

Input embeddings of `tok` (--emb):
  table       a learned V x D table (default)
  golay:M / rand:L   a fixed code (as the heads below) times a learned 3L x D matrix: e_t = C_t We
  ternlf:R    a learned latent-free trit code (V x R int8 trits + a scale, as the ternlf head) times a learned R x D matrix

Output heads of `tok` (--head):
  tied        logits = h E^T, the input embedding table (default; needs --emb table)
  full        a separate learned V x D table
  golay:M     each token one codeword in each of M ternary Golay [11,6,5] codebooks (distinct M-tuples,
              assigned at random): a fixed code C of 11M trits, each trit as a one-hot triple, and
              logits = C (W h) with W learned (3 * 11M x D); rank 2 * 11M + 1
  rand:L      the same with a uniformly random code of L trits (the control for the Golay structure)
  lowrank:R   logits = A (W h), A (V x R) and W (R x D) learned floats (the same rank, a free subspace)
  ternlr:R    the same with A ternary (absmean trits, straight-through), the BitNet-style output head
  ternlf:R    the same with A latent-free: int8 trits plus one float scale, no float master copy; the trits
              are stepped by the project's latent-free rule (phase0/optim.py LatentFree, ported in lf_update)
              from the gradient w.r.t. scale * A, after each AdamW step of the other parameters
              (--lf_gamma, --lf_frac: the finer accumulator of docs/integer_update.md)
  golaylearn:M  golay:M with a learned assignment: each token a latent (11M one-hot triples, started at
              golay:M's code), snapped in every forward pass to the best Golay codeword of each block;
              gradients reach the latent straight through (as VQ-VAE codebooks); tokens may collide
  golay1to1:M  golaylearn:M kept one-to-one: the code is a host-side assignment table (V, M) of codeword
              indices, a bijection from tokens to distinct M-tuples, started at golay:M's random assignment and
              recomputed greedily every --reassign_every steps from the latents (tokens by decreasing training
              frequency, each given its best-scoring free tuple among its top-k codewords per block); the
              forward pass uses the table's one-hot code, gradients reach the latents straight through
"""

import argparse, itertools, json, math, time
import numpy as np
import jax, jax.numpy as jnp
import optax

EPS = 1e-5
TRIT_IN = ("trit", "tritin", "tritlin", "trit2")
LN2 = math.log(2)


# ---------------- ternary layers ----------------
def ternarize(w):
    s = jnp.maximum(jnp.mean(jnp.abs(w)), EPS)
    return w + jax.lax.stop_gradient(jnp.clip(jnp.round(w / s), -1, 1) * s - w)


def qact(x):
    s = 127.0 / jnp.maximum(jnp.max(jnp.abs(x), axis=-1, keepdims=True), EPS)
    return x + jax.lax.stop_gradient(jnp.clip(jnp.round(x * s), -128, 127) / s - x)


def bitlinear(w, x):
    return qact(x) @ ternarize(w).T


def rmsnorm(g, x):
    return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + EPS) * g


def init_linear(key, o, i, std=0.02):
    return jax.random.normal(key, (o, i)) * std


def init_block(key, d, f):
    k = jax.random.split(key, 6)
    return dict(n1=jnp.ones(d), n2=jnp.ones(d), qkv=init_linear(k[0], 3 * d, d),
                o=init_linear(k[1], d, d), up=init_linear(k[2], 2 * f, d), down=init_linear(k[3], d, f))


def block(p, x, heads):
    B, T, d = x.shape
    h = rmsnorm(p["n1"], x)
    q, k, v = jnp.split(bitlinear(p["qkv"], h), 3, -1)
    sh = lambda t: t.reshape(B, T, heads, d // heads).transpose(0, 2, 1, 3)
    q, k, v = sh(q), sh(k), sh(v)
    att = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(d // heads)
    att = jnp.where(jnp.tril(jnp.ones((T, T), bool)), att, -1e9)
    a = (jax.nn.softmax(att, -1) @ v).transpose(0, 2, 1, 3).reshape(B, T, d)
    x = x + bitlinear(p["o"], a)
    h = rmsnorm(p["n2"], x)
    g, u = jnp.split(bitlinear(p["up"], h), 2, -1)
    return x + bitlinear(p["down"], jax.nn.silu(g) * u)


def stack(ps, x, heads):
    for p in ps:
        x = block(p, x, heads)
    return x


# ---------------- trit codes ----------------
def trit_code(b):
    """Byte b (0..255) -> 6 balanced trits (most significant first) of b - 128."""
    v, out = b - 128, []
    for _ in range(6):
        r = ((v + 1) % 3) - 1
        out.append(r)
        v = (v - r) // 3
    return out[::-1]


CODES = np.array([trit_code(b) for b in range(256)] + [[0] * 6], np.int32)  # row 256 = pad
assert len({tuple(c) for c in CODES[:256]}) == 256
FEAT = np.concatenate([CODES.astype(np.float32), (np.arange(257) == 256)[:, None].astype(np.float32)], 1)


def trit_encoder_init(key, d, hid=128):
    k = jax.random.split(key, 2)
    return dict(w1=init_linear(k[0], hid, 7, 0.3), b1=jnp.zeros(hid), w2=init_linear(k[1], d, hid))


def trit_encode(p, x):
    f = jnp.asarray(FEAT)[x]
    if "w1" not in p:  # linear encoder
        return f @ ternarize(p["w"]).T
    h = jax.nn.relu(f @ ternarize(p["w1"]).T + p["b1"])
    return bitlinear(p["w2"], h)


def trit_head_init(key, d, hid=128):
    k = jax.random.split(key, 3)
    return dict(a=init_linear(k[0], hid, d), pre=jax.random.normal(k[1], (6, 3, hid)) * 0.02,
                w=jax.random.normal(k[2], (6, 3, hid)) * 0.02, b=jnp.zeros((6, 3)))


def trit_head_nll(p, h, y):
    """-log p(byte y | h) as six 3-way choices, each conditioned on the true earlier trits."""
    t = jnp.asarray(CODES)[y] + 1  # (..., 6) in {0,1,2}
    base = h @ p["a"].T
    nll, cond = 0.0, 0.0
    for k in range(6):
        z = jax.nn.relu(base + cond)
        logits = jnp.einsum("...h,ch->...c", z, p["w"][k]) + p["b"][k]
        nll = nll - jnp.take_along_axis(jax.nn.log_softmax(logits, -1), t[..., k:k + 1], -1)[..., 0]
        cond = cond + p["pre"][k][t[..., k]]
    return nll


def trit_head2_init(key, d, hid=128):
    k = jax.random.split(key, 4)
    return dict(a=init_linear(k[0], hid, d), c=init_linear(k[1], hid, 24, 0.1), b1=jnp.zeros(hid),
                m=init_linear(k[2], hid, hid), b2=jnp.zeros(hid), w=jax.random.normal(k[3], (6, 3, hid)) * 0.02,
                b=jnp.zeros((6, 3)))


def trit_head2_nll(p, h, y):
    """Six 3-way choices; step k sees h and the one-hot true prefix (plus a step one-hot) through 2 layers."""
    t = jnp.asarray(CODES)[y] + 1
    oh = jax.nn.one_hot(t, 3)  # (..., 6, 3)
    base = h @ p["a"].T
    nll = 0.0
    for k in range(6):
        pre = (oh * (jnp.arange(6) < k)[:, None]).reshape(oh.shape[:-2] + (18,))
        f = jnp.concatenate([pre, jnp.broadcast_to(jax.nn.one_hot(k, 6), pre.shape[:-1] + (6,))], -1)
        z = jax.nn.relu(base + f @ p["c"].T + p["b1"])
        z = jax.nn.relu(z @ p["m"].T + p["b2"])
        logits = jnp.einsum("...h,ch->...c", z, p["w"][k]) + p["b"][k]
        nll = nll - jnp.take_along_axis(jax.nn.log_softmax(logits, -1), t[..., k:k + 1], -1)[..., 0]
    return nll


# ---------------- code heads ----------------
GOLAY_G = [-1, 0, 1, -1, 1, 1]  # as ecoc/train_mnist.py: g(x) = x^5 + x^4 - x^3 + x^2 - 1


def golay_codewords():
    """The 729 codewords of the ternary Golay [11,6,5] code (systematic cyclic encoder, ecoc/train_mnist.py)."""
    bal3 = lambda x: ((x + 1) % 3) - 1
    out = []
    for mi in range(729):
        x, m = mi - 364, []
        for _ in range(6):
            t = bal3(x)
            m.append(t)
            x = (x - t) // 3
        c = [0] * 5 + m
        r = list(c)
        for d in range(10, 4, -1):
            if r[d]:
                k = r[d]
                for j in range(6):
                    r[d - 5 + j] = bal3(r[d - 5 + j] - k * GOLAY_G[j])
        for i in range(5):
            c[i] = -r[i]
        out.append(c)
    return np.array(out, np.int8)


def make_code(head, V, seed=1234):
    """The fixed (V, L) trit code of a golay:M / rand:L head, as one-hot triples (V, 3L) float32."""
    kind, n = head.split(":")
    n = int(n)
    rng = np.random.default_rng(seed)
    if kind == "golay":
        G = golay_codewords()
        assert len({tuple(c) for c in G}) == 729
        tuples = golay_assignment(n, V, rng)
        C = np.concatenate([G[tuples[:, m]] for m in range(n)], 1)
    else:
        C = rng.integers(-1, 2, (V, n)).astype(np.int8)
        assert len({tuple(c) for c in C}) == V, "random code words must be distinct"
    oh = np.zeros((V, C.shape[1], 3), np.float32)
    oh[np.arange(V)[:, None], np.arange(C.shape[1])[None, :], C + 1] = 1.0
    return C, oh.reshape(V, -1)


def golay_assignment(n, V, rng):
    """V distinct random M-tuples (n = M) of Golay codeword indices, (V, M) int32: golay:M's assignment."""
    seen, tuples = set(), []
    while len(tuples) < V:
        t = tuple(int(i) for i in rng.integers(0, 729, n))
        if t not in seen:
            seen.add(t)
            tuples.append(t)
    return np.array(tuples, np.int32).reshape(V, n)


def golay_reassign(hq, assign, freq, k=8, seed=0):
    """A one-to-one greedy reassignment (host side) of tokens to distinct M-tuples of Golay codewords.

    hq: the latents (V, 33M); assign: the current table (V, M); freq: the tokens' training counts (V,).
    Each 33-wide block of a token's latent scores all 729 codewords (latent block . codeword one-hot); tokens
    are taken in order of decreasing frequency and each gets its best-scoring M-tuple not yet taken, over the
    combinations of its top-k codewords per block (in order of decreasing total score); if all k^M are taken
    it keeps its current tuple when that is free, else gets a random free one. Returns the new (V, M) table
    and the number of tokens that fell back."""
    hq, assign = np.asarray(hq, np.float32), np.asarray(assign)
    V, M = assign.shape
    G1 = np.asarray(golay_onehot())
    scores = hq.reshape(V, M, 33) @ G1.T  # (V, M, 729)
    topk = np.argsort(-scores, -1)[:, :, :k]  # (V, M, k)
    rng = np.random.default_rng(seed)
    order = np.argsort(-np.asarray(freq), kind="stable")
    taken, new, fallbacks = set(), np.empty_like(assign), 0
    for t in order:
        cands = list(itertools.product(*[topk[t, m] for m in range(M)]))
        tot = [sum(scores[t, m, c[m]] for m in range(M)) for c in cands]
        best = None
        for j in np.argsort(-np.asarray(tot), kind="stable"):
            if cands[j] not in taken:
                best = cands[j]
                break
        if best is None:
            fallbacks += 1
            best = tuple(int(i) for i in assign[t])
            while best in taken:
                best = tuple(int(i) for i in rng.integers(0, 729, M))
        taken.add(best)
        new[t] = best
    assert len(taken) == V
    return new, fallbacks


CODE = {}  # head -> fixed one-hot code (a constant, not a parameter)


def head_dim(head):
    kind, n = head.split(":")
    return 33 * int(n) if kind in ("golay", "golaylearn", "golay1to1") else 3 * int(n) if kind == "rand" else int(n)


# ---------------- latent-free trits (phase0/optim.py LatentFree, flip="det", reset="zero") ----------------
LF_DEFAULTS = dict(gamma=1e-2, tau=0.05, beta=0.99)  # phase0/train.py "ternary-latentfree"


def lf_codes(w):
    """Trits and the per-tensor absmean scale of a float matrix (phase0/model.py ternary_codes)."""
    s = jnp.maximum(jnp.mean(jnp.abs(w)), EPS)
    return jnp.clip(jnp.round(w / s), -1, 1).astype(jnp.int8), s.reshape(1)


def lf_init(trits):
    """The optimizer state of a trit matrix: one float accumulator per weight, a per-tensor EMA of mean g^2, t."""
    return dict(a=jnp.zeros(trits.shape, jnp.float32), g2=jnp.zeros((), jnp.float32), t=jnp.zeros((), jnp.int32))


LF_SCALE = {"ha": "hs", "ea": "es"}   # trit matrix -> its per-tensor scale (the head's code, the embedding's code)


def trit_keys(p):
    """The latent-free trit matrices of p (int8), in a fixed order."""
    return tuple(k for k in LF_SCALE if k in p and p[k].dtype == jnp.int8)


def lf_update(trits, lf, g, gamma, tau=0.05, beta=0.99, frac=None, key=None, eps=1e-12):
    """One latent-free step on int8 trits from the gradient g w.r.t. the effective weight (scale * trits).

        g2  = beta g2 + (1 - beta) mean(g^2);  g_n = g / sqrt(g2 / (1 - beta^t))
        a   = (1 - gamma) a + gamma g_n
        trit stepped one notch against sign(a) where |a| > tau, clipped to [-1, 1]; a = 0 where it moved
    frac=F (0..5) then rounds a stochastically to tau / 2 / 2^F (levels of tau/2, F fractional bits, clipped to
    -4..4 levels): the int8 accumulator of docs/integer_update.md, held as a float multiple of the quantum.
    Returns the new trits (int8) and state; the update is a function of (trits, state, g) only."""
    t = lf["t"] + 1
    g2 = beta * lf["g2"] + (1 - beta) * jnp.mean(g * g)
    g_n = g / (jnp.sqrt(g2 / (1 - beta ** t.astype(jnp.float32))) + eps)
    a = (1 - gamma) * lf["a"] + gamma * g_n
    want = jnp.abs(a) > tau
    w = trits.astype(jnp.int32)
    new = jnp.clip(w - jnp.where(want, jnp.sign(a).astype(jnp.int32), 0), -1, 1)
    a = jnp.where(new != w, 0.0, a)
    if frac is not None:
        q = tau / 2 / (1 << frac)
        lvl = jnp.floor(a / q + jax.random.uniform(key, a.shape))
        a = jnp.clip(lvl, -(4 << frac), min(4 << frac, 127)) * q
    return new.astype(jnp.int8), dict(a=a, g2=g2, t=t)


def lf_loss_and_grads(p, x, cfg):
    """Loss, gradients of the float parameters (without the trit matrices) and, per trit matrix, the gradient
    w.r.t. its effective weight scale * A (the int8 trits are not differentiable, so A enters as a float copy)."""
    keys = trit_keys(p)
    q = {k: v for k, v in p.items() if k not in keys}
    f = lambda q, tf: nll_fn({**q, **tf}, x, cfg)
    l, (g, gt) = jax.value_and_grad(f, argnums=(0, 1))(q, {k: p[k].astype(jnp.float32) for k in keys})
    return l, g, {k: gt[k] / p[LF_SCALE[k]] for k in keys}   # d/d(A float) = d/d(A_eff) * scale


def golay_onehot():
    """The 729 Golay codewords as one-hot triples (729, 33)."""
    G = golay_codewords()
    oh = np.zeros((729, 11, 3), np.float32)
    oh[np.arange(729)[:, None], np.arange(11)[None, :], G + 1] = 1.0
    return oh.reshape(729, 33)


def golay_snap(q):
    """Each 33-wide block of the latent q (V, 33M) replaced by its best Golay codeword (one-hot), and the indices."""
    V = q.shape[0]
    G1 = CODE["golay_oh"]
    idx = jnp.argmax(q.reshape(V, -1, 33) @ G1.T, -1)  # (V, M)
    return G1[idx].reshape(V, -1), idx


def embed(p, inp, cfg):
    emb = cfg.get("emb", "table")
    if emb == "table":
        return p["emb"][inp]
    if emb.split(":")[0] == "ternlf":
        return (p["ea"].astype(jnp.float32) * p["es"])[inp] @ p["ew"]
    return CODE["emb:" + emb][inp] @ p["ew"]


def head_logits(p, h, cfg, aux=None):
    """aux: non-parameter inputs of the head (golay1to1: aux["assign"], the (V, M) codeword index table)."""
    head = cfg.get("head", "tied")
    if head == "tied":
        return h @ p["emb"].T
    if head == "full":
        return h @ p["hfull"].T
    z = h @ p["hw"].T
    kind = head.split(":")[0]
    if kind in ("golay", "rand"):
        return z @ CODE[head].T
    if kind == "golaylearn":
        C, _ = golay_snap(p["hq"])
        return z @ (C + p["hq"] - jax.lax.stop_gradient(p["hq"])).T
    if kind == "golay1to1":  # the table's one-hot code (a jit argument), gradients to the latent straight through
        C = CODE["golay_oh"][aux["assign"]].reshape(p["hq"].shape)
        return z @ (C + p["hq"] - jax.lax.stop_gradient(p["hq"])).T
    if kind == "ternlf":
        return z @ (p["ha"].astype(jnp.float32) * p["hs"]).T
    A = p["ha"] if kind == "lowrank" else ternarize(p["ha"])
    return z @ A.T


# ---------------- models ----------------
def init(cfg, key):
    k = iter(jax.random.split(key, 64))
    D, L = cfg["D"], cfg["L"]
    f = int(D * 2.75) // 16 * 16
    p = dict(glob=[init_block(next(k), D, f) for _ in range(L)], gnorm=jnp.ones(D))
    if cfg["variant"] == "tok":
        emb = cfg.get("emb", "table")
        if emb == "table":
            p["emb"] = jax.random.normal(next(k), (cfg["V"], D)) * 0.02
        elif emb.split(":")[0] == "ternlf":  # a row of scale * trits has norm ~1: We at 0.02 gives the table's scale
            n = head_dim(emb)
            p["ea"], p["es"] = lf_codes(jax.random.normal(next(k), (cfg["V"], n)) * (1.0 / math.sqrt(n)))
            p["ew"] = jax.random.normal(next(k), (n, D)) * 0.02
        else:  # e_t sums L rows of We: std 0.02 / sqrt(L) gives the table's scale
            n = head_dim(emb)
            p["ew"] = jax.random.normal(next(k), (n, D)) * (0.02 / math.sqrt(n // 3))
        p["pos"] = jax.random.normal(next(k), (cfg["T"], D)) * 0.02
        head = cfg.get("head", "tied")
        if head == "tied":
            assert emb == "table", "a tied head needs --emb table"
        elif head == "full":
            p["hfull"] = jax.random.normal(next(k), (cfg["V"], D)) * 0.02
        else:
            n = head_dim(head)
            # a fixed code sums 2-3 * L entries of z per logit: start z small (as the tied table, 0.02)
            fixed = head.split(":")[0] in ("golay", "rand", "golaylearn", "golay1to1")
            p["hw"] = jax.random.normal(next(k), (n, D)) * (0.02 if fixed else 1.0 / math.sqrt(D))
            if head.split(":")[0] in ("lowrank", "ternlr", "ternlf"):
                p["ha"] = jax.random.normal(next(k), (cfg["V"], n)) * (1.0 / math.sqrt(n))
            if head.split(":")[0] == "ternlf":  # int8 trits + float scale, as phase0/model.py latent_free
                p["ha"], p["hs"] = lf_codes(p["ha"])
            if head.split(":")[0] in ("golaylearn", "golay1to1"):  # start at golay:M's code, at a scale the optimizer can move
                p["hq"] = jnp.asarray(make_code("golay:" + head.split(":")[1], cfg["V"])[1]) * 0.1
        return p
    P, d = cfg["P"], cfg["d"]
    fl = int(d * 2.75) // 16 * 16
    p["gpos"] = jax.random.normal(next(k), (cfg["T"] // P, D)) * 0.02
    p["lpos"] = jax.random.normal(next(k), (P, d)) * 0.02
    p["gin"] = init_linear(next(k), D, P * cfg["de"])
    p["gout"] = init_linear(next(k), P * d, D)
    p["loc"] = [init_block(next(k), d, fl) for _ in range(cfg["Ll"])]
    p["lnorm"] = jnp.ones(d)
    tin = cfg["variant"] in TRIT_IN
    if cfg["variant"] == "tritlin":
        p["genc"] = dict(w=init_linear(next(k), cfg["de"], 7, 0.3))
        p["lenc"] = dict(w=init_linear(next(k), d, 7, 0.3))
    elif tin:
        p["genc"], p["lenc"] = trit_encoder_init(next(k), cfg["de"]), trit_encoder_init(next(k), d)
    else:
        p["gemb"] = jax.random.normal(next(k), (257, cfg["de"])) * 0.02
        p["lemb"] = jax.random.normal(next(k), (257, d)) * 0.02
    if cfg["variant"] == "trit":
        p["thead"] = trit_head_init(next(k), d)
    elif cfg["variant"] == "trit2":
        p["thead2"] = trit_head2_init(next(k), d)
    else:
        p["head"] = jax.random.normal(next(k), (256, d)) * 0.02
    return p


def nll_fn(p, x, cfg, aux=None):
    """Per-unit nll (nats) summed, for a batch x of shape (B, T) (tokens or bytes); aux as head_logits."""
    if cfg["variant"] == "tok":
        inp, y = x[:, :-1], x[:, 1:]
        h = embed(p, inp, cfg) + p["pos"][: inp.shape[1]]
        h = rmsnorm(p["gnorm"], stack(p["glob"], h, cfg["H"]))
        lp = jax.nn.log_softmax(head_logits(p, h, cfg, aux), -1)
        return -jnp.take_along_axis(lp, y[..., None], -1).sum()
    B, T = x.shape
    P, d = cfg["P"], cfg["d"]
    tin = cfg["variant"] in TRIT_IN
    genc = (lambda z: trit_encode(p["genc"], z)) if tin else (lambda z: p["gemb"][z])
    lenc = (lambda z: trit_encode(p["lenc"], z)) if tin else (lambda z: p["lemb"][z])
    pad = jnp.full((B, P), 256, x.dtype)
    gin = jnp.concatenate([pad, x[:, :-P]], 1).reshape(B, T // P, P)  # patch k sees patches < k
    g = genc(gin).reshape(B, T // P, -1) @ p["gin"].T + p["gpos"]
    g = rmsnorm(p["gnorm"], stack(p["glob"], g, cfg["H"]))
    g = (g @ p["gout"].T).reshape(B, T // P, P, d)
    prev = jnp.concatenate([jnp.full((B, 1), 256, x.dtype), x[:, :-1]], 1).reshape(B, T // P, P)
    hl = (g + lenc(prev) + p["lpos"]).reshape(B * T // P, P, d)
    hl = rmsnorm(p["lnorm"], stack(p["loc"], hl, cfg["Hl"])).reshape(B, T // P, P, d)
    y = x.reshape(B, T // P, P)
    if cfg["variant"] == "trit":
        return trit_head_nll(p["thead"], hl, y).sum()
    if cfg["variant"] == "trit2":
        return trit_head2_nll(p["thead2"], hl, y).sum()
    lp = jax.nn.log_softmax(hl @ p["head"].T, -1)
    return -jnp.take_along_axis(lp, y[..., None], -1).sum()


def count(t):
    return sum(int(np.prod(a.shape)) for a in jax.tree_util.tree_leaves(t))


def flops_per_byte(cfg, p, bpt):
    """Forward matmul FLOPs (2*MACs, incl. attention scores) per byte of text."""
    D, L, T = cfg["D"], cfg["L"], cfg["T"]
    gblock = count(p["glob"]) / L
    if cfg["variant"] == "tok":
        head = cfg.get("head", "tied")
        hcost = cfg["V"] * D if head in ("tied", "full") else head_dim(head) * (D + cfg["V"])
        if cfg.get("emb", "table") != "table":
            hcost += head_dim(cfg["emb"]) * D
        per_tok = 2 * (L * gblock + hcost) + L * 4 * T / 2 * D
        return per_tok / bpt
    P, d = cfg["P"], cfg["d"]
    Tp = T // P
    per_patch = 2 * (L * gblock + count(p["gin"]) + count(p["gout"])) + L * 4 * Tp / 2 * D
    per_byte = 2 * count(p["loc"]) + cfg["Ll"] * 4 * P / 2 * d
    if "head" in p:
        per_byte += 2 * 256 * d
    if "thead" in p:
        per_byte += 2 * (count(p["thead"]["a"]) + 6 * 3 * 128)
    if "thead2" in p:
        t2 = p["thead2"]
        per_byte += 2 * (count(t2["a"]) + 6 * (count(t2["c"]) + count(t2["m"]) + 3 * 128))
    if "genc" in p:
        per_byte += 2 * (count(p["genc"]) + count(p["lenc"]))
    return per_patch / P + per_byte


# ---------------- data ----------------
def load(cfg, path):
    """Train / val split at 95% (moved to a UTF-8 character boundary). Returns train units, val units,
    mean bytes per unit (train) and nbytes(ids): the exact byte length of a run of val units."""
    raw = open(path, "rb").read()
    cut = int(len(raw) * 0.95)
    while cut < len(raw) and (raw[cut] & 0xC0) == 0x80:
        cut += 1
    tr, va = raw[:cut], raw[cut:]
    if cfg["variant"] != "tok":
        u8 = lambda b: np.frombuffer(b, np.uint8).astype(np.int32)
        return u8(tr), u8(va), 1.0, len
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    try:  # valid UTF-8: tokenize the text itself, so the byte-level BPE alphabet is the raw bytes
        codec = "utf-8"
        trs, vas = tr.decode(codec), va.decode(codec)
    except UnicodeDecodeError:  # otherwise latin-1 (lossless, but bytes >= 128 cost 2 BPE base symbols)
        codec = "latin-1"
        trs, vas = tr.decode(codec), va.decode(codec)
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tk.decoder = decoders.ByteLevel()
    chunks = lambda s: [s[i:i + 100000] for i in range(0, len(s), 100000)]
    tk.train_from_iterator(chunks(trs), trainers.BpeTrainer(vocab_size=cfg["V"],
                                                            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    enc = lambda s: np.array([i for c in chunks(s) for i in tk.encode(c).ids], np.int32)
    t, v = enc(trs), enc(vas)
    # exact bytes of a token run: map each token's byte-level symbols back to raw bytes
    bmap = {c: 1 for c in pre_tokenizers.ByteLevel.alphabet()}
    tlen = np.array([sum(bmap.get(ch, 0) for ch in tk.id_to_token(i)) for i in range(tk.get_vocab_size())], np.int64)
    assert tlen[v].sum() == len(va.decode(codec).encode("utf-8")) and (codec != "utf-8" or tlen[v].sum() == len(va))
    nbytes = (lambda ids: int(tlen[ids].sum())) if codec == "utf-8" else (lambda ids: len(tk.decode(list(ids)).encode(codec)))
    return t, v, len(tr) / len(t), nbytes


def make_opt(sched, p):
    """The AdamW of every run; a ternlf head's scale `hs` is not weight-decayed (phase0/optim.py decays matrices only)."""
    wd = optax.adamw(sched, 0.9, 0.95, weight_decay=0.05, mask=lambda q: {k: (k not in LF_SCALE.values()) for k in q})
    return optax.chain(optax.clip_by_global_norm(1.0), wd)


def make_step(cfg, opt):
    """The jitted training step. With latent-free trit matrices (a ternlf head and / or embedding):
    (p, st, lf, x, gamma, key) -> (p, st, lf, loss), the floats by AdamW and then each trit matrix by lf_update on
    the gradient w.r.t. its scale * A (lf: state per matrix); others: (p, st, x, aux) -> (p, st, loss)
    (aux: the head's non-parameter inputs, golay1to1's assignment table, else None)."""
    if not cfg.get("lf"):
        @jax.jit
        def step(p, st, x, aux):
            l, g = jax.value_and_grad(lambda q: nll_fn(q, x, cfg, aux))(p)
            u, st = opt.update(g, st, p)
            return optax.apply_updates(p, u), st, l
        return step
    hp = cfg.get("lf", LF_DEFAULTS)

    @jax.jit
    def step(p, st, lf, x, gamma, key):
        l, g, gt = lf_loss_and_grads(p, x, cfg)
        keys = trit_keys(p)
        q = {k: v for k, v in p.items() if k not in keys}
        u, st = opt.update(g, st, q)
        q = optax.apply_updates(q, u)
        lf = dict(lf)
        for i, k in enumerate(keys):
            q[k], lf[k] = lf_update(p[k], lf[k], gt[k], gamma, hp["tau"], hp["beta"], hp.get("frac"), jax.random.fold_in(key, i))
        return q, st, lf, l
    return step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=["tok", "byte", "trit", "tritin", "tritlin", "trit2"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--bytes", type=float, default=20e6, help="training bytes")
    ap.add_argument("--batch_bytes", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cfg", default="{}", help='JSON overrides of the model config, e.g. {"D": 128, "L": 3}')
    ap.add_argument("--ctx", type=int, default=512, help="context in bytes (tokens: ~the same bytes)")
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--head", default="tied", help="tok output head: tied, full, golay:M, rand:L, lowrank:R, ternlr:R, golaylearn:M, golay1to1:M")
    ap.add_argument("--reassign_every", type=int, default=20, help="golay1to1: steps between greedy reassignments")
    ap.add_argument("--reassign_topk", type=int, default=8, help="golay1to1: codewords per block searched per token")
    ap.add_argument("--emb", default="table", help="tok input embedding: table, golay:M, rand:L")
    ap.add_argument("--lf_gamma", type=float, default=LF_DEFAULTS["gamma"], help="ternlf: peak accumulator rate gamma")
    ap.add_argument("--lf_frac", type=int, default=-1, help="ternlf: accumulator fractional bits F (0..5); -1: float32")
    a = ap.parse_args()
    cfg = dict(variant=a.variant, D=256, L=4, H=4, V=4096, P=4, d=128, de=64, Ll=2, Hl=2)
    cfg.update(json.loads(a.cfg))
    cfg["head"] = a.head
    cfg["emb"] = a.emb
    lf_on = "ternlf" in (a.head.split(":")[0], a.emb.split(":")[0])
    if lf_on:
        cfg["lf"] = dict(LF_DEFAULTS, gamma=a.lf_gamma, frac=None if a.lf_frac < 0 else a.lf_frac)
    if a.emb.split(":")[0] in ("golay", "rand"):
        CODE["emb:" + a.emb] = jnp.asarray(make_code(a.emb, cfg["V"], seed=4321)[1])
    if a.head.split(":")[0] in ("golay", "rand"):
        CODE[a.head] = jnp.asarray(make_code(a.head, cfg["V"])[1])
    kind = a.head.split(":")[0]
    if kind in ("golaylearn", "golay1to1"):
        CODE["golay_oh"] = jnp.asarray(golay_onehot())
    tr, va, bpt, nbytes = load(cfg, a.data)
    # context: ctx bytes for byte models; ~same bytes for tokens
    cfg["T"] = a.ctx if a.variant != "tok" else int(round(a.ctx / bpt / 16) * 16)
    T = cfg["T"] + (1 if a.variant == "tok" else 0)
    B = max(1, round(a.batch_bytes / (cfg["T"] * bpt)))
    steps = int(a.bytes / (B * cfg["T"] * bpt))
    p = init(cfg, jax.random.PRNGKey(a.seed))
    fpb = flops_per_byte(cfg, p, bpt)
    emb_params = sum(count(p[k]) for k in ("emb", "gemb", "lemb", "genc", "lenc", "head", "thead", "thead2", "hw", "ha", "hs", "hfull", "ew", "ea", "es")
                     if k in p)
    print(json.dumps(dict(cfg=cfg, bytes_per_unit=bpt, B=B, steps=steps, params=count(p),
                          emb_head_params=emb_params, fwd_flops_per_byte=fpb)), flush=True)
    warmup = min(200, steps // 10)
    sched = optax.warmup_cosine_decay_schedule(0, a.lr, warmup, steps, a.lr * 0.05)
    opt = make_opt(sched, p)
    st = opt.init({k: v for k, v in p.items() if k not in trit_keys(p)} if lf_on else p)
    # the trits' gamma follows the same shape as phase0/train.py (optim.cosine: warmup, cosine to 0.1 peak)
    gsched = optax.warmup_cosine_decay_schedule(0, a.lf_gamma, warmup, steps, a.lf_gamma * 0.1)
    lf = {k: lf_init(p[k]) for k in trit_keys(p)} if lf_on else None
    step = make_step(cfg, opt)

    # golay1to1: the assignment table is a jit argument (not a captured constant), so a new table needs no re-jit
    assign0 = golay_assignment(int(a.head.split(":")[1]), cfg["V"], np.random.default_rng(1234)) if kind == "golay1to1" else None
    assign, fallbacks = assign0, 0
    aux_of = lambda assign: dict(assign=jnp.asarray(assign)) if assign is not None else None

    ev = jax.jit(lambda p, x, assign: nll_fn(p, x, cfg, aux_of(assign)))

    def evaluate(p):
        n = (len(va) - 1) // cfg["T"] if a.variant == "tok" else len(va) // cfg["T"]
        tot, units = 0.0, 0
        for i in range(0, n, 16):
            idx = range(i, min(n, i + 16))
            if a.variant == "tok":  # window j predicts tokens j*T'+1 .. j*T'+T' (T' = cfg T)
                x = np.stack([va[j * cfg["T"]: j * cfg["T"] + T] for j in idx])
            else:
                x = np.stack([va[j * T: (j + 1) * T] for j in idx])
            tot += float(ev(p, x, assign))
        # bits per byte: total nats over the exact number of bytes the scored units cover
        scored = va[1: n * cfg["T"] + 1] if a.variant == "tok" else va[: n * T]
        return tot / LN2 / nbytes(scored)

    rng = np.random.default_rng(a.seed)
    freq = np.bincount(tr, minlength=cfg["V"]) if a.variant == "tok" else None  # training frequency per token
    t0s = {k: np.asarray(p[k]) for k in trit_keys(p)}   # the initial trits, to count moves
    t0, log = time.time(), []
    for s in range(1, steps + 1):
        starts = rng.integers(0, len(tr) - T, B)
        x = np.stack([tr[i:i + T] for i in starts])
        if lf_on:
            p, st, lf, l = step(p, st, lf, x, gsched(s - 1), jax.random.fold_in(jax.random.PRNGKey(a.seed), s))
        else:
            p, st, l = step(p, st, x, aux_of(assign))
        if kind == "golay1to1" and s % a.reassign_every == 0:
            assign, fallbacks = golay_reassign(p["hq"], assign, freq, k=a.reassign_topk, seed=s)
        if s % a.log_every == 0 or s == steps:
            units = B * (T - 1 if a.variant == "tok" else T)
            r = dict(step=s, train_bpb=float(l) / LN2 / (units * bpt), sec=round(time.time() - t0))
            if kind == "golay1to1":
                r["tokens_moved"] = int((assign != assign0).any(1).sum())
                r["reassign_fallbacks"] = fallbacks
            for k in trit_keys(p):   # the head's trits as scale / zeros / moved, the embedding's as emb_*
                pre = "" if k == "ha" else "emb_"
                t = np.asarray(p[k])
                r.update({pre + "scale": float(p[LF_SCALE[k]][0]), pre + "zeros": float((t == 0).mean()),
                          pre + "moved": int((t != t0s[k]).sum())})
            if s % a.eval_every == 0 or s == steps:
                r["val_bpb"] = evaluate(p)
            print(json.dumps(r), flush=True)
            log.append(r)
    extra = {}
    if "hq" in p:  # learned Golay assignment: distinct codeword tuples, and how many tokens moved
        if kind == "golay1to1":
            idx, idx0 = assign, assign0
        else:
            idx = np.asarray(golay_snap(p["hq"])[1])
            idx0 = np.asarray(golay_snap(jnp.asarray(make_code("golay:" + a.head.split(":")[1], cfg["V"])[1]))[1])
        extra = dict(distinct_tuples=len({tuple(r) for r in idx}), tokens_moved=int((idx != idx0).any(1).sum()))
        print(json.dumps(extra), flush=True)
    json.dump(dict(cfg=cfg, seed=a.seed, **extra, bpt=bpt, fwd_flops_per_byte=fpb, params=count(p), emb_head_params=emb_params,
                   log=log, final_val_bpb=log[-1]["val_bpb"]), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
