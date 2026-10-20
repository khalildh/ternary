"""RePR (Baade et al., arXiv:2610.20533) on byte patches: PMI-factorizing patch representations as
targets and as the tokenizer of the byte models of exp.py. CPU/JAX. docs/byte_level.md, "RePR".

The paper trains a representation R so that <R(a), R(b, p) - R(b)> = PMI(a; p | b), for two masked views a, b
of a datum and a target patch p, with the PMI read off a generative model trained alongside (stop-gradient). For
text the PMI is exact: two cross-entropies of a masked-context byte model.

  teacher   M: exp.py's byte model whose global input patches are randomly masked, so it gives
            log p(patch k | the visible patches < k) for every k in one pass (the local model sees only the bytes of
            its own patch, so all context goes through the masked global input). R: a causal transformer over
            masked patch views, no positions, with a slot head out(c_k, q_k): c_k summarizes the visible patches < k,
            q_k is patch k's content or a mask query. Loss (per slot k, as Algorithm 1 of the paper):
              ( <out(c^A_k, mask), out(c^B_k, p_k) - out(c^B_k, mask)> - [log p(p_k | A u B) - log p(p_k | B)] )^2
  student   exp.py's byte / tritlin model, plus one of
            --target repr|rand|distill|reprfree|randfree: the global state of slot k (which sees patches < k) also
              regresses a latent of patch k (Latent Forcing's order: the latent first, then the bytes): R's
              out(c^full_k, p_k), the same from an untrained R, the teacher's own global state after reading patch k,
              or R's (untrained R's) context-free code of patch k;
            --input repr|rand|reprtrit|randtrit: the global model reads patch k-1 as R's context-free code of it,
              out(c^empty, p) (frozen), in floats or ternarized, instead of its learned byte embeddings.
            With --prev (round 2, the paper's iterative feature prediction): M predicts the previous R's in-context
            latents through a Gaussian head instead of the bytes, and a fresh R factorizes that PMI.
  probe     how much of each patch R's context-free code keeps (linear byte recovery, code collisions).
"""

import argparse, json, math, pickle, time
import numpy as np
import jax, jax.numpy as jnp
import optax

from bytelevel import exp
from bytelevel.exp import bitlinear, init_block, init_linear, rmsnorm, stack, ternarize, LN2

SMALL = dict(D=128, L=4, H=4, P=4, d=64, de=32, Ll=2, Hl=2, Dr=128, Lr=3, Hr=4, Do=64)


# ---------------- teacher M ----------------
def teacher_init(cfg, key):
    k1, k2 = jax.random.split(key)
    p = exp.init(dict(cfg, variant="byte"), k1)
    p["gmask"] = jax.random.normal(k2, (cfg["P"] * cfg["de"],)) * 0.02
    return p


def teacher_global(p, x, vis, cfg):
    """(B, K, D): slot k's global state from the visible patches j < k (vis[:, j])."""
    B, T = x.shape
    P = cfg["P"]
    K = T // P
    e = jnp.where(vis[..., None], p["gemb"][x.reshape(B, K, P)].reshape(B, K, -1), p["gmask"])
    start = jnp.broadcast_to(p["gemb"][jnp.full(P, 256)].reshape(-1), (B, 1, P * cfg["de"]))
    g = jnp.concatenate([start, e[:, :-1]], 1) @ p["gin"].T + p["gpos"][:K]
    return rmsnorm(p["gnorm"], stack(p["glob"], g, cfg["H"]))


def teacher_logp(p, x, vis, cfg):
    """(B, K) log p(patch k | patches j < k with vis[:, j]) and (B, K, D) the global states."""
    B, T = x.shape
    P, d = cfg["P"], cfg["d"]
    K = T // P
    pat = x.reshape(B, K, P)
    g = teacher_global(p, x, vis, cfg)
    gl = (g @ p["gout"].T).reshape(B, K, P, d)
    prev = jnp.concatenate([jnp.full((B, K, 1), 256, x.dtype), pat[..., :-1]], -1)
    hl = (gl + p["lemb"][prev] + p["lpos"]).reshape(B * K, P, d)
    hl = rmsnorm(p["lnorm"], stack(p["loc"], hl, cfg["Hl"])).reshape(B, K, P, d)
    lp = jax.nn.log_softmax(hl @ p["head"].T, -1)
    return jnp.take_along_axis(lp, pat[..., None], -1)[..., 0].sum(-1), g


def feature_init(p, cfg, key):
    """Round 2 (the paper's iterative feature prediction, 5.4): a Gaussian head on the global state over the previous
    round's latent of each patch, with a learned per-dimension variance."""
    return dict(p, fhead=init_linear(key, cfg["Do"], cfg["D"]), fb=jnp.zeros(cfg["Do"]), flogv=jnp.zeros(cfg["Do"]))


def feature_logp(p, x, vis, f, cfg):
    """(B, K) log density of the features f (B, K, Do) of patch k given the visible patches < k. The PMI of two
    views is then a difference of two variance-weighted squared errors, as the paper's eq. 8 (a Gaussian in place
    of its diffusion head)."""
    mu = teacher_global(p, x, vis, cfg) @ p["fhead"].T + p["fb"]
    return -0.5 * jnp.sum((f - mu) ** 2 * jnp.exp(-p["flogv"]) + p["flogv"] + math.log(2 * math.pi), -1)


# ---------------- representation R ----------------
def rep_init(cfg, key):
    k = iter(jax.random.split(key, 16))
    Dr, F = cfg["Dr"], cfg["P"] * cfg["de"]
    return dict(emb=jax.random.normal(next(k), (257, cfg["de"])) * 0.02, pin=init_linear(next(k), Dr, F),
                imask=jax.random.normal(next(k), (Dr,)) * 0.02, start=jax.random.normal(next(k), (Dr,)) * 0.02,
                blocks=[init_block(next(k), Dr, int(Dr * 2.75) // 16 * 16) for _ in range(cfg["Lr"])],
                rnorm=jnp.ones(Dr), qin=init_linear(next(k), Dr, F), qmask=jax.random.normal(next(k), (Dr,)) * 0.02,
                h1=init_linear(next(k), 2 * Dr, 2 * Dr), b1=jnp.zeros(2 * Dr), h2=init_linear(next(k), cfg["Do"], 2 * Dr))


def rep_ctx(r, x, vis, cfg):
    """(B, K, Dr): slot k's summary of the visible patches < k (no positions: spatial equivariance, paper 5.2)."""
    B, T = x.shape
    K = T // cfg["P"]
    e = r["emb"][x.reshape(B, K, cfg["P"])].reshape(B, K, -1) @ r["pin"].T
    e = jnp.where(vis[..., None], e, r["imask"])
    h = jnp.concatenate([jnp.broadcast_to(r["start"], (B, 1, cfg["Dr"])), e[:, :-1]], 1)
    return rmsnorm(r["rnorm"], stack(r["blocks"], h, cfg["Hr"]))


def rep_query(r, pat):
    """(..., Dr) content query of patches pat (..., P)."""
    return r["emb"][pat].reshape(pat.shape[:-1] + (-1,)) @ r["qin"].T


def rep_out(r, c, q):
    c, q = jnp.broadcast_arrays(c, q)
    return jax.nn.gelu(jnp.concatenate([c, q], -1) @ r["h1"].T + r["b1"]) @ r["h2"].T


def rep_pred(r, x, va, vb, cfg):
    """(B, K) <R(a), R(b, p) - R(b)> at every slot."""
    B, T = x.shape
    ca, cb = rep_ctx(r, x, va, cfg), rep_ctx(r, x, vb, cfg)
    q = rep_query(r, x.reshape(B, T // cfg["P"], cfg["P"]))
    return jnp.sum(rep_out(r, ca, r["qmask"]) * (rep_out(r, cb, q) - rep_out(r, cb, r["qmask"])), -1)


def latent_ctx(r, x, cfg):
    """(B, K, Do): R's latent of each patch in its full context (the paper's R(full view))."""
    B, T = x.shape
    K = T // cfg["P"]
    c = rep_ctx(r, x, jnp.ones((B, K), bool), cfg)
    return rep_out(r, c, rep_query(r, x.reshape(B, K, cfg["P"])))


def latent_free(r, pat, cfg):
    """(..., Do): R's context-free code of patches pat (..., P): the slot head on an empty context."""
    K = 16
    c0 = rep_ctx(r, jnp.zeros((1, K * cfg["P"]), jnp.int32), jnp.zeros((1, K), bool), cfg)[0, -1]
    return rep_out(r, c0, rep_query(r, pat))


def views(key, B, K, qa=0.5, qb=0.25):
    """Random visibility masks A, B: per sequence a visible fraction ~ U[0, qa] (U[0, qb]), per patch Bernoulli
    (MAR's random masking ratio, paper 5.3; text keeps more context visible than the paper's 75% / 93.75% masks)."""
    k = jax.random.split(key, 4)
    fa = jax.random.uniform(k[0], (B, 1)) * qa
    fb = jax.random.uniform(k[1], (B, 1)) * qb
    return jax.random.uniform(k[2], (B, K)) < fa, jax.random.uniform(k[3], (B, K)) < fb


def pmi_target(m, x, va, vb, cfg, logp=None):
    logp = logp or (lambda m, x, v: teacher_logp(m, x, v, cfg)[0])
    return jax.lax.stop_gradient(logp(m, x, va | vb) - logp(m, x, vb))


# ---------------- student ----------------
def student_init(cfg, key, dz_in=0, dz_out=0):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    p = exp.init(cfg, k1)
    if dz_in:
        for n in ("gemb", "genc"):
            p.pop(n, None)
        p["gin"] = init_linear(k2, cfg["D"], dz_in, 0.3 if cfg["zin_trit"] else 0.02)
        p["gstart"] = jax.random.normal(k3, (cfg["D"],)) * 0.02
    if dz_out:
        p["zout"] = init_linear(k4, dz_out, cfg["D"])
    return p


def student_loss(p, x, cfg, zin=None, ztgt=None):
    """(sum nll in nats, mean aux squared error). zin (B, K, dz): the code of each patch, read by the next slot;
    ztgt (B, K, dz): slot k regresses ztgt[:, k] (the last slot is left out for every target, for parity)."""
    B, T = x.shape
    P, d = cfg["P"], cfg["d"]
    K = T // P
    tin = cfg["variant"] in exp.TRIT_IN
    lenc = (lambda z: exp.trit_encode(p["lenc"], z)) if tin else (lambda z: p["lemb"][z])
    if zin is None:
        genc = (lambda z: exp.trit_encode(p["genc"], z)) if tin else (lambda z: p["gemb"][z])
        pad = jnp.full((B, P), 256, x.dtype)
        gin = jnp.concatenate([pad, x[:, :-P]], 1).reshape(B, K, P)
        g = genc(gin).reshape(B, K, -1) @ p["gin"].T
    else:
        w = ternarize(p["gin"]) if cfg["zin_trit"] else p["gin"]
        g = jnp.concatenate([jnp.broadcast_to(p["gstart"], (B, 1, cfg["D"])), zin[:, :-1] @ w.T], 1)
    g = rmsnorm(p["gnorm"], stack(p["glob"], g + p["gpos"][:K], cfg["H"]))
    aux = 0.0
    if ztgt is not None:
        aux = jnp.mean((g[:, :-1] @ p["zout"].T - ztgt[:, :-1]) ** 2)
    gl = (g @ p["gout"].T).reshape(B, K, P, d)
    prev = jnp.concatenate([jnp.full((B, 1), 256, x.dtype), x[:, :-1]], 1).reshape(B, K, P)
    hl = (gl + lenc(prev) + p["lpos"]).reshape(B * K, P, d)
    hl = rmsnorm(p["lnorm"], stack(p["loc"], hl, cfg["Hl"])).reshape(B, K, P, d)
    lp = jax.nn.log_softmax(hl @ p["head"].T, -1)
    return -jnp.take_along_axis(lp, x.reshape(B, K, P)[..., None], -1).sum(), aux


# ---------------- driver ----------------
def batches(data, B, T, seed):
    rng = np.random.default_rng(seed)
    while True:
        s = rng.integers(0, len(data) - T, B)
        yield np.stack([data[i:i + T] for i in s])


def val_windows(va, T, n=None):
    n = len(va) // T if n is None else min(n, len(va) // T)
    return [va[i * T:(i + 1) * T] for i in range(n)]


def make_opt(lr, steps, clip=1.0):
    sched = optax.warmup_cosine_decay_schedule(0, lr, min(200, steps // 10), steps, lr * 0.05)
    return optax.chain(optax.clip_by_global_norm(clip), optax.adamw(sched, 0.9, 0.95, weight_decay=0.05))


def train_teacher(a, cfg, tr, va):
    T, B = a.ctx, max(1, a.batch_bytes // a.ctx)
    K = T // cfg["P"]
    steps = int(a.bytes / (B * T))
    key = jax.random.PRNGKey(a.seed)
    m, r = teacher_init(cfg, jax.random.fold_in(key, 1)), rep_init(cfg, jax.random.fold_in(key, 2))
    r0 = r
    if a.prev:  # round 2: M predicts the previous R's in-context latents (normalized to sd 0.5, paper Table 5)
        prev = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(a.prev, "rb"))["r"])
        z = np.asarray(jax.jit(lambda x: latent_ctx(prev, x, cfg))(next(batches(tr, 64, T, 999)))).reshape(-1, cfg["Do"])
        mu, sd = z.mean(0), z.std(0) + 1e-6
        feat = lambda x: jax.lax.stop_gradient((latent_ctx(prev, x, cfg) - mu) / sd * 0.5)
        m = feature_init(m, cfg, jax.random.fold_in(key, 3))
        logp = lambda m, x, v: feature_logp(m, x, v, feat(x), cfg)
    else:
        logp = lambda m, x, v: teacher_logp(m, x, v, cfg)[0]
    om, orr = make_opt(a.lr, steps), make_opt(a.rlr, steps, 0.2)
    sm, sr = om.init(m), orr.init(r)

    def m_loss(m, x, va_, vb_):
        full = jnp.ones(va_.shape, bool)
        return -(logp(m, x, full).mean() + logp(m, x, va_ | vb_).mean() + logp(m, x, vb_).mean()) / 3

    @jax.jit
    def step(m, r, sm, sr, x, k):
        va_, vb_ = views(k, x.shape[0], K, a.qa, a.qb)
        lm, gm = jax.value_and_grad(m_loss)(m, x, va_, vb_)
        tgt = pmi_target(m, x, va_, vb_, cfg, logp)
        lr_, gr = jax.value_and_grad(lambda r: jnp.mean((rep_pred(r, x, va_, vb_, cfg) - tgt) ** 2))(r)
        um, sm = om.update(gm, sm, m)
        ur, sr = orr.update(gr, sr, r)
        return optax.apply_updates(m, um), optax.apply_updates(r, ur), sm, sr, lm, lr_

    @jax.jit
    def ev(m, r, x, k):
        va_, vb_ = views(k, x.shape[0], K, a.qa, a.qb)
        tgt = pmi_target(m, x, va_, vb_, cfg, logp)
        pred, pred0 = rep_pred(r, x, va_, vb_, cfg), rep_pred(r0, x, va_, vb_, cfg)
        full = -logp(m, x, jnp.ones(va_.shape, bool)).sum()
        return full, jnp.sum((pred - tgt) ** 2), jnp.sum((pred0 - tgt) ** 2), jnp.sum(tgt), jnp.sum(tgt ** 2), tgt.size

    def evaluate():
        w = val_windows(va, T, 512)
        acc = np.zeros(6)
        for i in range(0, len(w), 16):
            acc += np.array([float(v) for v in ev(m, r, np.stack(w[i:i + 16]), jax.random.PRNGKey(10_000 + i))])
        n = acc[5]
        var = acc[4] / n - (acc[3] / n) ** 2
        full = dict(val_feature_nll_per_patch=acc[0] / (len(w) * K)) if a.prev else \
            dict(val_bpb_full=acc[0] / LN2 / (len(w) * T))
        return dict(full, pmi_mean=acc[3] / n, pmi_var=var,
                    r2=1 - acc[1] / n / var, r2_untrained=1 - acc[2] / n / var)

    it, t0, log = batches(tr, B, T, a.seed), time.time(), []
    for s in range(1, steps + 1):
        m, r, sm, sr, lm, lr_ = step(m, r, sm, sr, next(it), jax.random.PRNGKey(s))
        if s % a.log_every == 0 or s == steps:
            row = dict(step=s, m_nll=float(lm), r_mse=float(lr_), sec=round(time.time() - t0))
            if s % a.eval_every == 0 or s == steps:
                row.update(evaluate())
            print(json.dumps(row), flush=True)
            log.append(row)
    pickle.dump(dict(cfg=cfg, m=jax.device_get(m), r=jax.device_get(r), r0=jax.device_get(r0), log=log,
                     args=vars(a)), open(a.out, "wb"))


def train_student(a, cfg, tr, va):
    T, B = a.ctx, max(1, a.batch_bytes // a.ctx)
    steps = int(a.bytes / (B * T))
    tch = pickle.load(open(a.teacher, "rb")) if a.teacher else None
    if tch:
        for k in ("m", "r", "r0"):
            tch[k] = jax.tree_util.tree_map(jnp.asarray, tch[k])
    tcfg = tch["cfg"] if tch else None
    assert tch or (a.input == "none" and a.target == "none"), "--input / --target need --teacher"
    zin_fn = ztgt_fn = None
    dz_in = dz_out = 0
    trit_in = a.input.endswith("trit")
    if a.input != "none":
        r = tch["r"] if a.input.startswith("repr") else tch["r0"]
        code = lambda x: latent_free(r, x.reshape(x.shape[0], -1, tcfg["P"]), tcfg)
        if trit_in:  # per-dim threshold at the median |value| over training patches: half zeros, half +-1
            z = np.asarray(jax.jit(code)(next(batches(tr, 64, T, 999))))
            tau = np.median(np.abs(z).reshape(-1, z.shape[-1]), 0)
            zin_fn = lambda x: jnp.sign(code(x)) * (jnp.abs(code(x)) > tau)
        else:
            z = np.asarray(jax.jit(code)(next(batches(tr, 64, T, 999)))).reshape(-1, tcfg["Do"])
            mu, sd = z.mean(0), z.std(0) + 1e-6
            zin_fn = lambda x: (code(x) - mu) / sd
        dz_in = tcfg["Do"]
    if a.target != "none":
        if a.target == "distill":
            m = tch["m"]
            # slot k's target is the teacher's global state at slot k + 1 (it has read patches <= k)
            raw = lambda x: jnp.concatenate([teacher_global(m, x, jnp.ones((x.shape[0], T // tcfg["P"]), bool),
                                                            tcfg)[:, 1:], jnp.zeros((x.shape[0], 1, tcfg["D"]))], 1)
        elif a.target.endswith("free"):  # the context-free code of patch k: its content only
            r = tch["r"] if a.target.startswith("repr") else tch["r0"]
            raw = lambda x: latent_free(r, x.reshape(x.shape[0], -1, tcfg["P"]), tcfg)
        else:
            r = tch["r"] if a.target == "repr" else tch["r0"]
            raw = lambda x: latent_ctx(r, x, tcfg)
        z = np.asarray(jax.jit(raw)(next(batches(tr, 64, T, 999))))[:, :-1]
        z = z.reshape(-1, z.shape[-1])
        mu, sd = z.mean(0), z.std(0) + 1e-6
        ztgt_fn = lambda x: (raw(x) - mu) / sd
        dz_out = z.shape[-1]
    cfg = dict(cfg, T=T, zin_trit=trit_in)
    p = student_init(cfg, jax.random.PRNGKey(a.seed), dz_in, dz_out)
    opt = make_opt(a.lr, steps)
    st = opt.init(p)
    feats = lambda x: (None if zin_fn is None else jax.lax.stop_gradient(zin_fn(x)),
                       None if ztgt_fn is None else jax.lax.stop_gradient(ztgt_fn(x)))

    @jax.jit
    def step(p, st, x):
        zi, zt = feats(x)
        def f(q):
            nll, aux = student_loss(q, x, cfg, zi, zt)
            return nll / x.size + a.lam * aux, (nll, aux)
        (_, (nll, aux)), g = jax.value_and_grad(f, has_aux=True)(p)
        u, st = opt.update(g, st, p)
        return optax.apply_updates(p, u), st, nll, aux

    @jax.jit
    def ev(p, x):
        zi, zt = feats(x)
        return student_loss(p, x, cfg, zi, zt)

    def evaluate():
        w = val_windows(va, T)
        tot = aux = 0.0
        for i in range(0, len(w), 16):
            nll, ax = ev(p, np.stack(w[i:i + 16]))
            tot, aux = tot + float(nll), aux + float(ax) * len(w[i:i + 16])
        return tot / LN2 / (len(w) * T), aux / len(w)

    it, t0, log = batches(tr, B, T, a.seed), time.time(), []
    for s in range(1, steps + 1):
        p, st, nll, aux = step(p, st, next(it))
        if s % a.log_every == 0 or s == steps:
            row = dict(step=s, train_bpb=float(nll) / LN2 / (B * T), aux=float(aux), sec=round(time.time() - t0))
            if s % a.eval_every == 0 or s == steps:
                row["val_bpb"], row["val_aux"] = evaluate()
            print(json.dumps(row), flush=True)
            log.append(row)
    json.dump(dict(cfg={k: v for k, v in cfg.items()}, args=vars(a), log=log, final_val_bpb=log[-1]["val_bpb"]),
              open(a.out, "w"), indent=1)


def probe(a, cfg, tr, va):
    """How much of a patch R's context-free code keeps: a ridge probe from the code (float, and ternarized at the
    median |value| as --input *trit does) to each of the patch's 4 bytes, and how many distinct patches share a code."""
    tch = pickle.load(open(a.teacher, "rb"))
    tcfg = tch["cfg"]
    P = tcfg["P"]
    ptr, pva = tr[:4 * 40000].reshape(-1, P), va[:4 * 10000].reshape(-1, P)

    def ridge(z, zv):
        z, zv = np.c_[z, np.ones(len(z))], np.c_[zv, np.ones(len(zv))]
        A = np.linalg.solve(z.T @ z + 1e-2 * np.eye(z.shape[1]), z.T)
        return [round(float(((zv @ (A @ np.eye(256)[ptr[:, j]])).argmax(1) == pva[:, j]).mean()), 3) for j in range(P)]

    out = dict(distinct_patches=len({tuple(q) for q in pva}))
    for k in ("r", "r0"):
        r = jax.tree_util.tree_map(jnp.asarray, tch[k])
        f = jax.jit(lambda q: latent_free(r, q, tcfg))
        z, zv = np.asarray(f(ptr)), np.asarray(f(pva))
        tau = np.median(np.abs(z), 0)
        t, tv = np.sign(z) * (np.abs(z) > tau), np.sign(zv) * (np.abs(zv) > tau)
        out["repr" if k == "r" else "untrained"] = dict(
            float_byte_acc=ridge(z, zv), trit_byte_acc=ridge(t, tv),
            distinct_float_codes=len({tuple(np.round(q, 4)) for q in zv}), distinct_trit_codes=len({tuple(q) for q in tv}))
    print(json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["teacher", "student", "probe"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="byte", choices=["byte", "tritlin"])
    ap.add_argument("--teacher", help="teacher pickle (student, probe modes)")
    ap.add_argument("--prev", help="teacher mode: the previous round's teacher pickle; M then predicts its R's latents")
    ap.add_argument("--target", default="none", choices=["none", "repr", "rand", "distill", "reprfree", "randfree"])
    ap.add_argument("--input", default="none", choices=["none", "repr", "rand", "reprtrit", "randtrit"])
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the latent regression")
    ap.add_argument("--bytes", type=float, default=8e6)
    ap.add_argument("--batch_bytes", type=int, default=8192)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--rlr", type=float, default=1e-3)
    ap.add_argument("--qa", type=float, default=0.5)
    ap.add_argument("--qb", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--eval_every", type=int, default=500)
    a = ap.parse_args()
    cfg = dict(SMALL, variant=a.variant, V=0, T=a.ctx)
    cfg.update(json.loads(a.cfg))
    tr, va, _, _ = exp.load(dict(cfg, variant="byte"), a.data)
    dict(teacher=train_teacher, student=train_student, probe=probe)[a.mode](a, cfg, tr, va)


if __name__ == "__main__":
    main()
