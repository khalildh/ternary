"""Where should byte chunks end? A small-scale replication of Cartesia's H-Net ablations (docs/byte_level.md,
"Chunking: learned, entropy, frozen, fixed"), ternary (BitNet b1.58) weights, CPU/JAX.

Every byte model here has the same 1-stage hierarchy (H-Net, Hwang et al. 2025): a byte encoder (Le causal blocks,
width d), a chunker that keeps the encoder states at chunk starts, a main network (L blocks, width D) over the
chunks, a dechunker that hands each byte the main output of the chunk it is in, a residual from the encoder, a byte
decoder (Ld blocks) and a 256-way softmax. Only the chunk boundaries differ:

  fixed    a chunk starts every N bytes (MEGABYTE-like patches in the same architecture)
  learned  H-Net's router, trained end to end: p_t = (1 - cos(W_q x_t, W_k x_{t-1})) / 2, a chunk starts where
           p_t >= 1/2; the main output is smoothed by an EMA with rate p at each chunk start and scaled by the
           straight-through confidence (p or 1 - p); a ratio loss (weight --alpha) holds the rate near 1/N
  entropy  BLT-like: a chunk starts where a separately trained byte model's next-byte entropy is above a threshold,
           the threshold set on the training bytes for a rate of 1/N (boundaries from `bounds`)
  frozen   the boundaries of a separately trained `learned` model's router, fixed (boundaries from `bounds`)
and two references:
  iso      an isotropic byte transformer (no chunks): also the entropy proxy
  tok      BPE tokens (V, byte-level, with the GPT-2 pretokenization regex), the main network over tokens
  toknp    the same BPE without pretokenization (the merges may cross spaces and punctuation)

The main network has M = 1.5 T / N chunk slots for every chunked model: a window with more chunk starts merges the
excess into its last slot (counted as `overflow`), a window with fewer leaves slots empty (causal attention, so
empty slots after the real ones change nothing). Metrics: bits per byte on the held-out 5% of --data, and on each
--ood file (code in languages the models never saw).

    python -m bytelevel.hnet train MODE --data mix.txt --ood a.txt b.txt --out run.json [--save run.pkl] [--bounds b.npz]
    python -m bytelevel.hnet bounds --model run.pkl --data mix.txt --ood a.txt b.txt --out b.npz
"""

import argparse, json, math, pickle, time
import numpy as np
import jax, jax.numpy as jnp
import optax
from bytelevel import exp
from bytelevel.exp import init_block, init_linear, rmsnorm, stack, count, LN2

CHUNKED = ("fixed", "learned", "entropy", "frozen")
TOK = ("tok", "toknp")


def ff(d):
    return int(d * 2.75) // 16 * 16


# ---------------- models ----------------
def init(cfg, key):
    k = iter(jax.random.split(key, 64))
    mode, T = cfg["mode"], cfg["T"]
    if mode in TOK:
        return exp.init(dict(cfg, variant="tok"), next(k))
    if mode == "iso":
        di = cfg["Di"]
        return dict(emb=jax.random.normal(next(k), (256, di)) * 0.02, pos=jax.random.normal(next(k), (T, di)) * 0.02,
                    blocks=[init_block(next(k), di, ff(di)) for _ in range(cfg["Li"])], norm=jnp.ones(di),
                    head=jax.random.normal(next(k), (256, di)) * 0.02)
    D, d = cfg["D"], cfg["d"]
    p = dict(emb=jax.random.normal(next(k), (256, d)) * 0.02, pos=jax.random.normal(next(k), (T, d)) * 0.02,
             enc=[init_block(next(k), d, ff(d)) for _ in range(cfg["Le"])], enorm=jnp.ones(d),
             cin=init_linear(next(k), D, d), gpos=jax.random.normal(next(k), (cfg["M"], D)) * 0.02,
             glob=[init_block(next(k), D, ff(D)) for _ in range(cfg["L"])], gnorm=jnp.ones(D),
             cout=init_linear(next(k), d, D), res=init_linear(next(k), d, d),
             dec=[init_block(next(k), d, ff(d)) for _ in range(cfg["Ld"])], dnorm=jnp.ones(d),
             head=jax.random.normal(next(k), (256, d)) * 0.02)
    if mode == "learned":  # H-Net starts W_q, W_k at the identity
        p["wq"], p["wk"] = jnp.eye(d), jnp.eye(d)
    return p


def router(p, xh):
    """Boundary probabilities p_t (B, T): (1 - cos(q_t, k_{t-1})) / 2, p_0 = 1."""
    q, k = xh @ p["wq"].T, xh @ p["wk"].T
    q = q / (jnp.linalg.norm(q, axis=-1, keepdims=True) + 1e-6)
    k = k / (jnp.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
    cos = jnp.sum(q[:, 1:] * k[:, :-1], -1)
    return jnp.concatenate([jnp.ones_like(cos[:, :1]), 0.5 * (1 - cos)], 1)


def encode(p, inp, cfg):
    h = p["emb"][inp] + p["pos"][: inp.shape[1]]
    return rmsnorm(p["enorm"], stack(p["enc"], h, cfg["Hl"]))


def forward(p, x, cfg, bnd=None):
    """The nll (nats) of each byte of x[:, 1:] given x[:, :-1] (B, T + 1), (B, T), and stats. bnd: (B, T) chunk starts (entropy /
    frozen modes)."""
    inp, y = x[:, :-1], x[:, 1:]
    B, T = inp.shape
    mode = cfg["mode"]
    if mode == "iso":
        h = p["emb"][inp] + p["pos"][:T]
        h = rmsnorm(p["norm"], stack(p["blocks"], h, cfg["Hi"]))
        lp = jax.nn.log_softmax(h @ p["head"].T, -1)
        return -jnp.take_along_axis(lp, y[..., None], -1)[..., 0], {}
    M, N = cfg["M"], cfg["N"]
    xh = encode(p, inp, cfg)
    if mode == "learned":
        pr = router(p, xh)
        b = pr >= 0.5
    elif mode == "fixed":
        b = jnp.broadcast_to(jnp.arange(T) % N == 0, (B, T))
    else:
        b = jnp.asarray(bnd).astype(bool)
    b = b.at[:, 0].set(True)
    raw_rate = b.mean()
    b = b & (jnp.cumsum(b, 1) <= M)  # the excess merges into the last slot
    c = jnp.cumsum(b, 1) - 1  # chunk index of each byte
    n = c[:, -1] + 1
    slot = jnp.where(b, c, M)
    pos = jnp.zeros((B, M), jnp.int32).at[jnp.arange(B)[:, None], slot].set(
        jnp.broadcast_to(jnp.arange(T, dtype=jnp.int32), (B, T)), mode="drop")
    valid = (jnp.arange(M)[None] < n[:, None])[..., None]
    z = jnp.take_along_axis(xh, pos[..., None], 1) * valid
    g = z @ p["cin"].T + p["gpos"]
    g = rmsnorm(p["gnorm"], stack(p["glob"], g, cfg["H"])) @ p["cout"].T
    if mode == "learned":  # EMA over chunks: zbar_k = P_k g_k + (1 - P_k) zbar_{k-1}
        P = jnp.take_along_axis(pr, pos, 1)[..., None]
        comb = lambda l, r: (l[0] * r[0], r[0] * l[1] + r[1])
        _, g = jax.lax.associative_scan(comb, (1 - P, P * g), axis=1)
    up = jnp.take_along_axis(g, c[..., None], 1)
    stats = dict(rate=raw_rate, overflow=1.0 - b.mean() / raw_rate)
    if mode == "learned":
        conf = jnp.where(b, pr, 1 - pr)[..., None]
        up = up * (conf + jax.lax.stop_gradient(1 - conf))  # forward 1, gradient to the router
        F, G = raw_rate, pr.mean()
        stats["ratio_loss"] = N / (N - 1) * ((N - 1) * F * G + (1 - F) * (1 - G))
    h = up + xh @ p["res"].T
    h = rmsnorm(p["dnorm"], stack(p["dec"], h, cfg["Hl"]))
    lp = jax.nn.log_softmax(h @ p["head"].T, -1)
    return -jnp.take_along_axis(lp, y[..., None], -1)[..., 0], stats


def nll(p, x, cfg, bnd=None):
    if cfg["mode"] in TOK:
        return exp.nll_fn(p, x, dict(cfg, variant="tok")), {}
    l, s = forward(p, x, cfg, bnd)
    return l.sum(), s


def flops_per_byte(cfg, p, bpt):
    """Forward matmul FLOPs (2 * MACs, attention scores included) per byte: the computed M slots, and the
    chunks actually used (at the target rate 1 / N)."""
    if cfg["mode"] in TOK:
        f = exp.flops_per_byte(dict(cfg, variant="tok"), p, bpt)
        return f, f
    T = cfg["T"]
    if cfg["mode"] == "iso":
        f = 2 * (count(p["blocks"]) + count(p["head"])) + cfg["Li"] * 4 * T / 2 * cfg["Di"]
        return f, f
    d, D, M, N = cfg["d"], cfg["D"], cfg["M"], cfg["N"]
    outer = 2 * (count(p["enc"]) + count(p["dec"]) + count(p["res"]) + count(p["head"])) \
        + (cfg["Le"] + cfg["Ld"]) * 4 * T / 2 * d
    slot = 2 * (count(p["glob"]) + count(p["cin"]) + count(p["cout"]))
    return outer + (slot + cfg["L"] * 4 * M / 2 * D) * M / T, outer + (slot + cfg["L"] * 4 * (T / N) / 2 * D) / N


# ---------------- data ----------------
def load_tok(path, oods, V, pretok):
    """BPE (exp.load's, with or without the GPT-2 regex) trained on the train 95% of path: train / val / ood ids,
    bytes per train token and nbytes(ids)."""
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    raw = open(path, "rb").read()
    cut = int(len(raw) * 0.95)
    while cut < len(raw) and (raw[cut] & 0xC0) == 0x80:
        cut += 1
    trs, vas = raw[:cut].decode(), raw[cut:].decode()
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=pretok)
    tk.decoder = decoders.ByteLevel()
    size = 100000 if pretok else 4000  # without the regex every chunk is one BPE "word": keep them short
    chunks = lambda s: [s[i:i + size] for i in range(0, len(s), size)]
    tk.train_from_iterator(chunks(trs), trainers.BpeTrainer(vocab_size=V, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    enc = lambda s: np.array([i for c in chunks(s) for i in tk.encode(c).ids], np.int32)
    bmap = {c: 1 for c in pre_tokenizers.ByteLevel.alphabet()}
    tlen = np.array([sum(bmap.get(ch, 0) for ch in tk.id_to_token(i)) for i in range(tk.get_vocab_size())], np.int64)
    t = enc(trs)
    sets = {"val": enc(vas)}
    for o in oods:
        sets[o] = enc(open(o, "rb").read().decode())
    assert int(tlen[sets["val"]].sum()) == len(vas.encode())
    return t, sets, (cut / len(t)), (lambda ids: int(tlen[ids].sum())), tk


def load_bytes(path, oods):
    raw = open(path, "rb").read()
    cut = int(len(raw) * 0.95)
    while cut < len(raw) and (raw[cut] & 0xC0) == 0x80:
        cut += 1
    u8 = lambda b: np.frombuffer(b, np.uint8).astype(np.int32)
    sets = {"val": u8(raw[cut:])}
    for o in oods:
        sets[o] = u8(open(o, "rb").read())
    return u8(raw[:cut]), sets, cut


def key_of(path):
    return path.rsplit("/", 1)[-1].rsplit(".", 1)[0]


# ---------------- train ----------------
def train(a):
    cfg = dict(mode=a.mode, D=128, L=4, H=4, d=64, Le=1, Ld=1, Hl=2, Di=128, Li=2, Hi=4, N=4, V=4096,
               emb="table", head="tied", alpha=a.alpha)
    cfg.update(json.loads(a.cfg))
    if a.mode in TOK:
        tr, sets, bpt, nbytes, _ = load_tok(a.data, a.ood, cfg["V"], a.mode == "tok")
        cfg["T"] = int(round(a.ctx / bpt / 16) * 16)
        bounds = None
    else:
        tr, sets, cut = load_bytes(a.data, a.ood)
        bpt, nbytes = 1.0, len
        cfg["T"] = a.ctx
        bounds = None
        if a.mode in ("entropy", "frozen"):
            z = np.load(a.bounds)
            bounds = {"train": z["data"][:cut], "val": z["data"][cut:], **{o: z[key_of(o)] for o in a.ood}}
    cfg["M"] = int(1.5 * cfg["T"] / cfg["N"])
    T = cfg["T"]
    B = max(1, round(a.batch_bytes / (T * bpt)))
    steps = int(a.bytes / (B * T * bpt))
    p = init(cfg, jax.random.PRNGKey(a.seed))
    fpb = flops_per_byte(cfg, p, bpt)
    print(json.dumps(dict(cfg=cfg, bytes_per_unit=bpt, B=B, steps=steps, params=count(p), fwd_flops_per_byte=fpb)),
          flush=True)
    warmup = min(200, steps // 10)
    sched = optax.warmup_cosine_decay_schedule(0, a.lr, warmup, steps, a.lr * 0.05)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, 0.9, 0.95, weight_decay=0.05))
    st = opt.init(p)

    def loss(q, x, bnd):
        l, s = nll(q, x, cfg, bnd)
        aux = cfg["alpha"] * s["ratio_loss"] * x[:, 1:].size if "ratio_loss" in s else 0.0
        return l + aux, (l, s)

    @jax.jit
    def step(p, st, x, bnd):
        (_, (l, s)), g = jax.value_and_grad(loss, has_aux=True)(p, x, bnd)
        u, st = opt.update(g, st, p)
        return optax.apply_updates(p, u), st, l, s

    ev = jax.jit(lambda p, x, bnd: nll(p, x, cfg, bnd))

    def evaluate(p, name):
        units, bset = sets[name], (bounds[name] if bounds is not None else None)
        n = (len(units) - 1) // T
        tot, st_ = 0.0, []
        for i in range(0, n, 16):
            idx = range(i, min(n, i + 16))
            x = np.stack([units[j * T: j * T + T + 1] for j in idx])
            bnd = np.stack([bset[j * T: j * T + T] for j in idx]) if bset is not None else None
            l, s = ev(p, x, bnd)
            tot += float(l)
            if "rate" in s:
                st_.append((float(s["rate"]), float(s["overflow"]), len(idx)))
        lab = key_of(name) if name != "val" else name
        r = {lab + "_bpb": tot / LN2 / nbytes(units[1: n * T + 1])}
        if st_:
            w = sum(k for *_, k in st_)
            r[lab + "_bytes_per_chunk"] = w / sum(rt * k for rt, _, k in st_)
            r[lab + "_overflow"] = sum(o * k for _, o, k in st_) / w
        return r

    def evaluate_all(p):
        r = {}
        for name in sets:
            r.update(evaluate(p, name))
        return r

    rng = np.random.default_rng(a.seed)
    t0, log = time.time(), []
    for s in range(1, steps + 1):
        starts = rng.integers(0, len(tr) - T - 1, B)
        x = np.stack([tr[i:i + T + 1] for i in starts])
        bnd = np.stack([bounds["train"][i:i + T] for i in starts]) if bounds is not None else None
        p, st, l, sts = step(p, st, x, bnd)
        if s % a.log_every == 0 or s == steps:
            r = dict(step=s, train_bpb=float(l) / LN2 / (B * T * bpt), sec=round(time.time() - t0))
            if "rate" in sts:
                r["bytes_per_chunk"] = 1 / float(sts["rate"])
                r["overflow"] = float(sts["overflow"])
            if s % a.eval_every == 0 or s == steps:
                r.update(evaluate_all(p))
            print(json.dumps(r), flush=True)
            log.append(r)
    json.dump(dict(cfg=cfg, seed=a.seed, bpt=bpt, fwd_flops_per_byte=fpb, params=count(p), log=log,
                   final=log[-1]), open(a.out, "w"), indent=1)
    if a.save:
        pickle.dump(dict(cfg=cfg, p=jax.tree_util.tree_map(np.asarray, p)), open(a.save, "wb"))


# ---------------- boundaries for the entropy / frozen modes ----------------
def boundary_scores(p, cfg, units, ctx=128):
    """A score per byte of units, computed in windows of T bytes with stride T - ctx (every byte but the first ctx
    sees at least ctx bytes of context): iso, the entropy (nats) of its prediction of the byte; learned, the
    router's p. Byte 0 always starts a chunk (+inf, or p = 1)."""
    T, half = cfg["T"], ctx
    if cfg["mode"] == "iso":
        def f(x):
            h = p["emb"][x] + p["pos"][: x.shape[1]]
            h = rmsnorm(p["norm"], stack(p["blocks"], h, cfg["Hi"]))
            lp = jax.nn.log_softmax(h @ p["head"].T, -1)
            ent = -(jnp.exp(lp) * lp).sum(-1)  # position j: the entropy of byte j + 1
            return jnp.concatenate([jnp.full((x.shape[0], 1), jnp.inf), ent[:, :-1]], 1)
    else:
        f = lambda x: router(p, encode(p, x, cfg))
    f = jax.jit(f)
    out = np.full(len(units), np.inf, np.float32)
    starts = list(range(0, max(1, len(units) - T + 1), T - half))
    for i in range(0, len(starts), 32):
        ss = starts[i:i + 32]
        sc = np.asarray(f(np.stack([units[s:s + T] for s in ss])))
        for s, row in zip(ss, sc):
            lo = 0 if s == 0 else half
            out[s + lo: s + T] = row[lo:]
    tail = len(units) - (starts[-1] + T)  # the last bytes: one more window ending at the end
    if tail > 0:
        s = len(units) - T
        out[s + half:] = np.asarray(f(units[None, s:]))[0, half:]
    return out


def bounds(a):
    m = pickle.load(open(a.model, "rb"))
    cfg, p = m["cfg"], jax.tree_util.tree_map(jnp.asarray, m["p"])
    data = np.frombuffer(open(a.data, "rb").read(), np.uint8).astype(np.int32)
    raw = open(a.data, "rb").read()
    cut = int(len(raw) * 0.95)
    while cut < len(raw) and (raw[cut] & 0xC0) == 0x80:
        cut += 1
    sets = {"data": data, **{key_of(o): np.frombuffer(open(o, "rb").read(), np.uint8).astype(np.int32) for o in a.ood}}
    scores = {k: boundary_scores(p, cfg, u) for k, u in sets.items()}
    if cfg["mode"] == "iso":  # threshold on the training bytes: a chunk start every --bpc (default N) bytes on average
        tr = scores["data"][:cut]
        thr = float(np.quantile(tr[np.isfinite(tr)], 1 - 1 / (a.bpc or cfg["N"])))
    else:
        thr = 0.5
    out = {k: (s >= thr).astype(np.uint8) for k, s in scores.items()}
    info = dict(threshold=thr, **{k + "_bytes_per_chunk": float(len(b) / b.sum()) for k, b in out.items()})
    print(json.dumps(info), flush=True)
    np.savez_compressed(a.out, **out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("mode", choices=CHUNKED + TOK + ("iso",))
    t.add_argument("--data", required=True)
    t.add_argument("--ood", nargs="*", default=[])
    t.add_argument("--bounds", help="entropy / frozen: the boundaries (.npz of `bounds`)")
    t.add_argument("--bytes", type=float, default=8e6)
    t.add_argument("--batch_bytes", type=int, default=8192)
    t.add_argument("--ctx", type=int, default=512)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--alpha", type=float, default=0.03, help="learned: ratio loss weight")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--cfg", default="{}")
    t.add_argument("--log_every", type=int, default=50)
    t.add_argument("--eval_every", type=int, default=500)
    t.add_argument("--out", required=True)
    t.add_argument("--save", help="pickle the trained parameters (a proxy for `bounds`)")
    b = sub.add_parser("bounds")
    b.add_argument("--model", required=True)
    b.add_argument("--data", required=True)
    b.add_argument("--ood", nargs="*", default=[])
    b.add_argument("--out", required=True)
    b.add_argument("--bpc", type=float, help="iso: bytes per chunk on the training bytes (default N); e.g. a frozen set's rate")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else bounds(a)


if __name__ == "__main__":
    main()
