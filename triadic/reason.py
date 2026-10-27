"""Implicit two-hop reasoning with a looped all-triadic model (DiscoLoop's symbolic task), JAX on CPU.

Task (DiscoLoop, after Wang et al.'s grokked-transformer setup): two entity graphs, ID and OOD, sharing the
relations; every entity has one neighbour per relation. Training: every fact of both graphs as
"PAD e r ?" -> nxt[e, r] (train_atom) and a fraction of the ID two-hop questions "e r1 r2 ?" ->
nxt[nxt[e, r1], r2] (train_id). Tests: held-out ID two-hop questions (test_id) and OOD two-hop questions,
whose facts were only ever seen alone (test_ood). Loss and accuracy on the answer position only.

Models (`--arch`, or per layer with `--mixers attn,tripos --ffns mlp,tri`):
  tri    triadic mixer (delta-rule cube keyed by tokens t and t-1, train_memory.py's TriadicMemory) +
         triadic FFN ((x⊗y) · C); the mixer is computed in its exact kernel form: S starts empty, so
         read(S_t; a, b) = Σ_{s<t} (a_s·a)(b_s·b) u_s with u_s the delta-rule write of step s
  attn   causal softmax attention + SwiGLU MLP (the standard transformer, as in DiscoLoop)
  tripos as tri, but each token writes at address (its content code, a learned code of its position) and
         queries both axes from the current token: lookups by position, by content, or both
  attn-tri  causal softmax attention + triadic FFN (the cube as the model's fact store, attention to gather)
Looping (`--loops K`): the layer stack fθ runs K times with shared weights. `--phi`: DiscoLoop's hand-off
between loops at every position, h <- h + α · softmax(norm(h) Wᵀ) W through the tied embedding W
(`soft`), or the argmax token's embedding with a straight-through gradient (`hard`). α: `--alpha` fixed,
or `learn` (a per-token gate 2·sigmoid(w·h + b), b initialized at 0, i.e. α = 1).
`--cot`: chain of thought instead: "e r1 r2 ? b c", trained with teacher forcing (the bridge b at '?',
the answer c after b; facts as "e r PAD ? ans"), tested by generating b and then reading c.
`--phi reset`: loop 2 restarts from the token embeddings with the last position ('?') replaced by the token loop 1
answers there (argmax, straight-through): a CoT step without an extra position.
`--phi requery` (implicit, 4-token rows): loop 2 restarts from "b r2 PAD ?" with b loop 1's answer (argmax,
straight-through): the second hop asked as a fact, in the layout of `--aligned-atoms` facts.
`--bridge-loss W` (implicit, loops >= 2): loop 1's readout is also trained to give the first hop (the bridge of a
two-hop question, a fact's answer), so the hand-off passes a supervised intermediate token: an internal CoT.
`--ce fixed`: Barron et al.'s cross-entropy (arXiv:2610.31642): softplus(-m) with m the target logit minus the
log-sum-exp of the others, so the target's gradient does not round to 0 past fp32's precision cliff (m ~ 16.6)
while the other gradients stay positive ("Softmax Collapse", the cause of Slingshot spikes under Adam).
`--tern`: threshold-ternary codes (|x| > rms(x), train_memory.py's --thresh 1) in the triadic layers,
annealed in over the first `--anneal` fraction of training, evaluated fully ternary.

usage: python triadic/reason.py --arch tri --layers 2 --loops 2 --phi soft --steps 20000
"""

import argparse
import math
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

PAD, Q = 0, 1


def make_data(a, rng):
    R, E = a.relations, a.entities
    rel0, ent0 = 2, 2 + R                       # token ids: PAD, ?, relations, ID entities, OOD entities
    nxt = {g: rng.integers(E, size=(E, R)) for g in ("id", "ood")}
    off = {"id": ent0, "ood": ent0 + E}
    if a.cot:   # 5 inputs + the second target (-1: none): "e r PAD ? ans" and "e r1 r2 ? b c"
        atoms = [(off[g] + e, rel0 + r, PAD, Q, off[g] + nxt[g][e, r], -1) for g in ("id", "ood") for e in range(E) for r in range(R)]
    else:
        if a.aligned_atoms:   # "e r PAD ?": the entity and relation where a two-hop question has them
            atoms = [(off[g] + e, rel0 + r, PAD, Q, off[g] + nxt[g][e, r], off[g] + nxt[g][e, r]) for g in ("id", "ood")
                     for e in range(E) for r in range(R)]
        else:                 # "PAD e r ?" (README sections 28-38)
            atoms = [(PAD, off[g] + e, rel0 + r, Q, off[g] + nxt[g][e, r], off[g] + nxt[g][e, r]) for g in ("id", "ood")
                     for e in range(E) for r in range(R)]   # 6th column: the first hop's result (for --bridge-loss)

    def twohop(g, e, r1, r2):
        b = nxt[g][e, r1]
        if a.cot:
            return (off[g] + e, rel0 + r1, rel0 + r2, Q, off[g] + b, off[g] + nxt[g][b, r2])
        return (off[g] + e, rel0 + r1, rel0 + r2, Q, off[g] + nxt[g][b, r2], off[g] + b)

    allid = [twohop("id", e, r1, r2) for e in range(E) for r1 in range(R) for r2 in range(R)]
    perm = rng.permutation(len(allid))
    ntr = int(a.train_frac * len(allid))
    train_id = [allid[i] for i in perm[:ntr]]
    test_id = [allid[i] for i in perm[ntr:ntr + a.n_test]]
    test_ood = [twohop("ood", *t) for t in zip(rng.integers(E, size=a.n_test), rng.integers(R, size=a.n_test),
                                               rng.integers(R, size=a.n_test))]
    arr = lambda L: np.array(L, np.int32)
    vocab = ent0 + 2 * E
    return {"train": arr(atoms + train_id), "train_atom": arr(atoms), "train_id": arr(train_id),
            "test_id": arr(test_id), "test_ood": arr(test_ood)}, vocab


def rmsnorm(x, g):
    return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6) * g


def l2norm(x):
    return x * jax.lax.rsqrt(jnp.sum(x * x, -1, keepdims=True) + 1e-6)


def code(x, tern, mix):
    """Float unit code, or threshold-ternary unit code with a straight-through gradient (mix in [0, 1])."""
    soft = l2norm(x)
    if not tern:
        return soft
    rms = jnp.sqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-12)
    t = jnp.where(jnp.abs(x) > rms, jnp.sign(x), 0.0)
    hard = t * jax.lax.rsqrt(jnp.maximum(jnp.sum(t * t, -1, keepdims=True), 1.0))
    return soft + mix * jax.lax.stop_gradient(hard - soft)


def init(a, vocab, key):
    D, H, L = a.dim, a.heads, a.layers
    dk, fk = a.dk, a.ffn_dk
    ks = iter(jax.random.split(key, 64 * L + 8))
    nrm = lambda shape, std=0.02: jax.random.normal(next(ks), shape) * std
    out_std = 0.02 / math.sqrt(2 * L)
    layers = []
    for mixer, ffn in zip(a.mixer_list, a.ffn_list):
        p = {"n1": jnp.ones(D), "n2": jnp.ones(D)}
        if mixer in ("tri", "tripos"):
            if mixer == "tripos":
                p["pk"] = nrm((5, H * dk), 1.0)          # one learned position code per slot and head
            p.update(wx=nrm((D, H * dk)), wy=nrm((D, H * dk)), wqx=nrm((D, H * dk)), wqy=nrm((D, H * dk)),
                     wv=nrm((D, D)), wb=nrm((D, H)), bb=jnp.zeros(H), on=jnp.ones(D // H), wo=nrm((D, D), out_std))
        else:
            p.update(wq=nrm((D, D)), wk=nrm((D, D)), wv=nrm((D, D)), wo=nrm((D, D), out_std))
        if ffn == "tri":
            p.update(fx=nrm((D, fk)), fy=nrm((D, fk)), C=nrm((fk * fk, D), out_std))
        else:
            F = int(D * 8 / 3) // 32 * 32
            p.update(w1=nrm((D, F)), w3=nrm((D, F)), w2=nrm((F, D), out_std))
        layers.append(p)
    return {"emb": nrm((vocab, D)), "pos": nrm((5 if a.cot else 4, D)), "norm": jnp.ones(D), "layers": layers,
            "gate_w": jnp.zeros(D), "gate_b": jnp.zeros(()), "phi_norm": jnp.ones(D)}


def tri_mixer(p, h, a, mix, kind):
    B, T, D = h.shape
    H, dk, dh = a.heads, a.dk, D // a.heads
    prev = jnp.concatenate([jnp.zeros((B, 1, D)), h[:, :-1]], 1)
    hd = lambda z, e: z.reshape(B, T, H, e)
    if kind == "tripos":     # address (content, position): both query codes from the current token
        kx = code(hd(h @ p["wx"], dk), a.tern, mix)
        ky = code(jnp.broadcast_to(p["pk"][:T].reshape(1, T, H, dk), (B, T, H, dk)), a.tern, mix)
        qx, qy = code(hd(h @ p["wqx"], dk), a.tern, mix), code(hd(h @ p["wqy"], dk), a.tern, mix)
    else:                    # address (token t, token t-1)
        kx, ky = code(hd(h @ p["wx"], dk), a.tern, mix), code(hd(prev @ p["wy"], dk), a.tern, mix)
        qx, qy = code(hd(h @ p["wqx"], dk), a.tern, mix), code(hd(prev @ p["wqy"], dk), a.tern, mix)
    v = hd(h @ p["wv"], dh)
    beta = jax.nn.sigmoid(h @ p["wb"] + p["bb"])[..., None]                       # B,T,H,1
    us, outs = [], []
    for t in range(T):                                                             # kernel form of the cube
        if us:
            U = jnp.stack(us, 1)                                                   # B,t,H,dh
            sim = jnp.einsum("bshk,bhk->bsh", kx[:, :t], kx[:, t]) * jnp.einsum("bshk,bhk->bsh", ky[:, :t], ky[:, t])
            est = jnp.einsum("bsh,bshv->bhv", sim, U)
        else:
            est = jnp.zeros((B, H, dh))
        us.append(beta[:, t] * (v[:, t] - est))
        U = jnp.stack(us, 1)
        sim = jnp.einsum("bshk,bhk->bsh", kx[:, :t + 1], qx[:, t]) * jnp.einsum("bshk,bhk->bsh", ky[:, :t + 1], qy[:, t])
        outs.append(jnp.einsum("bsh,bshv->bhv", sim, U))
    o = rmsnorm(jnp.stack(outs, 1), p["on"])                                       # B,T,H,dh
    return o.reshape(B, T, D) @ p["wo"]


def tri_ffn(p, h, a, mix):
    x, y = code(h @ p["fx"], a.tern, mix), code(h @ p["fy"], a.tern, mix)
    xy = (x[..., :, None] * y[..., None, :]).reshape(*h.shape[:-1], -1)
    return math.sqrt(h.shape[-1]) * (xy @ p["C"])


def quantize_vec(z, bits):
    """Each vector (last axis) in `bits` bits per entry: 2 = ternary times the vector's mean |entry| (absmean,
    as BitNet), more = symmetric uniform levels times max |entry|."""
    if bits == 2:
        sc = jnp.mean(jnp.abs(z), -1, keepdims=True) + 1e-12
        return jnp.clip(jnp.round(z / sc), -1, 1) * sc
    L = 2 ** (bits - 1) - 1
    sc = jnp.max(jnp.abs(z), -1, keepdims=True) / L + 1e-12
    return jnp.round(z / sc) * sc


def attn(p, h, a):
    B, T, D = h.shape
    H, dh = a.heads, D // a.heads
    hd = lambda z: z.reshape(B, T, H, dh)
    q, k, v = hd(h @ p["wq"]), hd(h @ p["wk"]), hd(h @ p["wv"])
    if getattr(a, "kv_bits", 0):   # the cache's keys and values stored in few bits, straight-through
        k = k + jax.lax.stop_gradient(quantize_vec(k, a.kv_bits) - k)
        v = v + jax.lax.stop_gradient(quantize_vec(v, a.kv_bits) - v)
    s = jnp.einsum("bthd,bshd->bhts", q, k) / math.sqrt(dh)
    s = jnp.where(jnp.tril(jnp.ones((T, T), bool)), s, -1e9)
    return jnp.einsum("bhts,bshd->bthd", jax.nn.softmax(s, -1), v).reshape(B, T, D) @ p["wo"]


def mlp(p, h):
    return (jax.nn.silu(h @ p["w1"]) * (h @ p["w3"])) @ p["w2"]


def resolve_layers(a):
    """Per-layer mixer and FFN lists from --arch, overridden by --mixers / --ffns."""
    mixer, ffn = {"tri": ("tri", "tri"), "tripos": ("tripos", "tri"), "attn": ("attn", "mlp"),
                  "attn-tri": ("attn", "tri")}[a.arch]
    a.mixer_list = a.mixers.split(",") if a.mixers else [mixer] * a.layers
    a.ffn_list = a.ffns.split(",") if a.ffns else [ffn] * a.layers
    assert len(a.mixer_list) == len(a.ffn_list) == a.layers, "--mixers / --ffns need one entry per layer"


def forward(params, tok, a, mix, loops=None):
    """Logits at every position after each loop (list), so a loop's own readout can be inspected."""
    W = params["emb"]
    x = W[tok] + params["pos"]
    outs = []
    K = loops or a.loops
    for k in range(K):
        for p, mixer, ffn in zip(params["layers"], a.mixer_list, a.ffn_list):
            h = rmsnorm(x, p["n1"])
            x = x + (tri_mixer(p, h, a, mix, mixer) if mixer in ("tri", "tripos") else attn(p, h, a))
            h = rmsnorm(x, p["n2"])
            x = x + (tri_ffn(p, h, a, mix) if ffn == "tri" else mlp(p, h))
        logits = rmsnorm(x, params["norm"]) @ W.T
        outs.append(logits)
        if k < K - 1 and a.phi == "requery":   # loop 2 asks the second hop as a fact: "bridge r2 PAD ?"
            pr = jax.nn.softmax(logits[:, -1], -1)
            pr = pr + jax.lax.stop_gradient(jax.nn.one_hot(jnp.argmax(pr, -1), W.shape[0]) - pr)
            q = jnp.stack([tok[:, 0], tok[:, 2], jnp.full_like(tok[:, 0], PAD), tok[:, 3]], 1)   # placeholder, r2, PAD, ?
            x = (W[q] + params["pos"]).at[:, 0].set(pr @ W + params["pos"][0])
        elif k < K - 1 and a.phi == "reset":   # restart from the tokens, the last one replaced by loop 1's answer
            pr = jax.nn.softmax(logits[:, -1], -1)                                 # B, V at '?'
            pr = pr + jax.lax.stop_gradient(jax.nn.one_hot(jnp.argmax(pr, -1), W.shape[0]) - pr)
            x = (W[tok] + params["pos"]).at[:, -1].set(pr @ W + params["pos"][tok.shape[1] - 1])
        elif k < K - 1 and a.phi != "none":                                        # DiscoLoop's Φ
            pr = jax.nn.softmax(rmsnorm(x, params["phi_norm"]) @ W.T, -1)
            if a.phi == "hard":
                pr = pr + jax.lax.stop_gradient(jax.nn.one_hot(jnp.argmax(pr, -1), W.shape[0]) - pr)
            alpha = (2 * jax.nn.sigmoid(x @ params["gate_w"] + params["gate_b"])[..., None]
                     if a.alpha == "learn" else float(a.alpha))
            x = x + alpha * (pr @ W)
    return outs


C32 = 16.6   # fp32's precision cliff: past this margin 1 + e^-m rounds to 1 (arXiv:2610.31642)


def margin(logits, t):
    """The target logit minus the log-sum-exp of the other logits (per row)."""
    z_t = jnp.take_along_axis(logits, t[..., None], axis=-1)
    others = jnp.where(jax.nn.one_hot(t, logits.shape[-1], dtype=bool), -jnp.inf, logits - z_t)
    return -jax.nn.logsumexp(others, axis=-1)


def fixed_ce(logits, t):
    """Cross-entropy as softplus(-m) (Barron, Gnanapragasam and Tschannen 2026, arXiv:2610.31642): the target slot
    never enters the sum, so autodiff gives the target gradient -e^-m / (1 + e^-m) = minus the others' sum."""
    return jax.nn.softplus(-margin(logits, t))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="tri", choices=["tri", "tripos", "attn", "attn-tri"])
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--loops", type=int, default=2)
    ap.add_argument("--phi", default="none", choices=["none", "soft", "hard", "reset", "requery"])
    ap.add_argument("--alpha", default="1", help="fixed hand-off weight, or 'learn'")
    ap.add_argument("--tern", action="store_true")
    ap.add_argument("--cot", action="store_true", help="chain of thought: write the bridge, then the answer")
    ap.add_argument("--anneal", type=float, default=0.3)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dk", type=int, default=16)
    ap.add_argument("--ffn-dk", type=int, default=32)
    ap.add_argument("--entities", type=int, default=200, help="per graph")
    ap.add_argument("--relations", type=int, default=10)
    ap.add_argument("--train-frac", type=float, default=0.5, help="fraction of ID two-hop questions trained on")
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--ce", default="std", choices=["std", "fixed"], help="cross-entropy: optax's, or "
                    "arXiv:2610.31642's softplus(-margin) form, exact past fp32's precision cliff")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mixers", help="per-layer mixers, e.g. attn,tripos (overrides --arch)")
    ap.add_argument("--ffns", help="per-layer FFNs, e.g. mlp,tri (overrides --arch)")
    ap.add_argument("--save", help="pickle the trained parameters and arguments to this file")
    ap.add_argument("--aligned-atoms", action="store_true", help="implicit mode: facts as 'e r PAD ?' (aligned with "
                    "two-hop 'e r1 r2 ?', as in the CoT format) instead of 'PAD e r ?'")
    ap.add_argument("--bridge-loss", type=float, default=0.0, help="weight of a loss making loop 1's readout predict "
                    "the first hop (the bridge of a two-hop question, the answer of a fact): an internal CoT")
    ap.add_argument("--kv-bits", type=int, default=0, help="attention keys and values stored in this many bits "
                    "(2 = ternary), trained straight-through")
    a = ap.parse_args()
    resolve_layers(a)

    rng = np.random.default_rng(a.seed)
    data, vocab = make_data(a, rng)
    params = init(a, vocab, jax.random.PRNGKey(a.seed))
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    sched = optax.join_schedules([optax.linear_schedule(0.0, a.lr, 500), optax.constant_schedule(a.lr)], [500])
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=a.wd))
    ost = opt.init(params)

    ce = optax.softmax_cross_entropy_with_integer_labels if a.ce == "std" else fixed_ce

    def loss_fn(params, batch, mix):   # -> loss, margins of the answer readout (aux, for the cliff statistics)
        if a.cot:   # teacher forcing: the bridge (or a fact's answer) at '?', then the answer after the bridge
            logits = forward(params, batch[:, :5], a, mix)[-1]
            m = batch[:, 5] >= 0
            loss = (ce(logits[:, 3], batch[:, 4]).sum() + (ce(logits[:, 4], jnp.maximum(batch[:, 5], 0)) * m).sum()) / (len(batch) + m.sum())
            return loss, margin(logits[:, 3], batch[:, 4])
        outs = forward(params, batch[:, :4], a, mix)
        loss = ce(outs[-1][:, -1], batch[:, 4]).mean()
        if a.bridge_loss and len(outs) > 1:   # loop 1's readout must give the first hop: the bridge, or a fact's answer
            loss = loss + a.bridge_loss * ce(outs[0][:, -1], batch[:, 5]).mean()
        return loss, margin(outs[-1][:, -1], batch[:, 4])

    @jax.jit
    def step(params, ost, batch, mix):
        (loss, mg), g = jax.value_and_grad(loss_fn, has_aux=True)(params, batch, mix)
        upd, ost = opt.update(g, ost, params)
        return optax.apply_updates(params, upd), ost, loss, (jnp.median(mg), (mg > C32).mean())

    @jax.jit
    def predict(params, tok):
        return jnp.stack([o[:, -1].argmax(-1) for o in forward(params, tok, a, 1.0)], 0)   # loops x B

    @jax.jit
    def predict_cot(params, tok):   # generate the bridge at '?', feed it back, read the answer
        b = forward(params, tok.at[:, 4].set(PAD), a, 1.0)[-1][:, 3].argmax(-1)
        c = forward(params, tok.at[:, 4].set(b), a, 1.0)[-1][:, 4].argmax(-1)
        return b, c

    def acc(name, n=2000):
        d = data[name][:n]
        if a.cot:   # facts: the answer at '?'; two-hop: the generated chain's final answer
            b, c = (np.concatenate(z) for z in zip(*[tuple(map(np.asarray, predict_cot(params, d[i:i + 1000, :5])))
                                                     for i in range(0, len(d), 1000)]))
            return np.array([(b == d[:, 4]).mean() if name == "train_atom" else (c == d[:, 5]).mean()])
        pr = np.concatenate([np.asarray(predict(params, d[i:i + 1000, :4])) for i in range(0, len(d), 1000)], 1)
        return (pr == d[:, 4]).mean(1)                                             # accuracy per loop readout

    tag = (f"arch={a.arch} mixers={','.join(a.mixer_list)} ffns={','.join(a.ffn_list)} layers={a.layers} loops={a.loops} phi={a.phi} alpha={a.alpha} tern={int(a.tern)} kv_bits={a.kv_bits} bridge_loss={a.bridge_loss:g} aligned={int(a.aligned_atoms)} "
           f"cot={int(a.cot)} ce={a.ce} seed={a.seed}")
    print(f"{tag} | params {n_params / 1e3:.0f}k | vocab {vocab}, train {len(data['train'])} "
          f"(atoms {len(data['train_atom'])}, two-hop {len(data['train_id'])}), {a.steps} steps x {a.batch}", flush=True)
    t0, recent, cliff = time.time(), [], []
    for s in range(1, a.steps + 1):
        mix = min(1.0, s / (a.anneal * a.steps)) if a.tern and a.anneal > 0 else 1.0
        batch = data["train"][rng.integers(len(data["train"]), size=a.batch)]
        params, ost, loss, mstat = step(params, ost, jnp.asarray(batch), mix)
        recent.append(float(loss))
        cliff.append(tuple(map(float, mstat)))
        if s % a.eval_every == 0 or s == a.steps:
            r = {k: acc(k) for k in ("train_atom", "train_id", "test_id", "test_ood")}
            f = lambda v: "/".join(f"{x:.3f}" for x in v)
            br = ""
            if a.bridge_loss and not a.cot and a.loops > 1:   # does loop 1 give the bridge on held-out / OOD two-hop?
                bridge = lambda name: float(np.mean(np.asarray(predict(params, data[name][:2000, :4]))[0] == data[name][:2000, 5]))
                br = f" | loop-1 bridge: test_id {bridge('test_id'):.3f} test_ood {bridge('test_ood'):.3f}"
            print(f"step {s:6d} | loss {np.mean(recent[-200:]):.4f} | acc per loop readout: atom {f(r['train_atom'])} "
                  f"train_id {f(r['train_id'])} test_id {f(r['test_id'])} test_ood {f(r['test_ood'])}{br} | margin median {np.mean([c[0] for c in cliff[-200:]]):.1f}, past cliff {np.mean([c[1] for c in cliff[-200:]]):.3f} | {time.time() - t0:.0f}s",
                  flush=True)
    print(f"RESULT {tag} params={n_params} atom={r['train_atom'][-1]:.3f} train_id={r['train_id'][-1]:.3f} "
          f"test_id={r['test_id'][-1]:.3f} test_ood={r['test_ood'][-1]:.3f} time={time.time() - t0:.0f}s", flush=True)
    if a.save:
        import pickle
        with open(a.save, "wb") as f:
            pickle.dump({"params": jax.tree_util.tree_map(np.asarray, params), "args": vars(a)}, f)


if __name__ == "__main__":
    main()
