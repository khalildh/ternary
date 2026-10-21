"""Factored output heads for large vocabularies (two-level and ternary tree) on the token proxy of exp.py.

A token is a leaf of a tree of softmax choices; p(token | h) is the product of the choices on its path. The leaf's
index, written in base 3, is the token's trit id under the head; `leaf_of` (V,) maps BPE ids to leaves (a
permutation table, not the tokenizer's ids, so a regrouping permutes it and nothing else). Heads (--head):
  tied     flat: logits = h E^T (exp.py's default), the baseline
  full     flat with a separate V x D output table
  two      two levels, 3^a groups x 3^b tokens (a = floor(n/2), b = ceil(n/2), n = log3 V): a softmax over the
           groups (rows hg + bias bg), then a softmax over the chosen group's tokens with the token rows tied to E
  tree     a balanced 3-ary tree of depth n, every node a 3-way softmax with its own 3 rows and biases
  tree9    the same with 9-way nodes (2 trits per node), depth ceil(n/2) (a last 3-way level when n is odd)
--G tied|untied (two only): a shared group part of the input embedding, E[t] = R[t] + G[group(t)], G started at 0;
  tied: G is also the head's group rows; untied: separate. The in-group logits use R (G[group] is the same for all
  of a group's tokens, so it cancels there).
Groupings (--assign; leaves of a group / subtree are contiguous):
  id        BPE id order (the bytes, then the merges in the order they were learned)
  random    a random permutation
  freqbal   each node's children carry about equal training frequency (greedy, exact sizes): frequency only
  brown     two-level only: 3^a size-balanced word classes from bigram counts (the class-bigram LM's exchange
            algorithm as hard EM: each pass moves every token to the class that best explains its left and right
            neighbours' classes, under the size cap)
  ctx       context vectors of a trained flat model (--ctx_from RUN, `ctxvec`): per token the mean hidden state just
            before its occurrences (the h the head reads); tokens seen < 50 times are mixed toward the mean of
            their BPE parents' vectors; recursive balanced 3-way k-means (the two-level groups are the top a levels)
--regroup_at F (two only): at fraction F of the steps, re-cluster on the model's own token rows (balanced k-means of
  the unit rows of E into 3^a groups, started at the current groups' centroids so group rows keep their meaning);
  the val loss on a slice is logged right before and after (the bump) and at later evals (the recovery).

    python -m bytelevel.factored_head tokenize --data corpus.txt --V 6561 --out runs/tt/v6561
    python -m bytelevel.factored_head train --tok runs/tt/v6561 --head full --save --out runs/tt/v6561/full_s0
    python -m bytelevel.factored_head ctxvec --tok runs/tt/v6561 --run runs/tt/v6561/full_s0
    python -m bytelevel.factored_head train --tok runs/tt/v6561 --head two --assign ctx --out runs/tt/v6561/two-ctx_s0
    python -m bytelevel.factored_head bench --V 19683 177147
    python -m bytelevel.factored_head summary --root runs/tt --bench runs/tt/bench.json --out bytelevel/results/factored_heads.json

A run prints JSON lines and writes result.json: val bits per byte, bits per byte by token-frequency bucket, and for
factored heads the decoding statistics (decode_stats) and a check that ancestral sampling level by level matches the
product distribution.
"""

import argparse, json, math, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax

from bytelevel import exp

LN2 = math.log(2)
RARE = 50     # ctx: tokens seen fewer times than this lean on their BPE parents


# ---------------- tokenizer ----------------
def make_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True),
                                                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)])
    tk.decoder = decoders.ByteLevel()
    return tk


def token_bytes(tk):
    """Bytes per token id (the byte-level symbols of its string)."""
    from tokenizers import pre_tokenizers
    alpha = set(pre_tokenizers.ByteLevel.alphabet())
    return np.array([sum(ch in alpha for ch in tk.id_to_token(i)) for i in range(tk.get_vocab_size())], np.int64)


def tokenize(data, V, out):
    """Train a byte-level BPE of V tokens (single digits split) on the first 95% of `data` (cut at a UTF-8
    boundary), encode both parts, write train.npy, val.npy, tlen.npy (bytes per token), tokenizer.json, meta.json."""
    from tokenizers import trainers, pre_tokenizers
    raw = open(data, "rb").read()
    cut = int(len(raw) * 0.95)
    while cut < len(raw) and (raw[cut] & 0xC0) == 0x80:
        cut += 1
    trs, vas = raw[:cut].decode("utf-8", "replace"), raw[cut:].decode("utf-8", "replace")
    tk = make_tokenizer()
    chunks = lambda s: [s[i:i + 100000] for i in range(0, len(s), 100000)]
    tk.train_from_iterator(chunks(trs), trainers.BpeTrainer(vocab_size=V, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                                            show_progress=False))
    enc = lambda s: np.array([i for e in tk.encode_batch(chunks(s)) for i in e.ids], np.int32)
    t, v = enc(trs), enc(vas)
    tlen = token_bytes(tk)
    assert tlen[v].sum() == len(vas.encode("utf-8")) and tlen[t].sum() == len(trs.encode("utf-8"))
    assert tk.get_vocab_size() <= V
    if len(tlen) < V:     # a small corpus can run out of merges: the unused ids are never seen
        tlen = np.concatenate([tlen, np.zeros(V - len(tlen), np.int64)])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "train.npy", t)
    np.save(out / "val.npy", v)
    np.save(out / "tlen.npy", tlen)
    tk.save(str(out / "tokenizer.json"))
    meta = dict(V=V, vocab_used=tk.get_vocab_size(), train_tokens=len(t), val_tokens=len(v),
                train_bytes=int(tlen[t].sum()), val_bytes=int(tlen[v].sum()), bytes_per_token=float(tlen[t].sum() / len(t)))
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    return meta


def bpe_parents(tokdir, V):
    """(V, 2) ids of the two pieces each merged token was made from (-1 for the base symbols)."""
    tj = json.load(open(Path(tokdir) / "tokenizer.json"))
    vocab = tj["model"]["vocab"]
    par = -np.ones((V, 2), np.int64)
    for m in tj["model"]["merges"]:
        a, b = m.split(" ", 1) if isinstance(m, str) else m
        t = vocab.get(a + b)
        if t is not None and t < V and par[t, 0] < 0:
            par[t] = vocab[a], vocab[b]
    return par


# ---------------- shapes ----------------
def depth3(V):
    n = round(math.log(V, 3))
    assert 3 ** n == V, f"V = {V} is not a power of 3"
    return n


def arities(head, V):
    """The branching factor of each level, root first; their product is V."""
    n = depth3(V)
    if head == "tree":
        return [3] * n
    if head == "two":
        return [3 ** (n // 2), 3 ** ((n + 1) // 2)]
    if head == "tree9":
        return [9] * (n // 2) + [3] * (n % 2)
    if head in ("tied", "full"):
        return [V]
    raise ValueError(head)


# ---------------- groupings ----------------
def _leaf_of(order):
    leaf = np.empty(len(order), np.int64)
    leaf[np.asarray(order)] = np.arange(len(order))
    return leaf


def _split(tokens, ar, key):
    """Recursive layout: split a block of prod(ar) tokens into ar[0] equal parts with key(tokens, a), recurse;
    returns the tokens in leaf order."""
    if len(ar) == 0:
        return tokens
    parts = key(tokens, ar[0])
    assert len(parts) == ar[0] and all(len(q) == len(tokens) // ar[0] for q in parts)
    return np.concatenate([_split(q, ar[1:], key) for q in parts])


def from_labels(lab, K):
    """Leaf order from group labels (K groups of equal size): the groups in order, members by id."""
    return _leaf_of(np.concatenate([np.flatnonzero(lab == g) for g in range(K)]))


def capped_assign(score, cap):
    """Each row to its highest-scoring column with room (columns hold `cap` rows); rows by decreasing margin
    between their best and worst column. score (m, K); returns labels (m,)."""
    m, K = score.shape
    pref = np.argsort(-score, 1)
    order = np.argsort(-(score.max(1) - score.min(1)), kind="stable")
    cnt, lab = np.zeros(K, int), np.empty(m, int)
    for i in order:
        for j in pref[i]:
            if cnt[j] < cap:
                lab[i] = j
                cnt[j] += 1
                break
    return lab


def balanced_kmeans(X, K, iters=20, seed=0, init=None):
    """K equal-size clusters of the rows of X (len(X) divisible by K): Lloyd steps whose assignment is capped_assign.
    init: (K, D) starting centers (default k-means++)."""
    m = len(X)
    if init is None:
        rng = np.random.default_rng(seed)
        C = [X[rng.integers(m)]]
        dmin = ((X - C[0]) ** 2).sum(1)
        for _ in range(K - 1):
            C.append(X[rng.choice(m, p=dmin / dmin.sum()) if dmin.sum() > 0 else rng.integers(m)])
            dmin = np.minimum(dmin, ((X - C[-1]) ** 2).sum(1))
        C = np.array(C)
    else:
        C = np.asarray(init, np.float64)
    lab = None
    for _ in range(iters):
        new = capped_assign(2 * X @ C.T - (C ** 2).sum(1)[None], m // K)
        if lab is not None and np.array_equal(new, lab):
            break
        lab = new
        C = np.array([X[lab == j].mean(0) for j in range(K)])
    return lab


def assign_freqbal(freq, ar):
    """Each node's children get exactly their share of leaves and about equal training frequency: tokens by
    decreasing frequency, each to the child with the least mass that still has room."""
    freq = np.asarray(freq, np.float64)

    def key(tok, a):
        cap = len(tok) // a
        mass, parts = np.zeros(a), [[] for _ in range(a)]
        for t in tok[np.argsort(-freq[tok], kind="stable")]:
            j = min((j for j in range(a) if len(parts[j]) < cap), key=lambda j: mass[j])
            parts[j].append(t)
            mass[j] += freq[t]
        return [np.array(q, np.int64) for q in parts]

    return _leaf_of(_split(np.arange(len(freq)), ar, key))


def assign_ctx(vec, ar, seed=0):
    """Recursive balanced 3-way k-means on per-token vectors (V x D): siblings are near vectors."""
    vec = np.asarray(vec, np.float64)
    key = lambda tok, a: [tok[balanced_kmeans(vec[tok], a, seed=seed) == j] for j in range(a)]
    return _leaf_of(_split(np.arange(len(vec)), [3] * int(round(math.log(np.prod(ar), 3))), key))


def brown_classes(ids, V, K, iters=10, seed=0, eps=0.1):
    """K size-balanced classes from bigram counts: hard EM on the class-bigram LM
    p(w_i | w_i-1) = p(c_i | c_i-1) p(w_i | c_i). Each pass scores every token w against every class B by the
    log-likelihood of its bigrams with w in B (sum_c n(w->c) log p(c | B) + n(c->w) log p(B | c) - n(w) log n(B),
    the current class statistics held fixed) and reassigns all tokens under the size cap V / K."""
    rng = np.random.default_rng(seed)
    lab = rng.permutation(np.repeat(np.arange(K), V // K))
    a, b = ids[:-1].astype(np.int64), ids[1:].astype(np.int64)
    n_w = np.bincount(ids, minlength=V).astype(np.float64)
    for _ in range(iters):
        R = np.bincount(a * K + lab[b], minlength=V * K).reshape(V, K).astype(np.float64)    # w -> class of next
        L = np.bincount(b * K + lab[a], minlength=V * K).reshape(V, K).astype(np.float64)    # class of prev -> w
        N = np.zeros((K, K))
        np.add.at(N, lab, R)                                                                  # class -> class
        N += eps
        lp_next = np.log(N / N.sum(1, keepdims=True))          # p(c | B), [B, c]
        lp_prev = np.log(N / N.sum(0, keepdims=True))          # p(B | c), [c, B]
        nB = np.bincount(lab, weights=n_w, minlength=K) + eps
        score = R @ lp_next.T + L @ lp_prev - n_w[:, None] * np.log(nB)[None]
        new = capped_assign(score, V // K)
        if np.array_equal(new, lab):
            break
        lab = new
    return lab


def make_assign(kind, head, V, tokdir=None, train_ids=None, ctx=None, seed=0):
    ar = arities(head, V)
    if kind == "id":
        return np.arange(V)
    if kind == "random":
        return _leaf_of(np.random.default_rng(seed + 777).permutation(V))
    if kind == "freqbal":
        return assign_freqbal(np.bincount(train_ids, minlength=V), ar)
    if kind == "brown":
        assert head == "two", "brown classes are a two-level grouping"
        f = Path(tokdir) / f"brown_{ar[0]}.npy" if tokdir else None
        if f is not None and f.exists():
            lab = np.load(f)
        else:
            lab = brown_classes(train_ids, V, ar[0])
            if f is not None:
                np.save(f, lab)
        return from_labels(lab, ar[0])
    if kind == "ctx":
        return assign_ctx(ctx, ar)
    raise ValueError(kind)


# ---------------- the heads ----------------
def head_init(key, cfg):
    """two: hg (K, D), bg (K,) group rows (hg absent when G is tied: G is the group rows), G (K, D) zeros with --G;
    tree / tree9: level k rows tw[k] (nodes_k, a_k, D) and biases tb[k] (nodes_k, a_k)."""
    head, V, D = cfg["head"], cfg["V"], cfg["D"]
    ar = arities(head, V)
    if head == "two":
        K = ar[0]
        p = dict(bg=jnp.zeros(K))
        if cfg.get("G") != "tied":
            p["hg"] = jax.random.normal(key, (K, D)) * 0.02
        if cfg.get("G"):
            p["G"] = jnp.zeros((K, D))
        return p
    ks = jax.random.split(key, len(ar))
    tw, tb, nodes = [], [], 1
    for k, a in enumerate(ar):
        tw.append(jax.random.normal(ks[k], (nodes, a, D)) * 0.02)
        tb.append(jnp.zeros((nodes, a)))
        nodes *= a
    return dict(tw=tw, tb=tb)


def level_index(leaf, ar):
    """Per level: (node index, child index) of each leaf."""
    out, rem = [], int(np.prod(ar))
    for a in ar:
        rem //= a
        out.append((leaf // (rem * a), (leaf // rem) % a))
    return out


def group_rows(p, cfg):
    return p["G"] if cfg.get("G") == "tied" else p["hg"]


def factored_nll(p, h, y, leaf_of, tok_of_leaf, cfg):
    """-log p(y | h) (nats) per position: the sum over levels of the true child's log-softmax at the true node."""
    ar = arities(cfg["head"], cfg["V"])
    leaf = leaf_of[y]
    if cfg["head"] == "two":
        K, M = ar
        g, slot = leaf // M, leaf % M
        lg = jax.nn.log_softmax(h @ group_rows(p, cfg).T + p["bg"], -1)
        rows = p["emb"][tok_of_leaf.reshape(K, M)[g]]                     # (..., M, D): the true group's token rows
        lt = jax.nn.log_softmax(jnp.einsum("...d,...md->...m", h, rows), -1)
        pick = lambda lp, i: jnp.take_along_axis(lp, i[..., None], -1)[..., 0]
        return -(pick(lg, g) + pick(lt, slot))
    nll = 0.0
    for k, (node, child) in enumerate(level_index(leaf, ar)):
        W, b = p["tw"][k], p["tb"][k]
        logits = h @ W[0].T + b[0] if W.shape[0] == 1 else jnp.einsum("...d,...ad->...a", h, W[node]) + b[node]
        nll = nll - jnp.take_along_axis(jax.nn.log_softmax(logits, -1), child[..., None], -1)[..., 0]
    return nll


def level_logp(p, h, tok_of_leaf, cfg):
    """Per level k: log p(child | node, h) for every (node, child), (N, nodes_k * a_k), in prefix order."""
    ar = arities(cfg["head"], cfg["V"])
    if cfg["head"] == "two":
        K, M = ar
        lg = jax.nn.log_softmax(h @ group_rows(p, cfg).T + p["bg"], -1)
        z = (h @ p["emb"].T)[:, tok_of_leaf].reshape(h.shape[0], K, M)
        return [lg, jax.nn.log_softmax(z, -1).reshape(h.shape[0], -1)]
    out = []
    for W, b in zip(p["tw"], p["tb"]):
        z = jnp.einsum("nd,mad->nma", h, W) + b[None]
        out.append(jax.nn.log_softmax(z, -1).reshape(h.shape[0], -1))
    return out


def leaf_logp(lps, ar):
    """log p(leaf | h) for every leaf (N, V): the sum along each path."""
    tot, rem = 0.0, int(np.prod(ar))
    for lp, a in zip(lps, ar):
        rem //= a
        tot = tot + jnp.repeat(lp, rem, axis=1)
    return tot


def beam_decode(lps, ar, beam):
    """Level-by-level beam search over the prefixes (beam = 1: greedy); the best leaf of the final beam (N,)."""
    N = lps[0].shape[0]
    pre, score = np.zeros((N, 1), np.int64), np.zeros((N, 1))
    for lp, a in zip(lps, ar):
        lp = np.asarray(lp).reshape(N, -1, a)
        cand = pre[:, :, None] * a + np.arange(a)[None, None]               # (N, b, a) child prefixes
        s = score[:, :, None] + lp[np.arange(N)[:, None], pre]               # (N, b, a)
        s, cand = s.reshape(N, -1), cand.reshape(N, -1)
        top = np.argsort(-s, 1, kind="stable")[:, :beam]
        pre, score = np.take_along_axis(cand, top, 1), np.take_along_axis(s, top, 1)
    return pre[:, 0]


def certified_groups(lg, lt, k=1):
    """Two-level certified top-k search: groups in order of decreasing p(group); after scoring j groups the k best
    tokens found are certified once the k-th of them is at least p(next group) (p(token) <= p(its group)).
    lg (N, K) group log-probs, lt (N, K, M) in-group log-probs. Returns the number of groups scored (N,)."""
    N, K, M = lt.shape
    order = np.argsort(-lg, 1)
    lgs = np.take_along_axis(lg, order, 1)                                    # (N, K) sorted
    topin = -np.sort(-np.take_along_axis(lt, order[:, :, None], 1), 2)[:, :, :k]   # best k within each sorted group
    cand = lgs[:, :, None] + topin                                            # (N, K, k) products
    used = np.full(N, K)
    best = np.full((N, k), -np.inf)
    for j in range(K):
        best = -np.sort(-np.concatenate([best, cand[:, j]], 1), 1)[:, :k]
        nxt = lgs[:, j + 1] if j + 1 < K else np.full(N, -np.inf)
        done = (used == K) & (best[:, k - 1] >= nxt)
        used[done] = j + 1
        if (used < K).all():
            break
    return used


def ancestral_sample(lps, ar, rng, n):
    """n leaves sampled level by level for one position (lps: that position's level log-probs, 1-D each)."""
    pre = np.zeros(n, np.int64)
    for lp, a in zip(lps, ar):
        pr = np.exp(np.asarray(lp, np.float64)).reshape(-1, a)[pre]
        u = rng.random(n)[:, None]
        child = np.minimum((u > np.cumsum(pr / pr.sum(1, keepdims=True), 1)).sum(1), a - 1)
        pre = pre * a + child
    return pre


# ---------------- the streaming flat loss ----------------
def _chunked(E, C):
    """E (V, D) as (nC, C, D) chunks (zero-padded) and a validity mask (nC, C)."""
    V, D = E.shape
    nC = -(-V // C)
    Ep = jnp.pad(E, ((0, nC * C - V), (0, 0))).reshape(nC, C, D)
    return Ep, (jnp.arange(nC * C) < V).reshape(nC, C)


def _lse_one_pass(h, Ec, mask):
    """log-sum-exp over all rows with a running max (one pass, rescaling the running sum)."""
    def body(c, x):
        m, s = c
        E, ok = x
        z = jnp.where(ok[None], h @ E.T, -jnp.inf)
        m2 = jnp.maximum(m, z.max(1))
        return (m2, s * jnp.exp(m - m2) + jnp.exp(z - m2[:, None]).sum(1)), None
    N = h.shape[0]
    (m, s), _ = jax.lax.scan(body, (jnp.full(N, -jnp.inf), jnp.zeros(N)), (Ec, mask))
    return m + jnp.log(s)


def _lse_three_pass(h, Ec, mask):
    """log-sum-exp in exact passes over recomputed scores: pass 1 the max, pass 2 the sum of exp(s - max) (the
    integer trainer's form: no rescaling of a running sum); the gradients are pass 3 (the backward)."""
    z = lambda E, ok: jnp.where(ok[None], h @ E.T, -jnp.inf)
    m, _ = jax.lax.scan(lambda m, x: (jnp.maximum(m, z(*x).max(1)), None), jnp.full(h.shape[0], -jnp.inf), (Ec, mask))
    s, _ = jax.lax.scan(lambda s, x: (s + jnp.exp(z(*x) - m[:, None]).sum(1), None), jnp.zeros(h.shape[0]), (Ec, mask))
    return m + jnp.log(s)


_STREAM = {}


def flat_nll_stream(chunk=2187, passes=1, thr=0.0):
    """-log softmax(h E^T)[y] per position without the (N, V) logits (Cut Cross-Entropy): the forward keeps the
    target score and the log-sum-exp; the backward recomputes p_t chunk by chunk, dh = sum_t p_t e_t - e_y,
    dE_t = p_t h (- h at t = y). thr > 0 drops the p_t < thr terms of the backward (the skippable work).
    Returns f(h (N, D), E (V, D), y (N,)) -> (N,)."""
    key = (chunk, passes, thr)
    if key in _STREAM:
        return _STREAM[key]
    lse_fn = _lse_one_pass if passes == 1 else _lse_three_pass

    @jax.custom_vjp
    def f(h, E, y):
        Ec, mask = _chunked(E, min(chunk, E.shape[0]))
        return lse_fn(h, Ec, mask) - (h * E[y]).sum(-1)

    def fwd(h, E, y):
        Ec, mask = _chunked(E, min(chunk, E.shape[0]))
        lse = lse_fn(h, Ec, mask)
        return lse - (h * E[y]).sum(-1), (h, E, y, lse)

    def bwd(res, g):
        h, E, y, lse = res
        V = E.shape[0]
        Ec, mask = _chunked(E, min(chunk, V))

        def body(dh, x):
            Ek, ok = x
            p = jnp.where(ok[None], jnp.exp(h @ Ek.T - lse[:, None]), 0.0)
            if thr > 0:
                p = jnp.where(p < thr, 0.0, p)
            w = g[:, None] * p
            return dh + w @ Ek, w.T @ h

        dh, dEc = jax.lax.scan(body, jnp.zeros_like(h), (Ec, mask))
        dE = dEc.reshape(-1, h.shape[1])[:V]
        dh = dh - g[:, None] * E[y]
        dE = dE.at[y].add(-g[:, None] * h)
        return dh, dE, None

    f.defvjp(fwd, bwd)
    _STREAM[key] = f
    return f


def flat_nll_dense(h, E, y):
    """The materialized reference: the (N, V) logits."""
    return -jnp.take_along_axis(jax.nn.log_softmax(h @ E.T, -1), y[:, None], -1)[:, 0]


def group_logp_flat(h, E, tok_of_leaf, K):
    """log p_flat(group) = the log-sum-exp of the group's tokens' flat scores minus the flat log-sum-exp, (N, K);
    chunked over groups (a distillation target: no gradient)."""
    M = E.shape[0] // K
    Eg = E[tok_of_leaf].reshape(K, M, -1)
    gc = max(1, 2187 // M)
    nC = -(-K // gc)
    Ep = jnp.pad(Eg, ((0, nC * gc - K), (0, 0), (0, 0))).reshape(nC, gc, M, -1)
    lse_g = jax.lax.map(lambda Ek: jax.nn.logsumexp(jnp.einsum("nd,gmd->ngm", h, Ek), -1), Ep)   # (nC, N, gc)
    lse_g = jnp.moveaxis(lse_g, 0, 1).reshape(h.shape[0], -1)[:, :K]
    return jax.lax.stop_gradient(lse_g - jax.nn.logsumexp(lse_g, -1, keepdims=True))


# ---------------- the model ----------------
def init(cfg, key):
    k1, k2 = jax.random.split(key)
    head = cfg["head"]
    p = exp.init(dict(cfg, variant="tok", head="full" if head == "full" else "tied", emb="table"), k1)
    if head not in ("tied", "full"):
        p.update(head_init(k2, cfg))
    return p


def hidden(p, inp, cfg, leaf_of):
    e = p["emb"][inp]
    if "G" in p:      # E[t] = R[t] + G[group(t)]
        e = e + p["G"][leaf_of[inp] // arities("two", cfg["V"])[1]]
    h = e + p["pos"][: inp.shape[1]]
    return exp.rmsnorm(p["gnorm"], exp.stack(p["glob"], h, cfg["H"]))


def pos_nll(p, x, cfg, leaf_of, tok_of_leaf):
    """Per-position nll (nats), (B, T)."""
    inp, y = x[:, :-1], x[:, 1:]
    h = hidden(p, inp, cfg, leaf_of)
    if cfg["head"] in ("tied", "full"):
        E = p["emb"] if cfg["head"] == "tied" else p["hfull"]
        f = flat_nll_dense if cfg.get("flat") == "dense" else flat_nll_stream()
        return f(h.reshape(-1, h.shape[-1]), E, y.reshape(-1)).reshape(y.shape)
    return factored_nll(p, h, y, leaf_of, tok_of_leaf, cfg)


def mixed_loss(p, x, cfg, leaf_of, tok_of_leaf, idx):
    """Training both ways (two-level, token rows tied to E, group scorer hg / bg): the two-level loss at every
    position, plus at the positions idx (flattened) the streaming flat loss and the group scorer's distillation to
    the flat group probabilities (cross-entropy to p_flat(group), no gradient through the target).
    Returns (two-level nll sum, flat nll sum, distillation sum) in nats."""
    inp, y = x[:, :-1], x[:, 1:]
    h = hidden(p, inp, cfg, leaf_of)
    two = factored_nll(p, h, y, leaf_of, tok_of_leaf, cfg).sum()
    D = h.shape[-1]
    hf, yf = h.reshape(-1, D)[idx], y.reshape(-1)[idx]
    flat = flat_nll_stream()(hf, p["emb"], yf).sum()
    return two, flat, distill(p, hf, cfg, tok_of_leaf)


def distill(p, h, cfg, tok_of_leaf):
    """The group scorer's cross-entropy to the flat group probabilities at the positions h (N, D), summed."""
    K = arities("two", cfg["V"])[0]
    P = jnp.exp(group_logp_flat(h, p["emb"], tok_of_leaf, K))
    return -(P * jax.nn.log_softmax(h @ group_rows(p, cfg).T + p["bg"], -1)).sum()


def calibration(p, cfg, va, leaf_of, windows=100):
    """Exact (flat) vs fast (scorer) group distributions on the first val windows: the mean KL(p_flat || q_scorer)
    over positions in bits, and the spread across groups of the offset log(sum p_flat(g)) - log(sum q(g)) (its
    p_flat-mass-weighted standard deviation, nats): how far the groups' score levels have drifted apart."""
    T, K = cfg["T"], arities("two", cfg["V"])[0]
    lo, tol = jnp.asarray(leaf_of), jnp.asarray(inverse(leaf_of))

    @jax.jit
    def f(p, inp):
        h = hidden(p, inp, cfg, lo).reshape(-1, cfg["D"])
        lP = group_logp_flat(h, p["emb"], tol, K)
        lQ = jax.nn.log_softmax(h @ group_rows(p, cfg).T + p["bg"], -1)
        return (jnp.exp(lP) * (lP - lQ)).sum(1), jnp.exp(lP).sum(0), jnp.exp(lQ).sum(0)

    kl, sp, sq = [], 0.0, 0.0
    for j in range(min(windows, (len(va) - 1) // T)):
        a, b, c = f(p, va[j * T: j * T + T][None])
        kl.append(np.asarray(a))
        sp, sq = sp + np.asarray(b), sq + np.asarray(c)
    off = np.log(sp) - np.log(sq)
    w = sp / sp.sum()
    mu = (w * off).sum()
    return dict(group_kl_bits=float(np.concatenate(kl).mean() / LN2), group_offset_sd=float(np.sqrt((w * (off - mu) ** 2).sum())))


def inverse(leaf_of):
    tok = np.empty(len(leaf_of), np.int64)
    tok[np.asarray(leaf_of)] = np.arange(len(leaf_of))
    return tok


def regroup(p, cfg, leaf_of):
    """Re-cluster the two-level groups on the model's own token rows: balanced k-means of the unit rows of E,
    started at the current groups' centroids (group j keeps its group row and bias). Returns the new leaf_of."""
    K, M = arities("two", cfg["V"])
    X = np.asarray(p["emb"], np.float64)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    lab = np.asarray(leaf_of) // M
    lab = balanced_kmeans(X, K, init=np.array([X[lab == j].mean(0) for j in range(K)]))
    return from_labels(lab, K)


# ---------------- context vectors ----------------
def ctx_vectors(tokdir, run, n_tokens=4_000_000, seed=0):
    """Per token: the mean of the flat model's final hidden state at the positions just before its occurrences, over
    n_tokens training positions, as a unit vector; a token seen c < RARE times is mixed toward the mean of its BPE
    parents' vectors (weight c / RARE on its own mean), parents first (their ids are smaller)."""
    tr, _, _, meta = load_tok(tokdir)
    V = meta["V"]
    r = json.load(open(Path(run) / "result.json"))
    cfg = r["cfg"]
    p = load_params(Path(run) / "params.pkl")
    T = cfg["T"]
    hf = jax.jit(lambda p, x: hidden(p, x, cfg, None))
    S = np.zeros((V, cfg["D"]))
    cnt = np.zeros(V)
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_tokens:
        starts = rng.integers(0, len(tr) - T - 1, 64)
        x = np.stack([tr[i:i + T + 1] for i in starts])
        h = np.asarray(hf(p, x[:, :-1]), np.float64).reshape(-1, cfg["D"])
        y = x[:, 1:].reshape(-1)
        np.add.at(S, y, h)
        cnt += np.bincount(y, minlength=V)
        done += len(y)
    unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
    own = unit(S / np.maximum(cnt, 1)[:, None])
    par = bpe_parents(tokdir, V)
    vec = np.zeros_like(own)
    rand = unit(np.random.default_rng(seed + 1).normal(size=own.shape))
    for t in range(V):
        w = min(1.0, cnt[t] / RARE)
        if w >= 1:
            vec[t] = own[t]
            continue
        piece = unit(vec[par[t]].mean(0)) if par[t, 0] >= 0 else rand[t]
        vec[t] = unit(w * own[t] + (1 - w) * piece)
    np.save(Path(tokdir) / "ctx.npy", vec.astype(np.float32))
    return dict(tokens=int(done), rare=int((cnt < RARE).sum()), unseen=int((cnt == 0).sum()))


# ---------------- train / eval ----------------
def load_tok(d):
    d = Path(d)
    return (np.load(d / "train.npy"), np.load(d / "val.npy"), np.load(d / "tlen.npy"), json.load(open(d / "meta.json")))


def freq_buckets(freq):
    """Bucket per token id: 0 = the top 10% of the vocabulary by training frequency, 1 = the middle 40%, 2 = the
    bottom 50% (unseen tokens included)."""
    V = len(freq)
    rank = np.empty(V, np.int64)
    rank[np.argsort(-np.asarray(freq), kind="stable")] = np.arange(V)
    return np.where(rank < V // 10, 0, np.where(rank < V // 2, 1, 2))


def evaluate(p, cfg, va, tlen, leaf_of, freq, decode=False, n_decode=4096, seed=0, windows=None):
    """Val bits per byte over whole windows (the first `windows` if given); the bits per byte contributed by each
    frequency bucket (they sum to the total) and its mean bits per token; for factored heads the decoding stats."""
    T = cfg["T"]
    tol = jnp.asarray(inverse(leaf_of))
    lo = jnp.asarray(leaf_of)
    ev = jax.jit(lambda p, x: pos_nll(p, x, cfg, lo, tol))
    n = (len(va) - 1) // T
    if windows:
        n = min(n, windows)
    nll = []
    for i in range(0, n, 16):
        x = np.stack([va[j * T: j * T + T + 1] for j in range(i, min(n, i + 16))])
        nll.append(np.asarray(ev(p, x)).reshape(-1))
    nll = np.concatenate(nll)
    y = va[1: n * T + 1]
    nb = int(tlen[y].sum())
    r = dict(val_bpb=float(nll.sum() / LN2 / nb))
    if windows:
        return r
    r["val_bytes"] = nb
    bkt = freq_buckets(freq)[y]
    for j, nm in enumerate(("top10", "mid40", "bot50")):
        m = bkt == j
        r[f"bpb_{nm}"] = float(nll[m].sum() / LN2 / nb)          # contribution to the total
        r[f"bits_per_tok_{nm}"] = float(nll[m].mean() / LN2) if m.any() else None
        r[f"share_{nm}"] = float(m.mean())
    if decode and cfg["head"] not in ("tied", "full"):
        r.update(decode_stats(p, cfg, va, leaf_of, n_decode, seed))
    return r


def decode_stats(p, cfg, va, leaf_of, n, seed=0):
    """On the first n val positions. Tree heads: how often greedy / beam-3 / beam-9 level by level returns the argmax
    leaf of the full product distribution (and the true next token). Two-level: how many groups the certified search
    scores before the top-1 (top-10) is proven, as the share done within 1 / 3 / 9 groups and the mean. Both:
    ancestral sampling level by level vs the exact distribution (total variation, and its 200k-sample noise floor)."""
    ar = arities(cfg["head"], cfg["V"])
    T = cfg["T"]
    lo = jnp.asarray(leaf_of)
    tol = jnp.asarray(inverse(leaf_of))
    hf = jax.jit(lambda p, inp: hidden(p, inp, cfg, lo))
    lvl = jax.jit(lambda p, h: level_logp(p, h, tol, cfg))
    acc, tot, w, nw, first = {}, 0, 0, (len(va) - 1) // T, None
    add = lambda k, v: acc.__setitem__(k, acc.get(k, 0.0) + float(v))
    while tot < n and w < nw:
        x = va[w * T: w * T + T + 1][None]
        w += 1
        lps = lvl(p, hf(p, x[:, :-1])[0])
        full = np.asarray(leaf_logp(lps, ar))
        best = full.argmax(1)
        true_leaf = np.asarray(leaf_of)[x[0, 1:]]
        add("top1_true_exact", (best == true_leaf).sum())
        if cfg["head"] == "two":
            K, M = ar
            lg, lt = np.asarray(lps[0]), np.asarray(lps[1]).reshape(-1, K, M)
            add("argmax_in_top_group", (best // M == lg.argmax(1)).sum())
            for k in (1, 10):
                used = certified_groups(lg, lt, k)
                for j in (1, 3, 9):
                    add(f"certified_top{k}_within{j}", (used <= j).sum())
                add(f"certified_top{k}_mean_groups", used.sum())
        else:
            for b in (1, 3, 9):
                got = beam_decode(lps, ar, b)
                add(f"argmax_agree_beam{b}", (got == best).sum())
                add(f"top1_true_beam{b}", (got == true_leaf).sum())
        tot += len(best)
        if first is None:
            first = [np.asarray(l[0]) for l in lps], full[0]
    r = {k: v / tot for k, v in acc.items()}
    r["decode_positions"] = tot
    rng = np.random.default_rng(seed)
    lp1, full1 = first
    S = 200000
    pr = np.exp(full1.astype(np.float64))
    emp = np.bincount(ancestral_sample(lp1, ar, rng, S), minlength=cfg["V"]) / S
    ref = np.bincount(rng.choice(cfg["V"], S, p=pr / pr.sum()), minlength=cfg["V"]) / S
    r.update(sample_tv=float(0.5 * np.abs(emp - pr).sum()), sample_tv_floor=float(0.5 * np.abs(ref - pr).sum()),
             sum_p=float(pr.sum()))
    return r


def save_params(p, path):
    pickle.dump(jax.tree_util.tree_map(np.asarray, p), open(path, "wb"))


def load_params(path):
    return jax.tree_util.tree_map(jnp.asarray, pickle.load(open(path, "rb")))


def train(a):
    """One run. --head scorer: a frozen flat model (--flat_from, a tied run saved with --save) plus a group scorer
    trained to its group probabilities (exact mode: the flat model; fast mode: the scorer's groups and the flat rows
    within them). --mix F: two-level training with the flat loss and the scorer's distillation on a random fraction F
    of the positions (--mix_decay F2: F2 in the last 20% of the steps). Both report the fast mode as `final` (with
    the decoding stats) and the exact mode as `final.exact`, and the calibration between them."""
    tr, va, tlen, meta = load_tok(a.tok)
    V = meta["V"]
    bpt = meta["bytes_per_token"]
    scorer = a.head == "scorer"
    cfg = dict(variant="tok", D=128, L=4, H=4, V=V, head="two" if scorer else a.head, G=a.G)
    cfg.update(json.loads(a.cfg))
    assert not a.G or cfg["head"] == "two", "G is a two-level option"
    assert not (a.mix or scorer) or (cfg["head"] == "two" and not a.G)
    cfg["T"] = int(round(a.ctx / bpt / 16) * 16)
    T = cfg["T"] + 1
    B = max(1, round(a.batch_bytes / (cfg["T"] * bpt)))
    steps = int(a.bytes / (B * cfg["T"] * bpt))
    freq = np.bincount(tr, minlength=V)
    if cfg["head"] in ("tied", "full"):
        leaf_of = np.arange(V)
    else:
        ctx = np.load(Path(a.tok) / "ctx.npy") if a.assign == "ctx" else None
        leaf_of = make_assign(a.assign, cfg["head"], V, a.tok, tr, ctx, a.seed)
    assert np.array_equal(np.sort(leaf_of), np.arange(V))
    p = init(cfg, jax.random.PRNGKey(a.seed))
    if scorer:      # the flat model, frozen; only the scorer (hg, bg) trains
        flat = load_params(Path(a.flat_from) / "params.pkl")
        p = dict(flat, hg=p["hg"], bg=p["bg"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hk = [k for k in ("tw", "tb", "hg", "bg", "G", "hfull") if k in p]
    head_params = sum(int(np.prod(x.shape)) for k in hk for x in jax.tree_util.tree_leaves(p[k]))
    hdr = dict(cfg=cfg, head=a.head, assign=a.assign, seed=a.seed, B=B, steps=steps, bytes_per_token=bpt,
               params=exp.count(p), head_params=head_params, regroup_at=a.regroup_at, mix=a.mix, mix_decay=a.mix_decay,
               flat_from=a.flat_from)
    print(json.dumps(hdr), flush=True)
    warmup = min(200, steps // 10)
    sched = optax.warmup_cosine_decay_schedule(0, a.lr, warmup, steps, a.lr * 0.05)
    trainable = (lambda p: {k: p[k] for k in ("hg", "bg")}) if scorer else (lambda p: p)
    opt = exp.make_opt(sched, trainable(p))
    st = opt.init(trainable(p))
    N = B * cfg["T"]

    def loss_fn(q, p, x, lo, tol, idx):
        if scorer:
            h = jax.lax.stop_gradient(hidden(p, x[:, :-1], cfg, lo)).reshape(-1, cfg["D"])
            return distill(dict(p, **q), h, cfg, tol), {}
        if idx is None:
            return pos_nll(q, x, cfg, lo, tol).sum(), {}
        two, flat, dist = mixed_loss(q, x, cfg, lo, tol, idx)
        return two + flat + dist, dict(two=two, flat=flat, distill=dist)

    @jax.jit
    def step(p, st, x, lo, tol, idx):       # the grouping is an argument: a regroup needs no re-jit
        (l, parts), g = jax.value_and_grad(loss_fn, has_aux=True)(trainable(p), p, x, lo, tol, idx)
        u, st = opt.update(g, st, trainable(p))
        q = optax.apply_updates(trainable(p), u)
        return dict(p, **q), st, l, parts

    rng = np.random.default_rng(a.seed)
    regroup_step = int(a.regroup_at * steps) if a.regroup_at else -1
    lo, tol = jnp.asarray(leaf_of), jnp.asarray(inverse(leaf_of))
    t0, log, extra = time.time(), [], {}
    for s in range(1, steps + 1):
        starts = rng.integers(0, len(tr) - T, B)
        x = np.stack([tr[i:i + T] for i in starts])
        idx = None
        if a.mix:
            f = a.mix_decay if a.mix_decay and s > 0.8 * steps else a.mix
            idx = jnp.asarray(rng.choice(N, max(1, round(f * N)), replace=False))
        p, st, l, parts = step(p, st, x, lo, tol, idx)
        r = None
        if s == regroup_step:
            before = evaluate(p, cfg, va, tlen, leaf_of, freq, windows=a.slice)["val_bpb"]
            new = regroup(p, cfg, leaf_of)
            K, M = arities("two", V)
            moved = int((new // M != leaf_of // M).sum())
            leaf_of = new
            lo, tol = jnp.asarray(leaf_of), jnp.asarray(inverse(leaf_of))
            after = evaluate(p, cfg, va, tlen, leaf_of, freq, windows=a.slice)["val_bpb"]
            extra["regroup"] = dict(step=s, slice_bpb_before=before, slice_bpb_after=after, tokens_moved=moved)
            r = dict(step=s, regroup=extra["regroup"])
            print(json.dumps(r), flush=True)
        if s % a.log_every == 0 or s == steps:
            nb = float(tlen[x[:, 1:]].sum())
            r = dict(step=s, train_loss=float(l) / LN2 / nb, sec=round(time.time() - t0))
            r.update({k: float(v) / LN2 / nb for k, v in parts.items()})
            if a.regroup_at and s != steps and (s % a.eval_every == 0 or s > regroup_step > s - 4 * a.log_every):
                r["slice_bpb"] = evaluate(p, cfg, va, tlen, leaf_of, freq, windows=a.slice)["val_bpb"]
            elif s % a.eval_every == 0 and s != steps and not scorer:
                r.update(evaluate(p, cfg, va, tlen, leaf_of, freq))
                if a.mix:
                    r["exact_val_bpb"] = evaluate(p, dict(cfg, head="tied"), va, tlen, leaf_of, freq)["val_bpb"]
            print(json.dumps(r), flush=True)
            log.append(r)
    train_sec = time.time() - t0
    fin = evaluate(p, cfg, va, tlen, leaf_of, freq, decode=True, seed=a.seed)
    fin["train_sec"] = round(train_sec)
    if a.mix or scorer:
        fin["exact"] = evaluate(p, dict(cfg, head="tied"), va, tlen, leaf_of, freq)
        fin.update(calibration(p, cfg, va, leaf_of))
    print(json.dumps(fin), flush=True)
    if a.save:
        save_params(p, out / "params.pkl")
    json.dump(dict(hdr, log=log, final=fin, **extra), open(out / "result.json", "w"), indent=1)


# ---------------- head compute ----------------
def _peak_bytes(fn, *args):
    """XLA's temporary buffer size for the compiled function (CPU): the head's working memory beyond its inputs."""
    try:
        m = jax.jit(fn).lower(*args).compile().memory_analysis()
        return int(m.temp_size_in_bytes)
    except Exception:
        return None


def bench(Vs, D=128, N=1024, reps=3):
    """Per V and head: wall time of the head's forward + backward (the loss over N positions, gradients to h and the
    head's rows), XLA's temporary memory for it, the rows scored per position, and one-position greedy inference.
    Heads: flat materialized (`dense`), flat streaming one-pass / three-pass (chunks of 2187 rows), the streaming
    backward dropping p < 1e-6 (dense here: the same time; the share it could skip is thr_stats'), two-level, mixed
    (two-level everywhere + flat and distillation on a fraction of the positions), tree, tree9."""
    out = []
    rng = np.random.default_rng(0)
    for V in Vs:
        h = jnp.asarray(rng.normal(size=(N, D)).astype(np.float32))
        y = jnp.asarray(rng.integers(0, V, N).astype(np.int32))
        leaf = jnp.arange(V)
        emb = jnp.asarray(rng.normal(size=(V, D)).astype(np.float32) * 0.02)
        two_cfg = dict(head="two", V=V, D=D)
        K, M = arities("two", V)
        heads = [("flat-dense", lambda P, h: flat_nll_dense(h, P["emb"], y).sum(), dict(emb=emb), V),
                 ("flat-stream1", lambda P, h: flat_nll_stream(2187, 1)(h, P["emb"], y).sum(), dict(emb=emb), V),
                 ("flat-stream3", lambda P, h: flat_nll_stream(2187, 3)(h, P["emb"], y).sum(), dict(emb=emb), V),
                 ("flat-stream1-thr1e-6", lambda P, h: flat_nll_stream(2187, 1, 1e-6)(h, P["emb"], y).sum(), dict(emb=emb), V)]
        P2 = dict(head_init(jax.random.PRNGKey(0), two_cfg), emb=emb)
        heads.append(("two", lambda P, h: factored_nll(P, h, y, leaf, leaf, two_cfg).sum(), P2, K + M))
        for f in (4, 16, 64):
            n = max(1, N // f)
            def mixed(P, h, n=n):
                l = factored_nll(P, h, y, leaf, leaf, two_cfg).sum()
                return l + flat_nll_stream()(h[:n], P["emb"], y[:n]).sum() + distill(P, h[:n], two_cfg, leaf)
            heads.append((f"mixed-1/{f}", mixed, P2, K + M + V / f))
        for hd in ("tree", "tree9"):
            c = dict(head=hd, V=V, D=D)
            heads.append((hd, lambda P, h, c=c: factored_nll(P, h, y, leaf, leaf, c).sum(),
                          head_init(jax.random.PRNGKey(0), c), sum(arities(hd, V))))
        for name, f, P, rows in heads:
            g = jax.grad(f, argnums=(0, 1))
            fb = jax.jit(g)
            try:
                jax.block_until_ready(fb(P, h))
            except Exception as e:     # out of memory: report and go on
                out.append(dict(V=V, head=name, error=str(e)[:200]))
                continue
            t = time.time()
            for _ in range(reps):
                jax.block_until_ready(fb(P, h))
            ms = (time.time() - t) / reps * 1000
            r = dict(V=V, head=name, rows_per_position=rows, fwd_bwd_ms=round(ms, 2), us_per_position=round(ms * 1000 / N, 3),
                     temp_mb=round((_peak_bytes(g, P, h) or 0) / 1e6, 1), N=N, D=D)
            print(json.dumps(r), flush=True)
            out.append(r)
    return out


def thr_stats(tokdir, run, windows=8, thrs=(1e-8, 1e-6, 1e-4)):
    """On a trained flat tied model (run saved with --save) over val windows: the share of the (position, token)
    probabilities below each threshold (the backward work a sparse kernel could skip), and the relative error that
    dropping them makes in dh and dE (the loss itself is the forward's: unchanged)."""
    _, va, _, meta = load_tok(tokdir)
    r = json.load(open(Path(run) / "result.json"))
    cfg = r["cfg"]
    p = load_params(Path(run) / "params.pkl")
    T = cfg["T"]
    x = np.stack([va[j * T: j * T + T + 1] for j in range(windows)])
    h = hidden(p, x[:, :-1], cfg, None).reshape(-1, cfg["D"])
    y = jnp.asarray(x[:, 1:].reshape(-1))
    E = p["emb"]
    ref = jax.grad(lambda h, E: flat_nll_stream()(h, E, y).sum(), argnums=(0, 1))(h, E)
    pr = jax.nn.softmax(h @ E.T, -1)
    res = dict(V=meta["V"], positions=int(h.shape[0]))
    rel = lambda a, b: float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b))
    for t in thrs:
        g = jax.grad(lambda h, E: flat_nll_stream(2187, 1, t)(h, E, y).sum(), argnums=(0, 1))(h, E)
        res[f"skip_{t:g}"] = float((pr < t).mean())
        res[f"dh_relerr_{t:g}"] = rel(g[0], ref[0])
        res[f"dE_relerr_{t:g}"] = rel(g[1], ref[1])
    return res


# ---------------- summary ----------------
KEEP = ("val_bpb", "bpb_top10", "bpb_mid40", "bpb_bot50", "bits_per_tok_top10", "bits_per_tok_mid40", "bits_per_tok_bot50",
        "share_top10", "share_mid40", "share_bot50", "top1_true_exact", "argmax_agree_beam1", "argmax_agree_beam3",
        "argmax_agree_beam9", "top1_true_beam1", "argmax_in_top_group", "certified_top1_within1",
        "certified_top1_within3", "certified_top1_within9", "certified_top1_mean_groups", "certified_top10_within1",
        "certified_top10_within3", "certified_top10_within9", "certified_top10_mean_groups", "sample_tv",
        "sample_tv_floor", "train_sec", "group_kl_bits", "group_offset_sd")


def is_seed(k):
    return k[0] == "s" and k[1:].isdigit()


def summarize(root, out, bench_json=None, baseline="tied"):
    """Collect <root>/v<V>/<run>_s<seed>/result.json (or <root>/v<V>/<run>_s<seed>.json, the collected copies under
    bytelevel/results/factored) into one small JSON: per V and run the final metrics per seed,
    the mean bpb, the gap to the baseline (the mean over the seeds both have), and the depth fit of each run's gap,
    gap = a + b n over n = log3 V (least squares on the seed means), with standard errors, extrapolated to n = 11."""
    res = {}
    for vd in sorted(Path(root).glob("v*"), key=lambda d: int(d.name[1:])):
        V = int(vd.name[1:])
        runs = {}
        files = [(f.parent.name, f) for f in vd.glob("*_s*/result.json")] + [(f.stem, f) for f in vd.glob("*_s*.json")]
        for stem, f in sorted(files):
            name, seed = stem.rsplit("_s", 1)
            r = json.load(open(f))
            d = {k: r["final"][k] for k in KEEP if k in r["final"]}
            if "exact" in r["final"]:      # scorer / mixed: the exact (flat) mode
                d["exact"] = {k: r["final"]["exact"][k] for k in KEEP if k in r["final"]["exact"]}
            d.update(steps=r["steps"], head_params=r["head_params"])
            if "regroup" in r:
                d["regroup"] = r["regroup"]
                d["slice_curve"] = [(e["step"], e["slice_bpb"]) for e in r["log"] if "slice_bpb" in e]
            runs.setdefault(name, {})[f"s{seed}"] = d
        for name, by in runs.items():
            v = [by[s]["val_bpb"] for s in by if is_seed(s)]
            by["mean_val_bpb"] = float(np.mean(v))
            if len(v) > 1:
                by["seed_spread"] = float(max(v) - min(v))
            if baseline in runs and name != baseline:
                seeds = [s for s in by if is_seed(s) and s in runs[baseline]]
                if seeds:
                    by["gap"] = float(np.mean([by[s]["val_bpb"] - runs[baseline][s]["val_bpb"] for s in seeds]))
                    ex = [by[s]["exact"]["val_bpb"] - runs[baseline][s]["val_bpb"] for s in seeds if "exact" in by[s]]
                    if ex:
                        by["exact_gap"] = float(np.mean(ex))
        res[V] = runs
    fits = {}
    for name in sorted({n for r in res.values() for n in r if "gap" in r[n]}):
        pts = [(depth3(V), res[V][name]["gap"]) for V in res if name in res[V] and "gap" in res[V][name]]
        if len(pts) < 3:
            continue
        n, g = np.array(pts, float).T
        A = np.stack([np.ones_like(n), n], 1)
        coef, *_ = np.linalg.lstsq(A, g, rcond=None)
        resid = g - A @ coef
        s2 = float(resid @ resid / max(1, len(n) - 2))
        cov = s2 * np.linalg.inv(A.T @ A)
        x = np.array([1.0, 11.0])
        fits[name] = dict(points=pts, a=float(coef[0]), b_per_level=float(coef[1]), b_se=float(math.sqrt(cov[1, 1])),
                          gap_at_11=float(x @ coef), gap_at_11_se=float(math.sqrt(x @ cov @ x)))
    d = dict(baseline=baseline, results={str(k): v for k, v in res.items()}, depth_fit=fits)
    if bench_json:
        d["head_bench"] = json.load(open(bench_json))
    json.dump(d, open(out, "w"), indent=1)
    return d


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tokenize")
    t.add_argument("--data", required=True)
    t.add_argument("--V", type=int, required=True)
    t.add_argument("--out", required=True)
    r = sub.add_parser("train")
    r.add_argument("--tok", required=True)
    r.add_argument("--head", default="tied", choices=["tied", "full", "two", "tree", "tree9", "scorer"])
    r.add_argument("--flat_from", help="scorer: the flat tied run (saved with --save) to put a group scorer on")
    r.add_argument("--mix", type=float, default=0.0, help="two: the flat loss + distillation on this fraction of positions")
    r.add_argument("--mix_decay", type=float, default=0.0, help="mix: the fraction in the last 20%% of the steps")
    r.add_argument("--assign", default="id", choices=["id", "random", "freqbal", "brown", "ctx"])
    r.add_argument("--G", choices=["tied", "untied"], help="two: E[t] = R[t] + G[group(t)]")
    r.add_argument("--regroup_at", type=float, default=0.0, help="two: re-cluster on the model's rows at this fraction")
    r.add_argument("--slice", type=int, default=400, help="windows of val for the regroup's before / after numbers")
    r.add_argument("--bytes", type=float, default=20e6)
    r.add_argument("--batch_bytes", type=int, default=16384)
    r.add_argument("--ctx", type=int, default=256)
    r.add_argument("--lr", type=float, default=2e-3)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--cfg", default="{}")
    r.add_argument("--log_every", type=int, default=100)
    r.add_argument("--eval_every", type=int, default=1000)
    r.add_argument("--save", action="store_true")
    r.add_argument("--out", required=True)
    c = sub.add_parser("ctxvec")
    c.add_argument("--tok", required=True)
    c.add_argument("--run", required=True)
    c.add_argument("--tokens", type=int, default=4_000_000)
    b = sub.add_parser("bench")
    b.add_argument("--V", type=int, nargs="+", default=[19683, 177147])
    b.add_argument("--D", type=int, default=128)
    b.add_argument("--N", type=int, default=1024)
    b.add_argument("--out")
    th = sub.add_parser("thr")
    th.add_argument("--tok", required=True)
    th.add_argument("--run", required=True)
    m = sub.add_parser("summary")
    m.add_argument("--root", required=True)
    m.add_argument("--bench")
    m.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "tokenize":
        print(json.dumps(tokenize(a.data, a.V, a.out)))
    elif a.cmd == "train":
        train(a)
    elif a.cmd == "ctxvec":
        print(json.dumps(ctx_vectors(a.tok, a.run, a.tokens)))
    elif a.cmd == "thr":
        print(json.dumps(thr_stats(a.tok, a.run)))
    elif a.cmd == "bench":
        res = bench(a.V, a.D, a.N)
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)
    else:
        summarize(a.root, a.out, a.bench)


if __name__ == "__main__":
    main()
