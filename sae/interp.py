"""Interpretability measurements of an SAE without an LLM (docs/sae_interp.md): sign coherence, proxy monosemanticity,
sparse probing and first-letter absorption, on rows with free labels.

    uv run python -m sae.interp --sae build/sae/l6-trit.npz --acts build/sae/vb [--out FILE.json]

--acts: dump directories (sae/acts.py), or a directory of them (e.g. one dump per source and chunk, named
`<source>-<chunk>`, as docs/sae_interp.md's broad valid set). Labels per row, all free: the **source** (the dump's
name without its chunk suffix, else its bin's stem: web / python / math / ...), the **token class** of the row's token
(word start " Word", word continuation, digit, punctuation, whitespace, other / code-ish), the **position in its
document** (bucketed; documents split at <|endoftext|> = token 0 of the bin), the document id.

Units: the SAE's one-sided features. topk / binary: a latent; trit / trit2: a latent's + side and its - side are two
units (unit 2 i + (z < 0)). All metrics are per unit unless they say otherwise.

- **sign coherence** (signed SAEs): a latent (with >= `n_eval` = 200 activations) is one-sided when its minor
  polarity has < 5% of them; otherwise its + and - units are compared by five relatedness signals: cosine of their token
  distributions (tok), of their centered mean token embeddings (the model's tied embedding E; emb), of their centered
  label profiles (source, token class, document position; lab), of their centered co-activation profiles over the
  other latents (co), and of their centered mean residual-stream inputs with the latent's encoder and decoder
  directions projected out (res). Each signal is converted to its percentile among *null pairs* (the + unit of one
  latent vs the - unit of another, random) and the mean percentile is the latent's relatedness r. r above the null
  pairs' 95th percentile of r -> **coherent bipolar**, else **two unrelated features**. Calibration reported with it: the fraction of null pairs
  classified coherent (false positives) and of *split halves* (a unit's activations split at random in two: the same
  feature) classified coherent. For one-sided SAEs (topk, binary) the same analysis runs on **antipodal decoder pairs**
  (cos(d_i, d_j) < -0.8): do they learn bipolar pairs, and are those coherent?
- **monosemanticity proxies** (units with >= `n_min` activations): token entropy (bits), the purity max_c p(c | unit)
  for each label (source, token class, position), and the fraction of a unit's activations in its most common
  document (doc concentration).
- **sparse probing** (SAEBench-style, Karvonen et al. 2025): per binary task (each source vs the rest, each token
  class vs the rest), the k units of largest |mean difference| between the classes on the training split, a logistic
  regression on their values, balanced accuracy on the test split (other documents / chunks); k = 1, 2, 5, 20; trit
  also with signed latents as features (one feature per latent, value z). Baseline: a logistic probe on the 768-dim
  residual stream itself.
- **absorption** (first letter, Chanin et al. 2024 / SAEBench, simplified): word tokens " Xyz" (letters only); a
  multinomial logistic probe on the residual stream for the first letter; per letter the main units by k-sparse
  probing (k grows while F1 gains > 0.03); on test tokens the probe gets right: the miss rate (no main unit active)
  and the absorption rate (a miss where the active unit contributing most along the probe direction has decoder
  cosine >= 0.1 with it (~3 sigma of a random pair at d 768; SAEBench's 0.025 is for d 2304 with an ablation test we
  skip) and >= 40% of the reconstruction's projection on it).
"""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from . import model as SM
from .acts import Dump

TOKEN_CLASSES = ("word_start", "word_cont", "digit", "punct", "space", "other")
POS_EDGES = (16, 128, 512)          # document-position buckets: < 16, < 128, < 512, >= 512
SIGNALS = ("tok", "emb", "lab", "co", "res")


# ------------------------------------------------------------------ rows and labels

def token_class(s):
    """The class of a decoded token string (TOKEN_CLASSES index)."""
    t = s.strip()
    if t == "":
        return 4
    if t.isascii() and t.isalpha():
        return 0 if s[0] == " " else 1
    if t.isdigit():
        return 2
    if all(not c.isalnum() for c in t):
        return 3
    return 5


def first_letter(s):
    """'a'..'z' index of a word token " Xyz" (a leading space, then >= 2 ASCII letters), else -1."""
    if len(s) >= 3 and s[0] == " " and s[1:].isascii() and s[1:].isalpha():
        return ord(s[1].lower()) - 97
    return -1


class Vocab:
    """Per token id: its text, class and first letter (from a tokenizer.json; without one every token is 'other')."""

    def __init__(self, path, V):
        self.text = [f"<{i}>" for i in range(V)]
        if path:
            from tokenizers import Tokenizer
            tk = Tokenizer.from_file(path)
            self.text = [tk.decode([i], skip_special_tokens=False) for i in range(V)]
        self.cls = np.array([token_class(t) for t in self.text], np.int8)
        self.letter = np.array([first_letter(t) for t in self.text], np.int8)
        self.cls[:17] = 5                                       # special tokens


def dump_dirs(paths):
    out = []
    for p in paths:
        p = Path(p)
        if (p / "meta.json").exists():
            out.append(p)
        else:
            out += sorted(q for q in p.iterdir() if (q / "meta.json").exists())
    return out


def source_of(d, dump):
    m = re.fullmatch(r"(.+)-(\d+)", d.name)
    if m:
        return m.group(1), int(m.group(2))
    return Path(dump.meta.get("bin", "rows")).stem, -1


class EvalSet:
    """Rows of one or more dumps with their labels: x (n, d) raw, tok, off, pos, chunk (dump index), src (source
    index into `sources`), doc (global document id), docpos (position in the document), split (1: test)."""

    def __init__(self, paths, max_rows=None):
        self.dirs = dump_dirs(paths)
        self.dumps = [Dump(d) for d in self.dirs]
        xs, toks, offs, poss, ch, srcs, docs, dps, sub = [], [], [], [], [], [], [], [], []
        self.sources, self.bins = [], []
        ndoc = 0
        for j, (d, dump) in enumerate(zip(self.dirs, self.dumps)):
            name, c = source_of(d, dump)
            if name not in self.sources:
                self.sources.append(name)
            self.bins.append(dump.meta["bin"])
            data = np.memmap(dump.meta["bin"], dtype=np.uint16, mode="r")
            for i in range(dump.n_shards):
                off = dump.off(i)
                hi = int(off.max()) + 1
                z = np.r_[-1, np.nonzero(np.asarray(data[:hi]) == 0)[0]]   # documents start after each token 0
                k = np.searchsorted(z, off, side="right")              # documents begun up to the row (>= 1)
                start = z[k - 1] + 1
                xs.append(dump.real(i))
                toks.append(dump.tok(i))
                offs.append(off)
                poss.append(dump.pos(i))
                ch.append(np.full(len(off), j, np.int32))
                srcs.append(np.full(len(off), self.sources.index(name), np.int32))
                docs.append(ndoc + k - k.min())
                dps.append((off - start).astype(np.int64))
                sub.append(np.full(len(off), c, np.int32))
                ndoc += int(k.max() - k.min()) + 1
        self.x = np.concatenate(xs)
        self.tok = np.concatenate(toks).astype(np.int64)
        self.off = np.concatenate(offs)
        self.pos = np.concatenate(poss)
        self.chunk = np.concatenate(ch)
        self.src = np.concatenate(srcs)
        self.doc = np.concatenate(docs)
        self.docpos = np.concatenate(dps)
        sub = np.concatenate(sub)
        # test split: chunk suffix 3 (dumps named <source>-<c>), else every 4th document
        self.split = (sub == 3) if (sub >= 0).all() and (sub == 3).any() else (self.doc % 4 == 3)
        if max_rows and len(self.x) > max_rows:
            keep = np.sort(np.random.default_rng(0).permutation(len(self.x))[:max_rows])
            for a in ("x", "tok", "off", "pos", "chunk", "src", "doc", "docpos", "split"):
                setattr(self, a, getattr(self, a)[keep])
        self.posb = np.searchsorted(np.array(POS_EDGES), self.docpos, side="right").astype(np.int32)

    @classmethod
    def from_arrays(cls, x, tok, src, doc, docpos, split, sources, tok_cls=None):
        """An EvalSet of given rows and labels (tests, synthetic data)."""
        es = cls.__new__(cls)
        es.dirs, es.dumps, es.bins, es.sources = [], [], [], list(sources)
        es.x, es.tok, es.src = np.asarray(x, np.float32), np.asarray(tok, np.int64), np.asarray(src, np.int32)
        es.doc, es.docpos, es.split = np.asarray(doc), np.asarray(docpos), np.asarray(split, bool)
        n = len(es.x)
        es.off, es.pos, es.chunk = np.arange(n), np.asarray(docpos), np.zeros(n, np.int32)
        es.posb = np.searchsorted(np.array(POS_EDGES), es.docpos, side="right").astype(np.int32)
        es.cls = np.zeros(n, np.int32) if tok_cls is None else np.asarray(tok_cls, np.int32)
        return es

    def __len__(self):
        return len(self.x)

    def tokenizer(self):
        from .features import find_tokenizer
        return find_tokenizer(self.dumps[0], None)


# ------------------------------------------------------------------ codes

class Codes:
    """An SAE's codes of the rows as COO entries: row r, latent l, value v (topk: the activation; coded kinds: the
    level), unit u (2 l + (v < 0)), the unit's value |v|, the selection score, and the decoder contribution's coefficient coef (x_hat -
    b_dec = sum coef d_l in the normalized input space: topk a; coded s g_l v)."""

    @classmethod
    def from_coo(cls, r, lat, v, n, m, coef=None):
        """Codes given as COO entries (tests, synthetic data)."""
        c = cls.__new__(cls)
        c.r, c.lat, c.v = np.asarray(r, np.int64), np.asarray(lat, np.int64), np.asarray(v, np.float32)
        c.coef = c.v.astype(np.float64) if coef is None else np.asarray(coef, np.float64)
        c.score = np.abs(c.v)
        c.unit = 2 * c.lat + (c.v < 0)
        c.uval = np.abs(c.v)
        c.n, c.m = n, m
        c.count = np.bincount(c.unit, minlength=2 * m)
        return c

    def __init__(self, p, cfg, x, batch=4096):
        R, L, V, C, SC = [], [], [], [], []
        g = np.array(SM.gain(p, cfg)) if "log_g" in p else None
        for a in range(0, len(x), batch):
            idx, vals, score, s = SM.encode(p, cfg, x[a:a + batch])
            nz = vals != 0
            r, c = np.nonzero(nz)
            R.append(a + r)
            L.append(idx[r, c])
            V.append(vals[r, c])
            SC.append(score[r, c])
            coef = vals[r, c].astype(np.float64)
            if s is not None:
                coef = coef * s[r]
            if g is not None:
                coef = coef * g[idx[r, c]]
            C.append(coef)
        self.r = np.concatenate(R).astype(np.int64)
        self.lat = np.concatenate(L).astype(np.int64)
        self.v = np.concatenate(V).astype(np.float32)
        self.coef = np.concatenate(C)
        self.score = np.concatenate(SC)                 # the selection score (topk: the activation; coded: |pre|)
        self.unit = 2 * self.lat + (self.v < 0)
        self.uval = np.abs(self.v)
        self.n, self.m = len(x), cfg.m
        self.count = np.bincount(self.unit, minlength=2 * cfg.m)


# ------------------------------------------------------------------ small tools

def cos_rows(a, b, eps=1e-12):
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + eps)


def unit_dirs(p, cfg):
    """Per unit its decoder direction in the normalized input space (unit 2 l + 1 = the - side: -d_l), and the
    encoder direction (normalized column of W_enc, signed the same)."""
    D = np.array(p["W_dec"], np.float64)
    E = np.array(p["W_enc"], np.float64).T
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    return np.repeat(D, 2, axis=0) * np.tile([1.0, -1.0], cfg.m)[:, None], \
        np.repeat(E, 2, axis=0) * np.tile([1.0, -1.0], cfg.m)[:, None]


def logreg(X, y, l2=1e-2, iters=30, w=None):
    """Logistic regression by Newton's method (X (n, k) float64, y 0/1; class-balanced weights): (weights, bias,
    mean, std) of the standardized features."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = np.c_[(X - mu) / sd, np.ones(len(X))]
    if w is None:
        pw = y.mean()
        w = np.where(y > 0, 0.5 / max(pw, 1e-9), 0.5 / max(1 - pw, 1e-9))
    b = np.zeros(Z.shape[1])
    reg = l2 * np.r_[np.ones(Z.shape[1] - 1), 0.0] * w.sum() / len(w)
    for _ in range(iters):
        t = Z @ b
        q = 1.0 / (1.0 + np.exp(-np.clip(t, -30, 30)))
        g = Z.T @ (w * (q - y)) / len(y) + reg * b
        H = (Z * (w * q * (1 - q))[:, None]).T @ Z / len(y) + np.diag(reg + 1e-9)
        step = np.linalg.solve(H, g)
        b -= step
        if np.abs(step).max() < 1e-6:
            break
    return b, mu, sd


def logreg_predict(model, X):
    b, mu, sd = model
    return np.c_[(X - mu) / sd, np.ones(len(X))] @ b > 0


def balanced_acc(pred, y):
    y = y.astype(bool)
    if y.all() or not y.any():
        return float("nan")
    return float(0.5 * (pred[y].mean() + (~pred[~y]).mean()))


def f1(pred, y):
    tp = (pred & y).sum()
    return float(2 * tp / max(pred.sum() + y.sum(), 1))


# ------------------------------------------------------------------ sign coherence

def pseudo_entries(codes, units, halves, rng):
    """COO (row, pseudo id) of the units (pseudo ids 0..len(units)-1) and of two random halves of each unit in
    `halves` (ids len(units) + 2 j, + 1)."""
    pid = np.full(2 * codes.m, -1, np.int64)
    pid[units] = np.arange(len(units))
    sel = pid[codes.unit] >= 0
    R, P = [codes.r[sel]], [pid[codes.unit[sel]]]
    hid = np.full(2 * codes.m, -1, np.int64)
    hid[halves] = np.arange(len(halves))
    hs = hid[codes.unit] >= 0
    R.append(codes.r[hs])
    P.append(len(units) + 2 * hid[codes.unit[hs]] + rng.integers(0, 2, int(hs.sum())))
    return np.concatenate(R), np.concatenate(P)


def profiles(es, codes, r, pid, n_p, emb=None, x_norm=1.0, chunk=1 << 20):
    """Per pseudo unit: count, token distribution (sorted unique (pid, tok) keys and counts), mean centered token
    embedding, centered label profile, centered co-activation profile over the latents, mean centered residual."""
    import mlx.core as mx
    cnt = np.bincount(pid, minlength=n_p).astype(np.float64)
    out = dict(count=cnt)
    V = int(es.tok.max()) + 1
    key = pid * V + es.tok[r]
    uk, uc = np.unique(key, return_counts=True)
    out["tok_keys"], out["tok_counts"] = uk, uc.astype(np.float64)
    out["V"] = V
    # label profiles: p(c | unit) - p(c), concatenated over source, token class, position bucket
    labs = []
    for lab, C in ((es.src, len(es.sources)), (es.cls, len(TOKEN_CLASSES)), (es.posb, len(POS_EDGES) + 1)):
        base = np.bincount(lab, minlength=C) / len(lab)
        c = np.bincount(pid * C + lab[r], minlength=n_p * C).reshape(n_p, C) / np.maximum(cnt, 1)[:, None]
        labs.append(c - base)
    out["lab"] = np.concatenate(labs, axis=1)
    # mean centered embedding of the tokens
    if emb is not None:
        tok_mean = emb[es.tok].mean(0) if len(es.tok) < 2_000_000 else emb[es.tok[::4]].mean(0)
        S = np.zeros((n_p, emb.shape[1]))
        kp, kt = uk // V, uk % V
        for a in range(0, len(uk), chunk):
            np.add.at(S, kp[a:a + chunk], emb[kt[a:a + chunk]] * uc[a:a + chunk, None])
        out["emb"] = S / np.maximum(cnt, 1)[:, None] - tok_mean
    # co-activation over latents and mean residual: scatter-adds on the GPU
    o = np.argsort(codes.r, kind="stable")
    lat_by_row = codes.lat[o]
    row_start = np.searchsorted(codes.r[o], np.arange(codes.n + 1))
    co = mx.zeros((n_p, codes.m))
    xs = mx.zeros((n_p, es.x.shape[1]))
    for a in range(0, len(r), 1 << 18):
        rr, pp = r[a:a + (1 << 18)], pid[a:a + (1 << 18)]
        n_act = row_start[rr + 1] - row_start[rr]
        rep = np.repeat(np.arange(len(rr)), n_act)
        within = np.arange(len(rep)) - np.repeat(np.cumsum(n_act) - n_act, n_act)
        ll = lat_by_row[row_start[rr][rep] + within]
        co = co.at[mx.array(pp[rep]), mx.array(ll)].add(1.0)
        xs = xs.at[mx.array(pp)].add(mx.array(es.x[rr] * x_norm))
        mx.eval(co, xs)
    freq = np.bincount(codes.lat, minlength=codes.m) / codes.n
    out["co"] = np.array(co, np.float64) / np.maximum(cnt, 1)[:, None] - freq
    out["res"] = np.array(xs, np.float64) / np.maximum(cnt, 1)[:, None] - es.x.mean(0) * x_norm
    return out


def tok_cos(P, a, b):
    """Cosine of the token count vectors of pseudo units a, b (arrays)."""
    V, uk, uc = P["V"], P["tok_keys"], P["tok_counts"]
    pk = uk // V
    st = np.searchsorted(pk, np.arange(int(pk.max()) + 2 if len(pk) else 1))
    nrm = np.sqrt(np.bincount(pk, weights=uc * uc, minlength=len(st)))
    out = np.zeros(len(a))
    for j, (i, k) in enumerate(zip(a, b)):
        ta, ca = uk[st[i]:st[i + 1]] % V, uc[st[i]:st[i + 1]]
        tb, cb = uk[st[k]:st[k + 1]] % V, uc[st[k]:st[k + 1]]
        _, ia, ib = np.intersect1d(ta, tb, assume_unique=True, return_indices=True)
        out[j] = (ca[ia] * cb[ib]).sum() / max(nrm[i] * nrm[k], 1e-12)
    return out


def pair_signals(P, a, b, lat_a, lat_b, dirs_a, dirs_b):
    """The relatedness signals of pseudo-unit pairs (a[j], b[j]); lat_*: the latents (excluded from the
    co-activation profiles), dirs_*: (n, q, d) directions projected out of the residual means."""
    sig = {"tok": tok_cos(P, a, b), "lab": cos_rows(P["lab"][a], P["lab"][b])}
    if "emb" in P:
        sig["emb"] = cos_rows(P["emb"][a], P["emb"][b])
    ca, cb = P["co"][a].copy(), P["co"][b].copy()
    for L in (lat_a, lat_b):
        ca[np.arange(len(a)), L] = 0.0
        cb[np.arange(len(a)), L] = 0.0
    sig["co"] = cos_rows(ca, cb)
    ra, rb = P["res"][a].copy(), P["res"][b].copy()
    Q = np.concatenate([dirs_a, dirs_b], axis=1)                 # (n, 2q, d): an orthonormal basis per pair
    for j in range(len(a)):
        q, _ = np.linalg.qr(Q[j].T)
        ra[j] -= q @ (q.T @ ra[j])
        rb[j] -= q @ (q.T @ rb[j])
    sig["res"] = cos_rows(ra, rb)
    return sig


def coherence(es, codes, p, cfg, pairs=None, emb=None, n_eval=200, minor=0.05, max_pairs=2000, n_null=2000,
              n_half=500, r_min=0.8, signals=SIGNALS, seed=0):
    """Sign coherence (module doc). pairs: (n, 2) unit pairs to compare (default: each signed latent's + and - unit,
    the latents with both sides alive). Returns dict(summary, per-pair arrays)."""
    rng = np.random.default_rng(seed)
    cnt = codes.count
    dirs_d, dirs_e = unit_dirs(p, cfg)
    res = {}
    if pairs is None:
        pos, neg = cnt[0::2], cnt[1::2]
        tot = pos + neg
        alive = tot >= n_eval                                   # enough activations to tell
        share = np.minimum(pos, neg) / np.maximum(tot, 1)
        two = alive & (share >= minor)
        res.update(evaluable=int(alive.sum()), evaluable_frac=float(alive.sum() / cfg.m),
                   one_sided=int((alive & ~two).sum()), bipolar=int(two.sum()),
                   one_sided_frac=float((alive & ~two).sum() / max(alive.sum(), 1)),
                   bipolar_frac=float(two.sum() / max(alive.sum(), 1)),
                   minor_share_median=float(np.median(share[alive])) if alive.any() else float("nan"))
        lat = np.nonzero(two)[0]
        pairs = np.stack([2 * lat, 2 * lat + 1], axis=1)
    pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
    res["pairs"] = int(len(pairs))
    if len(pairs) == 0:
        return dict(summary=res)
    if len(pairs) > max_pairs:
        pairs = pairs[np.sort(rng.permutation(len(pairs))[:max_pairs])]
    n_pairs = len(pairs)
    # null: unit a of one pair vs unit b of another; split halves of units with >= 40 activations
    i, j = rng.integers(0, n_pairs, n_null), rng.integers(0, n_pairs, n_null)
    keep = (i != j) & (pairs[i, 0] // 2 != pairs[j, 1] // 2)
    null = np.stack([pairs[i[keep], 0], pairs[j[keep], 1]], axis=1)
    cand = np.unique(pairs)
    cand = cand[cnt[cand] >= 40]
    halves = cand[rng.permutation(len(cand))[:n_half]]
    units = np.unique(np.r_[pairs.reshape(-1), null.reshape(-1)])
    r, pid = pseudo_entries(codes, units, halves, rng)
    P = profiles(es, codes, r, pid, len(units) + 2 * len(halves), emb, cfg.norm)
    ix = {int(u): k for k, u in enumerate(units)}

    def sig_of(ua, ub, pa, pb):
        dirs = lambda u: np.stack([dirs_d[u], dirs_e[u]], axis=1)
        s = pair_signals(P, pa, pb, ua // 2, ub // 2, dirs(ua), dirs(ub))
        return {k: v for k, v in s.items() if k in signals}

    S = sig_of(pairs[:, 0], pairs[:, 1], np.array([ix[u] for u in pairs[:, 0]]), np.array([ix[u] for u in pairs[:, 1]]))
    N = sig_of(null[:, 0], null[:, 1], np.array([ix[u] for u in null[:, 0]]), np.array([ix[u] for u in null[:, 1]]))
    hp = len(units) + 2 * np.arange(len(halves))
    H = sig_of(halves, halves, hp, hp + 1)

    def rel(sig):
        """mean over signals of the percentile among the null pairs."""
        pct = lambda v, ref: (np.searchsorted(ref, v, side="left") + np.searchsorted(ref, v, side="right")) / (2 * len(ref))
        return np.mean([pct(sig[k], np.sort(N[k])) for k in sig], axis=0)               # (mid-ranks: ties)

    rp, rn, rh = rel(S), rel(N), rel(H)
    r_null95 = float(np.quantile(rn, 0.95))
    coh = rp > r_min
    res.update(coherent=int(coh.sum()), unrelated=int((~coh).sum()), coherent_frac_of_bipolar=float(coh.mean()),
               null_coherent_frac=float((rn > r_min).mean()), halves_coherent_frac=float((rh > r_min).mean()),
               r_median=float(np.median(rp)), r_min=r_min, r_null95=r_null95, null_r_median=float(np.median(rn)),
               signals={k: dict(pairs_median=float(np.median(S[k])), null_median=float(np.median(N[k])),
                                null_p95=float(np.quantile(N[k], 0.95)), halves_median=float(np.median(H[k])))
                        for k in S})
    if "bipolar" in res:
        res["coherent_frac_of_evaluable"] = float(coh.mean() * res["bipolar_frac"])
        res["unrelated_frac_of_evaluable"] = float((~coh).mean() * res["bipolar_frac"])
    return dict(summary=res, pairs=pairs, r=rp, signals=S, coherent=coh)


def describe_pairs(es, codes, vocab, pairs, r, n=12, top=8):
    """The n least and n most related pairs: per side its count, top tokens and source shares (for reading)."""
    o = np.argsort(r)
    pick = list(o[:n]) + list(o[-n:])
    out = []
    for j in pick:
        e = dict(latents=[int(pairs[j, 0] // 2), int(pairs[j, 1] // 2)], units=[int(pairs[j, 0]), int(pairs[j, 1])],
                 r=float(r[j]), sides=[])
        for u in pairs[j]:
            rows = codes.r[codes.unit == u]
            t, c = np.unique(es.tok[rows], return_counts=True)
            ot = np.argsort(-c)[:top]
            sc = np.bincount(es.src[rows], minlength=len(es.sources)) / max(len(rows), 1)
            e["sides"].append(dict(n=int(len(rows)), tokens=[[vocab.text[int(t[i])], int(c[i])] for i in ot],
                                   sources={es.sources[i]: round(float(sc[i]), 2) for i in np.argsort(-sc)[:3]}))
        out.append(e)
    return out


def antipodal_pairs(p, thr=-0.8, chunk=4096):
    """Latent pairs (i, j), i < j, whose decoder rows have cosine < thr (each latent with its most negative partner)."""
    import mlx.core as mx
    W = p["W_dec"]
    W = W / mx.linalg.norm(W, axis=-1, keepdims=True)
    best, arg = [], []
    for a in range(0, W.shape[0], chunk):
        c = W[a:a + chunk] @ W.T
        best.append(np.array(c.min(axis=1)))
        arg.append(np.array(c.argmin(axis=1)))
    best, arg = np.concatenate(best), np.concatenate(arg)
    i = np.nonzero(best < thr)[0]
    pr = np.unique(np.sort(np.stack([i, arg[i]], axis=1), axis=1), axis=0)
    return pr, best


def neighbor_pairs(p, lo=0.4, hi=0.8, n=2000, chunk=4096, seed=0):
    """Up to n latent pairs (i, j), i < j, of decoder cosine in [lo, hi): related but distinct features (a positive
    control for the coherence signals: their + units should be more related than random pairs)."""
    import mlx.core as mx
    W = p["W_dec"]
    W = W / mx.linalg.norm(W, axis=-1, keepdims=True)
    out = []
    for a in range(0, W.shape[0], chunk):
        c = np.array(W[a:a + chunk] @ W.T)
        i, j = np.nonzero((c >= lo) & (c < hi))
        i = i + a
        keep = i < j
        out.append(np.stack([i[keep], j[keep]], axis=1))
    pr = np.concatenate(out) if out else np.zeros((0, 2), np.int64)
    rng = np.random.default_rng(seed)
    return pr[rng.permutation(len(pr))[:n]]


# ------------------------------------------------------------------ monosemanticity proxies

def unit_stats(es, codes, n_min=20):
    """Per unit with >= n_min activations: token entropy (bits), purity of source / token class / position, doc
    concentration; their medians (and activation-weighted means)."""
    u, r = codes.unit, codes.r
    nU = 2 * codes.m
    cnt = codes.count.astype(np.float64)
    ok = cnt >= n_min
    out = dict(units=int(ok.sum()), alive_units=int((cnt > 0).sum()))

    def entropy_of(key_hi, key_lo, base):
        k, c = np.unique(key_hi * base + key_lo, return_counts=True)
        g = k // base
        n = np.bincount(g, weights=c, minlength=nU)
        h = np.log2(np.maximum(n, 1)) - np.bincount(g, weights=c * np.log2(c), minlength=nU) / np.maximum(n, 1)
        mx_ = np.zeros(nU)
        np.maximum.at(mx_, g, c)
        return h, mx_ / np.maximum(n, 1)

    h_tok, top_tok = entropy_of(u, es.tok[r], int(es.tok.max()) + 1)
    _, top_doc = entropy_of(u, es.doc[r], int(es.doc.max()) + 1)
    per = dict(token_entropy=h_tok, top_token_share=top_tok, doc_concentration=top_doc)
    for name, lab, C in (("source_purity", es.src, len(es.sources)), ("class_purity", es.cls, len(TOKEN_CLASSES)),
                         ("position_purity", es.posb, len(POS_EDGES) + 1)):
        c = np.bincount(u * C + lab[r], minlength=nU * C).reshape(nU, C)
        per[name] = c.max(1) / np.maximum(c.sum(1), 1)
    for k, v in per.items():
        out[k] = float(np.median(v[ok])) if ok.any() else float("nan")
        out[k + "_weighted"] = float((v[ok] * cnt[ok]).sum() / max(cnt[ok].sum(), 1))
    out["base_source_purity"] = float(np.bincount(es.src).max() / len(es.src))
    out["base_class_purity"] = float(np.bincount(es.cls).max() / len(es.cls))
    out["freq_gt_10pct_units"] = float(np.mean(cnt / codes.n > 0.1))
    return out, per


# ------------------------------------------------------------------ sparse probing

def feature_matrix(codes, rows, feats, signed_latents=False):
    """(len(rows), len(feats)) dense values of units (or latents with signed values) at the given rows."""
    col = np.full((codes.m if signed_latents else 2 * codes.m), -1, np.int64)
    col[feats] = np.arange(len(feats))
    rowmap = np.full(codes.n, -1, np.int64)
    rowmap[rows] = np.arange(len(rows))
    key = codes.lat if signed_latents else codes.unit
    val = codes.v if signed_latents else codes.uval
    sel = (col[key] >= 0) & (rowmap[codes.r] >= 0)
    X = np.zeros((len(rows), len(feats)))
    X[rowmap[codes.r[sel]], col[key[sel]]] = val[sel]
    return X


def mean_diff(codes, y, rows, signed_latents=False):
    """|mean over positives - mean over negatives| per unit (or latent) over the rows."""
    inr = np.zeros(codes.n, bool)
    inr[rows] = True
    yy = np.zeros(codes.n, bool)
    yy[rows] = y
    key = codes.lat if signed_latents else codes.unit
    val = codes.v if signed_latents else codes.uval
    sel = inr[codes.r]
    n_k = codes.m if signed_latents else 2 * codes.m
    sp = np.bincount(key[sel], weights=val[sel] * yy[codes.r[sel]], minlength=n_k)
    sn = np.bincount(key[sel], weights=val[sel] * ~yy[codes.r[sel]], minlength=n_k)
    return np.abs(sp / max(y.sum(), 1) - sn / max((~y).sum(), 1))


class Pooled:
    """Codes mean-pooled over segments of `seg` consecutive tokens of a document (SAEBench probes mean-pooled
    sequences): the same fields as Codes with r = the segment, for the sequence-level (source) tasks."""

    def __init__(self, es, codes, seg=64):
        key = (es.chunk.astype(np.int64) << 40) + (es.doc.astype(np.int64) << 16) + es.docpos // seg
        u, first, self.row_seg = np.unique(key, return_index=True, return_inverse=True)
        size = np.bincount(self.row_seg).astype(np.float64)
        self.n, self.m = len(u), codes.m
        self.src, self.split = es.src[first], es.split[first]
        for name, val in (("unit", codes.uval), ("lat", codes.v)):
            k, inv = np.unique(self.row_seg[codes.r] * (2 * codes.m) + getattr(codes, name), return_inverse=True)
            sums = np.bincount(inv, weights=val) / size[k // (2 * codes.m)]
            setattr(self, "_" + name, (k // (2 * codes.m), k % (2 * codes.m), sums))
        self.r, self.unit, self.uval = self._unit
        _, self.lat, self.v = self._lat
        self.r_lat = self._lat[0]

    def view(self, signed_latents):
        """A Codes-like object whose r matches the values used (units or signed latents)."""
        o = type("PooledView", (), {})()
        o.n, o.m, o.lat, o.v, o.unit, o.uval = self.n, self.m, self.lat, self.v, self.unit, self.uval
        o.r = self.r_lat if signed_latents else self.r
        return o


def tasks(es, min_pos=200):
    """Binary probing tasks (name, y over all rows): each token class vs the rest (token level)."""
    out = [(f"class:{c}", es.cls == i) for i, c in enumerate(TOKEN_CLASSES)]
    ok = lambda y, sp: min(y[sp].sum(), (~y[sp]).sum())
    return [(n, y) for n, y in out if ok(y, ~es.split) >= min_pos and ok(y, es.split) >= min_pos // 4]


def seq_tasks(pooled, sources, min_pos=40):
    """Sequence-level tasks over pooled segments: each source vs the rest."""
    if len(sources) < 2:
        return []
    out = [(f"source:{s}", pooled.src == i) for i, s in enumerate(sources)]
    ok = lambda y, sp: min(y[sp].sum(), (~y[sp]).sum())
    return [(n, y) for n, y in out if ok(y, ~pooled.split) >= min_pos and ok(y, pooled.split) >= min_pos // 4]


def balanced_rows(y, rows, rng, cap=8000):
    """Up to cap positives and as many negatives among rows."""
    pos, neg = rows[y[rows]], rows[~y[rows]]
    n = min(len(pos), len(neg), cap)
    return np.sort(np.r_[rng.choice(pos, n, replace=False), rng.choice(neg, n, replace=False)])


def sparse_probing(es, codes, ks=(1, 2, 5, 20), signed_latents=False, seed=0, pooled=None):
    """Token-class tasks on the tokens' codes, source tasks on codes mean-pooled over 64-token segments."""
    rng = np.random.default_rng(seed)
    pooled = pooled or Pooled(es, codes)
    jobs = [(n, y, codes, es.split) for n, y in tasks(es)] + \
        [(n, y, pooled.view(signed_latents), pooled.split) for n, y in seq_tasks(pooled, es.sources)]
    out = {}
    for name, y, C, split in jobs:
        tr_all, te_all = np.nonzero(~split)[0], np.nonzero(split)[0]
        tr, te = balanced_rows(y, tr_all, rng), balanced_rows(y, te_all, rng)
        md = mean_diff(C, y[tr], tr, signed_latents)
        order = np.argsort(-md)
        res = {}
        for k in ks:
            f = order[:k]
            m = logreg(feature_matrix(C, tr, f, signed_latents), y[tr].astype(float))
            res[str(k)] = balanced_acc(logreg_predict(m, feature_matrix(C, te, f, signed_latents)), y[te])
        out[name] = res
    return out


def residual_probing(es, norm, seed=0, steps=300):
    """The tasks' balanced test accuracy of a logistic probe on the full residual stream (MLX, Adam)."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    rng = np.random.default_rng(seed)
    key = (es.chunk.astype(np.int64) << 40) + (es.doc.astype(np.int64) << 16) + es.docpos // 64
    _, first, seg = np.unique(key, return_index=True, return_inverse=True)
    xp = np.zeros((len(first), es.x.shape[1]))
    np.add.at(xp, seg, es.x)
    xp /= np.bincount(seg)[:, None]
    po = type("P", (), dict(src=es.src[first], split=es.split[first]))
    jobs = [(n, y, es.x, es.split) for n, y in tasks(es)] + \
        [(n, y, xp.astype(np.float32), po.split) for n, y in seq_tasks(po, es.sources)]
    out = {}
    for name, y, XX, split in jobs:
        tr_all, te_all = np.nonzero(~split)[0], np.nonzero(split)[0]
        tr, te = balanced_rows(y, tr_all, rng), balanced_rows(y, te_all, rng)
        X = mx.array(XX[tr] * norm)
        Y = mx.array(y[tr].astype(np.float32))
        mu = X.mean(0)
        sd = mx.sqrt(((X - mu) ** 2).mean(0)) + 1e-6
        P = {"w": mx.zeros((X.shape[1],)), "b": mx.zeros(())}
        opt = optim.Adam(learning_rate=1e-2)

        def lf(P):
            t = ((X - mu) / sd) @ P["w"] + P["b"]
            return nn.losses.binary_cross_entropy(t, Y, with_logits=True).mean() + 1e-4 * (P["w"] ** 2).sum()

        vg = mx.value_and_grad(lf)
        for _ in range(steps):
            _, g = vg(P)
            opt.update(P, g)
            mx.eval(P)
        t = np.array(((mx.array(XX[te] * norm) - mu) / sd) @ P["w"] + P["b"])
        out[name] = balanced_acc(t > 0, y[te])
    return out


def probe_summary(pr):
    """Mean balanced accuracy per task group (source / class) and k."""
    out = {}
    for grp in ("source", "class"):
        names = [n for n in pr if n.startswith(grp + ":")]
        if not names:
            continue
        v = pr[names[0]]
        if isinstance(v, dict):
            out[grp] = {k: float(np.nanmean([pr[n][k] for n in names])) for k in v}
        else:
            out[grp] = float(np.nanmean([pr[n] for n in names]))
    return out


# ------------------------------------------------------------------ absorption

def absorption(es, codes, p, cfg, vocab, seed=0, steps=400, tau=0.03, k_max=5, min_test=30, cos_min=0.1,
               share_min=0.4):
    """First-letter absorption (module doc): probe accuracy, mean main-unit F1, miss and absorption rates over the
    letters with >= min_test test positives."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    letter = vocab.letter[es.tok]
    words = np.nonzero(letter >= 0)[0]
    tr, te = words[~es.split[words]], words[es.split[words]]
    if len(tr) < 1000 or len(te) < 200:
        return dict(skipped="too few word tokens")
    X = mx.array(es.x[tr] * cfg.norm)
    Y = mx.array(letter[tr].astype(np.int32))
    P = {"W": mx.zeros((X.shape[1], 26)), "b": mx.zeros((26,))}
    opt = optim.Adam(learning_rate=3e-3)
    lf = lambda P: nn.losses.cross_entropy(X @ P["W"] + P["b"], Y).mean() + 1e-4 * (P["W"] ** 2).sum()
    vg = mx.value_and_grad(lf)
    for _ in range(steps):
        _, g = vg(P)
        opt.update(P, g)
        mx.eval(P)
    W = np.array(P["W"], np.float64)
    pred_te = np.array(mx.argmax(mx.array(es.x[te] * cfg.norm) @ P["W"] + P["b"], axis=1))
    probe_acc = float((pred_te == letter[te]).mean())
    dirs, _ = unit_dirs(p, cfg)
    # per active entry of the test rows: its contribution along each letter's probe direction
    rowpos = np.full(codes.n, -1, np.int64)
    rowpos[te] = np.arange(len(te))
    sel = rowpos[codes.r] >= 0
    e_row, e_unit, e_coef = rowpos[codes.r[sel]], codes.unit[sel], np.abs(codes.coef[sel])
    res, rates = {}, []
    for L in range(26):
        ytr, yte = letter[tr] == L, letter[te] == L
        if yte.sum() < min_test or ytr.sum() < min_test:
            continue
        md = mean_diff(codes, ytr, tr)
        order = np.argsort(-md)
        main, best = [], 0.0
        for k in range(1, k_max + 1):
            f = order[:k]
            m = logreg(feature_matrix(codes, tr, f), ytr.astype(float))
            sc = f1(logreg_predict(m, feature_matrix(codes, tr, f)), ytr)
            if k > 1 and sc - best <= tau:
                break
            main, best = list(f), sc
        w = W[:, L] - W.mean(1)
        w /= np.linalg.norm(w)
        cos_u = dirs @ w                                          # per unit: cos(decoder direction, probe)
        tp = np.nonzero(yte & (pred_te == L))[0]
        if len(tp) == 0:
            continue
        ismain = np.zeros(2 * codes.m, bool)
        ismain[main] = True
        e = np.isin(e_row, tp)
        er, eu, ec = e_row[e], e_unit[e], e_coef[e]
        fired = np.zeros(len(te), bool)
        fired[er[ismain[eu]]] = True
        miss = tp[~fired[tp]]
        proj = ec * cos_u[eu]
        o = np.lexsort((-proj, er))
        first = np.r_[True, er[o][1:] != er[o][:-1]]
        top_u = np.full(len(te), -1)
        top_u[er[o][first]] = eu[o][first]
        top_p = np.zeros(len(te))
        top_p[er[o][first]] = proj[o][first]
        tot_p = np.bincount(er, weights=proj, minlength=len(te))
        absorbed = (top_u[miss] >= 0) & (cos_u[np.maximum(top_u[miss], 0)] >= cos_min) & \
            (tot_p[miss] > 0) & (top_p[miss] >= share_min * tot_p[miss])
        res[chr(97 + L)] = dict(main=[int(v) for v in main], f1=best, tp=int(len(tp)), miss=float(len(miss) / len(tp)),
                                absorbed=float(absorbed.sum() / len(tp)))
        rates.append((best, len(miss) / len(tp), absorbed.sum() / len(tp), len(main)))
    if not rates:
        return dict(probe_acc=probe_acc, letters=0)
    a = np.array(rates, np.float64)
    return dict(probe_acc=probe_acc, letters=len(rates), main_f1=float(a[:, 0].mean()), miss_rate=float(a[:, 1].mean()),
                absorption_rate=float(a[:, 2].mean()), main_units=float(a[:, 3].mean()), per_letter=res)


# ------------------------------------------------------------------ driver

def load_emb(ckpt):
    """The checkpoint's tied embedding rows, unit-normalized (float32), or None."""
    path = Path(ckpt) / "E.npy" if ckpt else None
    if not path or not path.exists():
        return None
    E = np.load(path).astype(np.float32)
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)


def fvu_of(p, cfg, x, batch=4096):
    err, var = 0.0, ((x.astype(np.float64) - x.mean(0)) ** 2).sum()
    for a in range(0, len(x), batch):
        err += ((x[a:a + batch].astype(np.float64) - SM.reconstruct(p, cfg, x[a:a + batch])) ** 2).sum()
    return float(err / var)


def evaluate(p, cfg, es, vocab, emb=None, parts=("coherence", "stats", "probing", "absorption"), seed=0):
    es.cls = vocab.cls[es.tok].astype(np.int32)
    codes = Codes(p, cfg, es.x)
    out = dict(kind=cfg.kind, m=cfg.m, k=cfg.k, rows=len(es), sources=es.sources, fvu=fvu_of(p, cfg, es.x),
               dead=float(np.mean(np.bincount(codes.lat, minlength=cfg.m) == 0)), l0=float(len(codes.r) / len(es)))
    if "coherence" in parts:
        if cfg.signed:
            c = coherence(es, codes, p, cfg, emb=emb, seed=seed)
            out["coherence"] = c["summary"]
            if "r" in c:
                out["coherence_examples"] = describe_pairs(es, codes, vocab, c["pairs"], c["r"])
        nb = neighbor_pairs(p, seed=seed)
        alive = codes.count[2 * nb].min(axis=1) >= 100 if len(nb) else np.zeros(0, bool)
        if alive.sum() >= 50:
            c = coherence(es, codes, p, cfg, pairs=2 * nb[alive], emb=emb, seed=seed)
            out["neighbors"] = c["summary"]
        pr, best = antipodal_pairs(p)
        out["antipodal_latent_frac"] = float(np.mean(best < -0.8))
        if not cfg.signed and len(pr):
            c = coherence(es, codes, p, cfg, pairs=2 * pr, emb=emb, seed=seed)
            out["antipodal"] = c["summary"]
            if "r" in c:
                out["antipodal_examples"] = describe_pairs(es, codes, vocab, c["pairs"], c["r"])
    if "stats" in parts:
        out["stats"], _ = unit_stats(es, codes)
    if "probing" in parts:
        pr = sparse_probing(es, codes, seed=seed)
        out["probing"] = probe_summary(pr)
        out["probing_tasks"] = pr
        if cfg.signed:
            ps = sparse_probing(es, codes, signed_latents=True, seed=seed)
            out["probing_signed_latents"] = probe_summary(ps)
        if cfg.kind == "topk":                    # the support only (as the coded kinds): is it the magnitudes?
            import copy
            c1 = copy.copy(codes)
            c1.uval, c1.v = np.ones_like(codes.uval), np.ones_like(codes.v)
            out["probing_support"] = probe_summary(sparse_probing(es, c1, seed=seed))
    if "absorption" in parts:
        ab = absorption(es, codes, p, cfg, vocab, seed=seed)
        out["absorption"] = ab
    return out


def summary_line(r):
    s = [f"{r['kind']} m {r['m']}: fvu {r['fvu']:.4f} dead {r['dead']:.3f}"]
    c = r.get("coherence")
    if c:
        s.append(f"one-sided {c['one_sided_frac']:.2f} bipolar {c['bipolar_frac']:.2f} (coherent "
                 f"{c.get('coherent_frac_of_bipolar', float('nan')):.2f}; null fp {c.get('null_coherent_frac', 0):.2f}, "
                 f"halves {c.get('halves_coherent_frac', 0):.2f})")
    if "neighbors" in r:
        s.append(f"neighbor pairs related {r['neighbors']['coherent_frac_of_bipolar']:.2f}")
    if "antipodal_latent_frac" in r:
        s.append(f"antipodal latents {r['antipodal_latent_frac']:.3f}")
    st = r.get("stats")
    if st:
        s.append(f"tok-H {st['token_entropy']:.2f} src-pur {st['source_purity']:.2f} cls-pur {st['class_purity']:.2f} "
                 f"doc-conc {st['doc_concentration']:.2f}")
    pb = r.get("probing")
    if pb:
        s.append("probe " + " ".join(f"{g} k1 {v['1']:.3f} k5 {v['5']:.3f}" for g, v in pb.items()))
    ab = r.get("absorption")
    if ab and "absorption_rate" in ab:
        s.append(f"absorption {ab['absorption_rate']:.3f} miss {ab['miss_rate']:.3f} (probe {ab['probe_acc']:.2f})")
    return " | ".join(s)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sae", required=True, nargs="+")
    ap.add_argument("--acts", required=True, nargs="+")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--parts", default="coherence,stats,probing,absorption")
    ap.add_argument("--residual-baseline", action="store_true", help="also probe the residual stream itself")
    ap.add_argument("--tokenizer")
    ap.add_argument("--checkpoint", help="for the token embeddings (default: the dump's)")
    ap.add_argument("--out", help="json (default SAE.interp.json)")
    ap.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    a = ap.parse_args(argv)
    import mlx.core as mx
    mx.set_default_device(mx.gpu if a.device == "gpu" else mx.cpu)
    es = EvalSet(a.acts, a.max_rows or None)
    vocab = Vocab(a.tokenizer or es.tokenizer(), int(es.dumps[0].meta.get("cfg", [32768])[0]))
    emb = load_emb(a.checkpoint or es.dumps[0].meta.get("checkpoint"))
    print(f"{len(es)} rows, sources {es.sources}, test {es.split.mean():.2f}", flush=True)
    if a.residual_baseline:
        es.cls = vocab.cls[es.tok].astype(np.int32)
        _, cfg, _ = SM.load(a.sae[0])
        rb = residual_probing(es, cfg.norm)
        print("residual probe:", json.dumps(probe_summary(rb)), flush=True)
        Path(str(a.out or a.sae[0]) + ".residual_probe.json").write_text(json.dumps(dict(summary=probe_summary(rb),
                                                                                       tasks=rb), indent=1))
    for s in a.sae:
        p, cfg, meta = SM.load(s)
        r = evaluate(p, cfg, es, vocab, emb, tuple(a.parts.split(",")))
        r["sae"] = s
        out = Path(a.out if a.out and len(a.sae) == 1 else str(s) + ".interp.json")
        out.write_text(json.dumps(r, indent=1, default=float))
        print(summary_line(r), flush=True)


if __name__ == "__main__":
    main()
