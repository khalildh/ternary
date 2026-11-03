"""Latent Sparse Attention (Prefrontal-AI, arXiv 2610.42147) on an integer hybrid checkpoint, measured on CPU.

LSA decides which keys each query reads. It does not change the attention arithmetic. Each layer's keys are
projected to a small index space and unit-normalized. Each closed cluster block of keys (window_size keys) is cut
into pools of pool_size consecutive keys, and Ward merges the pools into buckets. A query scores the bucket
centroids, picks the top_p buckets and reads their keys best first until top_k keys are held. It also always reads
the sink and the window. This is the flat design of the repo's torch reference (src/lsa/core/reference.py,
ward.py), ported to numpy. The index space is the training-free one: the layer's top index_dim principal
directions of its keys, fitted on a calibration document ("D-LSA (Training-Free)"). Queries go through the same
map.

Here the attention is the integer hybrid's own (tern/intref_hybrid.py probs / attend): the same integer scores,
iexp and Q15 probabilities, over the selected keys only (a mask), so every arm is an exact integer forward. The
forward is lens/patching.py HybridRef's layer loop with the attention swapped.

Arms (each a selection of keys, shared by a layer's 8 heads, as LSA's query_heads=all):
    full        causal attention (the model as trained)
    window      sink + the last W keys (StreamingLLM), the budget of LSA without its top_k
    window_eq   sink + the last W + top_k keys: the same key count as LSA
    block       buckets of 8 consecutive keys (cluster_algorithm=position; a Quest-like block-sparse baseline) in
                the same PCA space, the same top_p / top_k
    lsa         D-LSA (Training-Free), flat: Ward buckets, PCA of the post-RoPE keys (what the scores read)
    lsa_pre     the same on the pre-RoPE keys and queries (position-free, as LSA's key_and_query input)
    oracle      the exact top_k keys by the summed score of the 8 heads (an upper bound for any selector)

Metrics, on positions >= --from (where the budget is smaller than the context): next-token NLL (nats) and its
change against full; top-1 agreement with full; and the recall, the share of the full attention's probability
mass (each layer's own full softmax on that run's q, k) that falls on the selected keys.

    PYTHONPATH=. uv run python scripts/research_lsa/lsa_hybrid.py CKPT_DIR --docs docs.json --arms full,lsa
"""

import argparse
import json
import os
import sys
import time

import numpy as np

from tern import intref as R
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern import intref_train as RT

I64 = np.int64
NEG = np.iinfo(I64).min // 4


# ------------------------------------------------------------------ LSA flat selection (src/lsa/core, in numpy)

def rownorm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30)


def ward_rounds(pools, sizes, bucket_count, cap, max_rounds=256):
    """ward.py ward_rounds: each block's pools [G, P, d] merged by mutual cheapest Ward pairs down to bucket_count;
    the labels [G, P] (buckets numbered in the order of their first pool)."""
    G, P, _ = pools.shape
    sums = pools.copy()
    bs = sizes.astype(np.float64).copy()
    alive = np.ones((G, P), bool)
    parent = np.tile(np.arange(P), (G, 1))
    index = np.tile(np.arange(P), (G, 1))
    diag = np.eye(P, dtype=bool)
    for _ in range(max_rounds):
        left = alive.sum(1) - bucket_count
        if not (left > 0).any():
            break
        gram = sums @ sums.transpose(0, 2, 1)
        sq = np.diagonal(gram, axis1=1, axis2=2)
        merged = np.sqrt(np.maximum(sq[:, :, None] + sq[:, None, :] + 2 * gram, 0))
        al = np.sqrt(np.maximum(sq, 0))
        cost = al[:, :, None] + al[:, None, :] - merged
        ok = alive[:, :, None] & alive[:, None, :] & ~diag & (bs[:, :, None] + bs[:, None, :] <= cap)
        cost = np.where(ok, cost, np.inf)
        best = cost.argmin(2)
        bestc = np.take_along_axis(cost, best[:, :, None], 2)[:, :, 0]
        mutual = (bestc < np.inf) & (np.take_along_axis(best, best, 1) == index) & (index < best)
        rank = np.where(mutual, bestc, np.inf).argsort(1, kind="stable").argsort(1, kind="stable")
        mutual &= rank < np.maximum(left, 0)[:, None]
        if not mutual.any():
            break
        g, kept = np.nonzero(mutual)
        absorbed = best[g, kept]
        sums[g, kept] += sums[g, absorbed]
        bs[g, kept] += bs[g, absorbed]
        alive[g, absorbed] = False
        parent[g, absorbed] = kept
    for _ in range(int(np.ceil(np.log2(max(P, 2)))) + 1):
        parent = np.take_along_axis(parent, parent, 1)
    number = np.cumsum(alive, 1) - 1
    assert (alive.sum(1) <= bucket_count).all(), "ward stopped short of the bucket count"
    return np.take_along_axis(number, parent, 1)


def build_buckets(keys, pool, bucket, cap, block, algorithm="ward"):
    """reference.py build_buckets: the buckets of the closed cluster blocks of unit index keys [T, d] ->
    (centroids [m, d], members: a list of key-position arrays, block_bucket_count)."""
    T, d = keys.shape
    nblk = T // block
    nb = block // bucket
    blocks = keys[: nblk * block].reshape(nblk, block, d)
    pools = blocks.reshape(nblk, block // pool, pool, d).sum(2)
    if algorithm == "position":
        labels = np.tile(np.arange(block // pool) // (bucket // pool), (nblk, 1))
    else:
        labels = ward_rounds(pools, np.full(pools.shape[:2], pool), nb, cap)
    klab = np.repeat(labels, pool, axis=1)                                # [nblk, block]
    cent, members = [], []
    for b in range(nblk):
        for j in range(nb):
            pos = np.nonzero(klab[b] == j)[0]
            members.append(pos + b * block)
            cent.append(blocks[b, pos].sum(0))
    return rownorm(np.array(cent).reshape(-1, d)), members, nb


def select_lsa(iq, ik, a):
    """reference.py read: each query's keys [T, T] bool (expansion + window + sinks), from unit index queries iq,
    keys ik [T, d]."""
    T = ik.shape[0]
    keep = base_keep(T, a.sink, a.window)
    cent, members, nb = build_buckets(ik, a.pool, a.bucket, a.cap, a.window, a.cluster)
    scores = iq @ cent.T                                                 # [T, m]
    for i in range(T):
        vis = min(i // a.window * nb, len(members))
        if vis == 0:
            continue
        ws = max(0, i + 1 - a.window)
        s = scores[i, :vis]
        top = min(a.top_p, vis)
        picked = np.argpartition(-s, top - 1)[:top] if top < vis else np.arange(vis)
        picked = picked[np.argsort(-s[picked], kind="stable")]
        mem = np.concatenate([members[p] for p in picked])
        mem = mem[(mem >= a.sink) & (mem < ws)][: a.top_k]
        keep[i, mem] = True
    return keep


def base_keep(T, sink, window):
    i = np.arange(T)[:, None]
    j = np.arange(T)[None, :]
    return (j <= i) & ((i - j < window) | (j < sink))


def select_blocks(q, k, a, H, score="quest"):
    """The GPU-granular selection (docs/latent_sparse_attention.md "Block-sparse prefill"), per head [H, T, T]: each
    block of qb queries reads whole blocks of kb keys: block 0 (the sinks), the blocks the window of the block's first
    query touches through its own, and the top `nsel` other blocks by an integer score of the head's query sum
    qs = sum q over the query block against the key block: "cent" qs . (sum k), "quest" sum_d max(qs_d kmax_d,
    qs_d kmin_d) (Quest's bound on the block's best key). Ties go to the later block. Causal masking stays."""
    T = k.shape[0]
    DH = k.shape[1] // H
    qb, kb, n = a.qb, a.kb, a.nsel
    nk = -(-T // kb)
    qh = q.astype(np.int64).reshape(T, H, DH)
    kh = k.astype(np.int64).reshape(T, H, DH)
    pad = nk * kb - T
    kp = np.concatenate([kh, np.zeros((pad, H, DH), np.int64)]) if pad else kh
    kp = kp.reshape(nk, kb, H, DH)
    big = np.int64(1) << 40
    valid = (np.arange(nk * kb) < T).reshape(nk, kb)[:, :, None, None]
    ksum = kp.sum(1)
    kmax = np.where(valid, kp, -big).max(1)
    kmin = np.where(valid, kp, big).min(1)
    keep = np.zeros((H, T, T), bool)
    for q0 in range(0, T, qb):
        q1 = min(q0 + qb, T)
        bl = q1 - 1                               # the last query's block bounds the causal blocks
        last = bl // kb
        wfirst = max(0, q0 - a.window + 1) // kb
        always = {0} | set(range(wfirst, last + 1))
        cand = [b for b in range(last + 1) if b not in always]
        qs = qh[q0:q1].sum(0)                     # [H, DH]
        for h in range(H):
            chosen = set(always)
            if cand and n > 0:
                if score == "cent":
                    sc = np.array([int(qs[h] @ ksum[b, h]) for b in cand])
                else:
                    sc = np.array([int(np.maximum(qs[h] * kmax[b, h], qs[h] * kmin[b, h]).sum()) for b in cand])
                order = sorted(range(len(cand)), key=lambda i: (-sc[i], -cand[i]))
                chosen |= {cand[i] for i in order[:n]}
            cols = np.zeros(T, bool)
            for b in chosen:
                cols[b * kb:(b + 1) * kb] = True
            keep[h, q0:q1] = cols[None, :]
    return keep


def select_oracle(q, k, a):
    """The exact top_k keys of each query outside its sink / window, by the 8 heads' summed score q . k."""
    T = k.shape[0]
    keep = base_keep(T, a.sink, a.window)
    S = q.astype(np.float64) @ k.astype(np.float64).T
    j = np.arange(T)[None, :]
    i = np.arange(T)[:, None]
    cand = (j < i + 1 - a.window) & (j >= a.sink)
    S = np.where(cand, S, -np.inf)
    for r in range(T):
        n = int(cand[r].sum())
        if n == 0:
            continue
        kk = min(a.top_k, n)
        keep[r, np.argpartition(-S[r], kk - 1)[:kk]] = True
    return keep


# ------------------------------------------------------------------ the forward

class Model:
    def __init__(self, ckpt):
        self.cfg, par = HD.load_params(ckpt)
        c0 = self.cfg
        self.W = {n: IH.w8(par[n]) for n, _, _ in IH.mat_names(c0)}
        self.e = {n: np.asarray(par[n + ".e"], I64) for n, _, _ in IH.mat_names(c0)}
        self.g = {n: np.asarray(par[n], I64).reshape(-1) for n in IH.gain_names(c0)}
        self.tabs = IH.ckpt_tables(c0, c0.T)
        assert getattr(c0, "window", None) is None, "local heads: not handled here"
        assert getattr(c0, "NG", 0) == 0, "two-level heads: not handled here"

    def forward(self, toks, select=None, record=None):
        """Logits (T, V) Q16, the per-layer recall of the selected keys (or None), for toks (T,). select(l, parts)
        -> keep [T, T] bool or None (causal); parts: post-RoPE q, k^ and pre-RoPE q, k (T, D). record: a dict that
        receives each layer's parts."""
        c0, W, e, gn = self.cfg, self.W, self.e, self.g
        T = len(toks)
        c = IH.Cfg(c0.V, c0.D, c0.NL, c0.H, c0.F, c0.KVQ, 1, T, c0.CQ, D0=c0.D0, NG=0)
        D = c.D
        x = IH.embed(W["E"], e["E"], np.asarray(toks))
        recall = []
        for l in range(c.NL):
            hq, ha, _ = RT.inorm(x, gn[f"{l}.ga"], c.D0)
            qkv = IH.lin(hq, ha, W[f"{l}.qkv"], e[f"{l}.qkv"], 20, IH.QKV_MAX)
            tk, tq = IH.ckpt_layer_tables(c0, c0.T, l, self.tabs)
            q = IH.q_quant(IH.rope(qkv[:, :D], c, tq), c, getattr(c0, "qlevels", 0))
            k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, tk), c)
            v = IH.kv_quant(qkv[:, 2 * D:], c)
            parts = {"q": q, "k": k, "q_pre": qkv[:, :D], "k_pre": qkv[:, D:2 * D]}
            if record is not None:
                record.setdefault(l, []).append({n: np.asarray(z, np.float32) for n, z in parts.items()})
            keep = select(l, parts) if select is not None else None
            att, rc = attend_keep(q, k, v, IH.ckpt_lcfg(c0, c, l), keep)
            recall.append(rc)
            O = IH.gate_of(W.get(f"{l}.g"), e.get(f"{l}.g"), hq, ha, att, c.H)
            o8, ao = IH.quant(O)
            xm = IH.clampc(x + IH.lin(o8, ao, W[f"{l}.o"], e[f"{l}.o"], 16, IH.I32MAX), IH.I32MAX)
            mq, ma, _ = RT.inorm(xm, gn[f"{l}.gm"], c.D0)
            p = IH.lin(mq, ma, W[f"{l}.xy"], e[f"{l}.xy"], 16, IH.P_MAX)
            c8, ac, _ = IH.codes(p, c)
            xy, axy = IH.pair(c8, ac, c)
            acc = IH.mm(xy, np.asarray(W[f"{l}.C"]).T)
            a2 = IH.rshr(axy * IH.sqd(c.D0), 14)
            mult = IH.rshr(a2[:, None] * e[f"{l}.C"][None, :], 34)
            x = IH.clampc(xm + IH.clampc(IH.rshr(acc * mult, 22), IH.I32MAX), IH.I32MAX)
        fq, fa, _ = RT.inorm(x, gn["gf"], c.D0)
        from lens import inspector as I
        lg = I.hybrid_head(c0, fq, fa, W.__getitem__, e.__getitem__)["logits"]
        return lg.reshape(T, -1), (None if select is None else np.array(recall))


def attend_keep(q, k, v, lc, keep):
    """IH.attend (probs: the integer scores, iexp, Q15 probabilities; rshr 11; clamp) over the causal keys that keep
    marks (keep None: all of them), one head at a time; and, with keep, each query's recall: the share of the full
    causal softmax (its integer iexp weights) on the kept keys, averaged over the heads [T] float."""
    T, H, DH = lc.T, lc.H, lc.DH
    qh, kh, vh = IH.heads(q, lc)[0], IH.heads(k, lc)[0], IH.heads(v, lc)[0]
    causal = np.tril(np.ones((T, T), bool))
    if keep is not None and keep.ndim == 2:
        keep = np.broadcast_to(keep, (H, T, T))
    m = causal[None] if keep is None else causal[None] & keep
    nb = int(IH.head_bits(lc).reshape(-1)[0])
    out = np.zeros((H, T, DH), I64)
    rec = np.zeros(T)
    for h in range(H):
        S = IH.rshr(IH.mm(qh[h], kh[h].T) * IH.isq(DH), 23)
        if keep is not None:
            Sf = np.where(causal, S, NEG)
            ef = np.where(causal, R.iexp(np.where(causal, S - Sf.max(-1, keepdims=True), 0)), 0)
            rec += (ef * m[h]).sum(-1) / ef.sum(-1)
        mh = m[0] if m.shape[0] == 1 else m[h]
        Sm = np.where(mh, S, NEG)
        ee = np.where(mh, R.iexp(np.where(mh, S - Sm.max(-1, keepdims=True), 0)), 0)
        p = IH.qprobs(ee, ee.sum(-1, keepdims=True), nb)
        out[h] = IH.mm(p, vh[h])
    o = IH.rshr(out[None], nb - 4)
    return IH.clampc(IH.unheads(o, lc), IH.I32MAX), rec / H


# ------------------------------------------------------------------ calibration (the training-free map)

def pca_maps(rec, dim):
    """Each layer's top `dim` principal directions of its keys (post- and pre-RoPE) [D, dim]."""
    maps = {}
    for l, runs in rec.items():
        for name in ("k", "k_pre"):
            X = np.concatenate([r[name] for r in runs]).astype(np.float64)
            X = X - X.mean(0)
            _, _, vt = np.linalg.svd(X, full_matrices=False)
            maps[(l, name)] = vt[:dim].T
    return maps


def selector(arm, a, maps):
    if arm == "full":
        return None
    if arm == "window":
        return lambda l, p: base_keep(len(p["k"]), a.sink, a.window)
    if arm == "window_eq":
        return lambda l, p: base_keep(len(p["k"]), a.sink, a.window + a.top_k)
    if arm == "oracle":
        return lambda l, p: select_oracle(p["q"], p["k"], a)
    if arm.startswith("gblk") or arm == "gwin":
        sc = "cent" if arm == "gblk_cent" else "quest"
        b = argparse.Namespace(**{**vars(a), "nsel": 0 if arm == "gwin" else a.nsel})
        return lambda l, p: select_blocks(p["q"], p["k"], b, a.H, sc)
    pre = arm.endswith("_pre")
    kn, qn = ("k_pre", "q_pre") if pre else ("k", "q")
    cluster = "position" if arm.startswith("block") else "ward"

    def sel(l, p):
        Wm = maps[(l, kn)]
        ik = rownorm(p[kn].astype(np.float64) @ Wm)
        iq = rownorm(p[qn].astype(np.float64) @ Wm)
        return select_lsa(iq, ik, argparse.Namespace(**{**vars(a), "cluster": cluster}))
    return sel


def nll(lg, toks):
    z = lg.astype(np.float64) / 65536.0
    z = z - z.max(-1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    return -lp[np.arange(len(toks) - 1), toks[1:]], lg[:-1].argmax(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--docs", required=True, help="JSON list of {title, text}; the first is the calibration doc")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--T", type=int, default=4096)
    ap.add_argument("--n-docs", type=int, default=3)
    ap.add_argument("--arms", default="full,window,window_eq,block,lsa,lsa_pre,oracle")
    ap.add_argument("--top-k", type=int, default=256)
    ap.add_argument("--top-p", type=int, default=0, help="buckets picked (0: top_k / 4, the paper's ratio)")
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--sink", type=int, default=4)
    ap.add_argument("--pool", type=int, default=4)
    ap.add_argument("--bucket", type=int, default=8)
    ap.add_argument("--cap", type=int, default=16)
    ap.add_argument("--index-dim", type=int, default=64)
    ap.add_argument("--qb", type=int, default=32, help="gblk*: queries per block")
    ap.add_argument("--kb", type=int, default=64, help="gblk*: keys per block")
    ap.add_argument("--nsel", type=int, default=4, help="gblk*: key blocks picked by score")
    ap.add_argument("--from", dest="start", type=int, default=1024)
    ap.add_argument("--out", default=None, help="append one JSON line per (doc, arm)")
    a = ap.parse_args()
    a.top_p = a.top_p or a.top_k // 4
    from tokenizers import Tokenizer
    tokp = a.tokenizer or os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "tokenizer.json")
    tok = Tokenizer.from_file(tokp)
    docs = json.load(open(a.docs))
    ids = [np.array(tok.encode(d["text"]).ids[: a.T]) for d in docs[: a.n_docs + 1]]
    assert all(len(x) == a.T for x in ids), "a document is shorter than T tokens"
    M = Model(a.ckpt)
    a.H = M.cfg.H
    t = time.time()
    rec = {}
    M.forward(ids[0], record=rec)
    maps = pca_maps(rec, a.index_dim)
    print(f"calibration on {docs[0]['title']!r}: {time.time() - t:.0f}s", flush=True)
    full = {}
    for arm in a.arms.split(","):
        for di in range(1, a.n_docs + 1):
            t = time.time()
            lg, rc = M.forward(ids[di], select=selector(arm, a, maps))
            n, top1 = nll(lg, ids[di])
            if arm == "full":
                full[di] = (n, top1)
            s = slice(a.start - 1, None)
            row = {"arm": arm, "doc": docs[di]["title"], "T": a.T, "top_k": a.top_k, "top_p": a.top_p,
                   "window": a.window, "sink": a.sink, "nll": float(n[s].mean()), "secs": round(time.time() - t)}
            if di in full:
                row["dnll"] = float(n[s].mean() - full[di][0][s].mean())
                row["top1_agree"] = float((top1[s] == full[di][1][s]).mean())
            if rc is not None:
                row["recall"] = float(rc[:, a.start:].mean())
                row["recall_by_layer"] = [round(float(x), 4) for x in rc[:, a.start:].mean(1)]
            print(json.dumps(row), flush=True)
            if a.out:
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    sys.exit(main())
