"""Ternary vector search study: data preparation and numpy baselines (docs/ternary_search.md).

    uv run python scripts/trit_search.py embed     # TinyStories sentences -> all-MiniLM-L6-v2 embeddings
    uv run python scripts/trit_search.py recall    # ground truth, recall sweep and baselines
    uv run python scripts/trit_search.py curve     # recall vs shortlist size, 2-bit baselines
    uv run python scripts/trit_search.py bench     # numpy queries/s (1 and 10 threads)
    uv run python scripts/trit_search.py export    # files for examples/trit_search.tern

Everything goes to data/trit_search/ (git-ignored). The embedding model is
sentence-transformers/all-MiniLM-L6-v2 (BERT, 6 layers, 384 dims, mean pooling, unit length),
run here in MLX from the Hugging Face cache (no torch / sentence-transformers needed).
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "trit_search"
MODEL = Path.home() / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots"
K = 10
SHORT = 100


# ---------------------------------------------------------------- embedding (MLX MiniLM)

def model_dir():
    for d in sorted(MODEL.iterdir()):
        if (d / "model.safetensors").exists() and (d / "tokenizer.json").exists():
            return d
    sys.exit(f"all-MiniLM-L6-v2 not found under {MODEL}")


class MiniLM:
    """BertModel forward (post-LN, GELU-erf) + attention-masked mean pooling + L2 normalize."""

    def __init__(self, d):
        import mlx.core as mx
        from tokenizers import Tokenizer

        self.mx = mx
        self.w = mx.load(str(d / "model.safetensors"))
        cfg = json.loads((d / "config.json").read_text())
        self.layers, self.heads, self.eps = cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["layer_norm_eps"]
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(256)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")

    def _ln(self, x, name):
        mx = self.mx
        return mx.fast.layer_norm(x, self.w[name + ".weight"], self.w[name + ".bias"], self.eps)

    def _lin(self, x, name):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def embed(self, sentences):
        mx, w = self.mx, self.w
        enc = self.tok.encode_batch(sentences)
        ids = mx.array(np.array([e.ids for e in enc], dtype=np.int32))
        mask = mx.array(np.array([e.attention_mask for e in enc], dtype=np.float32))
        B, T = ids.shape
        x = w["embeddings.word_embeddings.weight"][ids] + w["embeddings.position_embeddings.weight"][:T] + \
            w["embeddings.token_type_embeddings.weight"][0]
        x = self._ln(x, "embeddings.LayerNorm")
        H = self.heads
        hd = x.shape[-1] // H
        bias = ((1.0 - mask) * -1e9)[:, None, None, :]
        for i in range(self.layers):
            p = f"encoder.layer.{i}."
            q, k, v = (self._lin(x, p + "attention.self." + n).reshape(B, T, H, hd).transpose(0, 2, 1, 3)
                       for n in ("query", "key", "value"))
            a = mx.fast.scaled_dot_product_attention(q, k, v, scale=hd ** -0.5, mask=bias)
            a = a.transpose(0, 2, 1, 3).reshape(B, T, -1)
            x = self._ln(x + self._lin(a, p + "attention.output.dense"), p + "attention.output.LayerNorm")
            h = self._lin(x, p + "intermediate.dense")
            h = 0.5 * h * (1.0 + mx.erf(h / np.sqrt(2.0)))
            x = self._ln(x + self._lin(h, p + "output.dense"), p + "output.LayerNorm")
        e = (x * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
        e = e / mx.linalg.norm(e, axis=1, keepdims=True)
        mx.eval(e)
        return np.array(e, dtype=np.float32)


def sentences_from_tinystories(path, need):
    """Unique sentences (5..40 words) in file order from TinyStories."""
    seen, out = set(), []
    split = re.compile(r"(?<=[.!?])\s+")
    with open(path, encoding="utf-8") as f:
        for line in f:
            for s in split.split(line.strip()):
                s = s.strip()
                if s == "<|endoftext|>" or not 5 <= len(s.split()) <= 40 or s in seen:
                    continue
                seen.add(s)
                out.append(s)
                if len(out) >= need:
                    return out
    return out


def cmd_embed(a):
    OUT.mkdir(parents=True, exist_ok=True)
    m = MiniLM(model_dir())
    # sanity check against the sentence-transformers README for this model:
    # cos = [[1, 0.6660, 0.1046], [0.6660, 1, 0.1411], ...]
    e = m.embed(["The weather is lovely today.", "It's so sunny outside!", "He drove to the stadium."])
    c = e @ e.T
    print(f"sanity: cos(0,1)={c[0, 1]:.4f} (ref 0.6660) cos(0,2)={c[0, 2]:.4f} (ref 0.1046) "
          f"cos(1,2)={c[1, 2]:.4f} (ref 0.1411)")
    assert abs(c[0, 1] - 0.6660) < 2e-3 and abs(c[0, 2] - 0.1046) < 2e-3, "MiniLM port disagrees with reference"
    sents = sentences_from_tinystories(ROOT / "data" / a.source, a.n + a.q)
    if len(sents) < a.n + a.q:
        sys.exit(f"only {len(sents)} unique sentences")
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(sents))
    qi, ci = np.sort(perm[:a.q]), np.sort(perm[a.q:])  # held-out queries: not in the corpus
    sents = np.array(sents, dtype=object)
    order = np.argsort([len(s) for s in sents])  # length-sorted batches: less padding
    emb = np.zeros((len(sents), 384), dtype=np.float32)
    t0 = time.time()
    for b in range(0, len(sents), a.batch):
        idx = order[b:b + a.batch]
        emb[idx] = m.embed(list(sents[idx]))
        if b // a.batch % 50 == 0:
            print(f"  {b + len(idx)}/{len(sents)}  {time.time() - t0:.0f}s", flush=True)
    np.save(OUT / "corpus.npy", emb[ci])
    np.save(OUT / "queries.npy", emb[qi])
    (OUT / "corpus.txt").write_text("\n".join(sents[ci]) + "\n")
    (OUT / "queries.txt").write_text("\n".join(sents[qi]) + "\n")
    print(f"corpus {len(ci)} x 384, queries {len(qi)}, {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- quantizers

def ternarize(x, k, center=None):
    """Per-vector threshold t = k * mean|v| -> codes in {-1, 0, +1} (int8) and the least-squares
    per-vector scale s = <v, c> / |c|^2 (so v ~ s * c)."""
    if center is not None:
        x = x - center
    t = k * np.abs(x).mean(1, keepdims=True)
    c = (x > t).astype(np.int8) - (x < -t).astype(np.int8)
    nz = np.maximum((c != 0).sum(1), 1)
    s = (np.abs(x) * (c != 0)).sum(1) / nz
    return c, s.astype(np.float32)


def int8_codes(x):
    """Symmetric per-vector int8: round(127 v / max|v|), scale max|v| / 127."""
    s = np.abs(x).max(1, keepdims=True) / 127.0
    return np.clip(np.round(x / s), -127, 127).astype(np.int8), s[:, 0].astype(np.float32)


def topk_rows(scores, k):
    """Top-k column indices per row, descending score, ties -> lower index (matches the tern scan)."""
    n = scores.shape[1]
    part = np.argpartition(-scores, min(k + 64, n - 1), axis=1)[:, :min(k + 64, n)]
    out = np.empty((scores.shape[0], k), dtype=np.int64)
    for r in range(scores.shape[0]):
        cand = part[r]
        sc = scores[r, cand]
        # include every column tied with the k-th best (argpartition may cut a tie arbitrarily)
        kth = np.sort(sc)[::-1][k - 1]
        full = np.nonzero(scores[r] >= kth)[0]
        o = np.lexsort((full, -scores[r, full]))[:k]
        out[r] = full[o]
    return out


def recall(found, truth):
    return float(np.mean([len(set(f[:K]) & set(t)) / K for f, t in zip(found, truth)]))


def rerank(short, X, Q):
    """Exact float re-rank of shortlists (rows of candidate ids) -> top-K ids."""
    out = np.empty((len(short), K), dtype=np.int64)
    for r, cand in enumerate(short):
        s = X[cand] @ Q[r]
        out[r] = cand[np.lexsort((cand, -s))[:K]]
    return out


def chunked(score_fn, nq, n, k, chunk=100):
    """Top-k ids for nq queries, scoring `chunk` queries at a time (score_fn(lo, hi) -> (hi-lo, n))."""
    return np.concatenate([topk_rows(score_fn(lo, min(lo + chunk, nq)), k) for lo in range(0, nq, chunk)])


# ---------------------------------------------------------------- evaluation

def load():
    X = np.load(OUT / "corpus.npy")
    Q = np.load(OUT / "queries.npy")
    return X, Q


def truth(X, Q):
    p = OUT / "truth.npy"
    if p.exists():
        return np.load(p)
    t = chunked(lambda lo, hi: Q[lo:hi] @ X.T, len(Q), len(X), K)
    np.save(p, t)
    return t


def timed(fn, reps=3):
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def cmd_recall(a):
    X, Q = load()
    n, d = X.shape
    T = truth(X, Q)
    res = {"n": n, "d": d, "q": len(Q), "load": os.getloadavg()}
    print(f"corpus {n} x {d}, {len(Q)} queries; load average {os.getloadavg()}")
    mean = X.mean(0)

    # --- ternary threshold sweep (exact ternary dot, symmetric: query ternarized the same way)
    sweep = []
    for center in (False, True):
        cen = mean if center else None
        for k in a.ks:
            cx, sx = ternarize(X, k, cen)
            cq, sq = ternarize(Q, k, cen)
            cxf, cqf = cx.astype(np.float32), cq.astype(np.float32)
            raw = chunked(lambda lo, hi: cqf[lo:hi] @ cxf.T, len(Q), n, SHORT)
            # per-vector scale: score = s_x * <c_x, c_q> (s_q is constant per query: no effect on order)
            scl = chunked(lambda lo, hi: (cqf[lo:hi] @ cxf.T) * sx[None, :], len(Q), n, SHORT)
            # asymmetric: ternary corpus (scaled), float query
            asym = chunked(lambda lo, hi: (Q[lo:hi] - (mean if center else 0)) @ cxf.T * sx[None, :], len(Q), n, SHORT)
            row = {"k": k, "center": center, "zeros": float((cx == 0).mean()),
                   "raw": recall(raw, T), "scaled": recall(scl, T), "asym": recall(asym, T),
                   "raw_rr": recall(rerank(raw, X, Q), T), "scaled_rr": recall(rerank(scl, X, Q), T),
                   "raw_cover100": float(np.mean([len(set(r) & set(t)) / K for r, t in zip(raw, T)]))}
            sweep.append(row)
            print(json.dumps(row), flush=True)
    res["sweep"] = sweep

    # --- baselines
    base = {}
    q8, qs8 = int8_codes(Q)
    x8, xs8 = int8_codes(X)
    x8f, q8f = x8.astype(np.float32), q8.astype(np.float32)
    i8 = chunked(lambda lo, hi: (q8f[lo:hi] @ x8f.T) * xs8[None, :], len(Q), n, SHORT)
    base["int8"] = recall(i8, T)
    bx, bq = X > 0, Q > 0
    bxs, bqs = (bx * 2 - 1).astype(np.float32), (bq * 2 - 1).astype(np.float32)
    # hamming = (d - <±1, ±1>) / 2 -> rank by the dot
    bn = chunked(lambda lo, hi: bqs[lo:hi] @ bxs.T, len(Q), n, SHORT)
    base["binary"] = recall(bn, T)
    base["binary_rr"] = recall(rerank(bn, X, Q), T)
    xc = X - mean
    qc = Q - mean
    bnc = chunked(lambda lo, hi: np.sign(qc[lo:hi]) @ np.sign(xc).T, len(Q), n, SHORT)
    base["binary_centered"] = recall(bnc, T)
    base["binary_centered_rr"] = recall(rerank(bnc, X, Q), T)
    # binary with a 1000-candidate shortlist (the usual fix for binary: bigger shortlists)
    bn1k = chunked(lambda lo, hi: bqs[lo:hi] @ bxs.T, len(Q), n, 1000)
    base["binary_rr1000"] = recall(rerank(bn1k, X, Q), T)
    bn1kc = chunked(lambda lo, hi: np.sign(qc[lo:hi]) @ np.sign(xc).T, len(Q), n, 1000)
    base["binary_centered_rr1000"] = recall(rerank(bn1kc, X, Q), T)
    # binary asymmetric: float query against sign codes
    bna = chunked(lambda lo, hi: Q[lo:hi] @ bxs.T, len(Q), n, SHORT)
    base["binary_asym"] = recall(bna, T)
    print(json.dumps(base), flush=True)
    res["base"] = base

    res["load_end"] = os.getloadavg()
    (OUT / "recall.json").write_text(json.dumps(res, indent=1))


def cmd_curve(a):
    """Recall@10 after float re-ranking vs. shortlist size, and equal-memory 2-bit baselines."""
    X, Q = load()
    n, d = X.shape
    T = truth(X, Q)
    mean = X.mean(0)
    Ls = [10, 20, 50, 100, 200, 500, 1000]
    rng = np.random.default_rng(1)
    P = rng.standard_normal((d, 2 * d)).astype(np.float32)  # SimHash: 2 bits per dim = 768 sign bits
    cx, _ = ternarize(X, 0.7)
    cq, _ = ternarize(Q, 0.7)

    def two_bit(x):  # uniform 4-level per-vector quantizer (levels -1.5, -0.5, 0.5, 1.5 times step)
        step = np.abs(x).max(1, keepdims=True) / 2.0
        return (np.clip(np.floor(x / step), -2, 1) + 0.5) * step  # reconstruction: scale matters

    codes = {
        "binary (sign)": (np.sign(X), np.sign(Q)),
        "binary, centered": (np.sign(X - mean), np.sign(Q - mean)),
        "ternary k=0.7": (cx.astype(np.float32), cq.astype(np.float32)),
        "SimHash 768 bits": (np.sign(X @ P), np.sign(Q @ P)),
        "2-bit scalar (4 levels)": (two_bit(X).astype(np.float32), two_bit(Q).astype(np.float32)),
    }
    res = {"L": Ls}
    for name, (cxx, cqq) in codes.items():
        short = chunked(lambda lo, hi: cqq[lo:hi] @ cxx.T, len(Q), n, max(Ls))
        row = {"raw": recall(short, T)}
        for L in Ls:
            row[L] = recall(rerank(short[:, :L], X, Q), T)
        res[name] = row
        print(name, json.dumps(row), flush=True)
    (OUT / "curve.json").write_text(json.dumps(res, indent=1))


def cmd_bench(a):
    """Queries/s of the numpy baselines. Accelerate's thread count is fixed at process start, so
    each thread setting runs in a child process with VECLIB_MAXIMUM_THREADS set."""
    if a.child:
        return bench_child(a)
    import subprocess
    rows = {}
    for th in a.threads:
        env = dict(os.environ, VECLIB_MAXIMUM_THREADS=str(th))
        out = subprocess.run([sys.executable, __file__, "bench", "--child", "--tq", str(a.tq)], env=env,
                             capture_output=True, text=True, check=True).stdout
        print(f"threads {th}:\n{out}", end="", flush=True)
        rows[th] = json.loads(out.strip().splitlines()[-1])
    (OUT / "bench_numpy.json").write_text(json.dumps(rows, indent=1))


def bench_child(a):
    X, Q = load()
    n, d = X.shape
    nq = a.tq
    Xt = np.ascontiguousarray(X.T)
    q8, _ = int8_codes(Q)
    x8, xs8 = int8_codes(X)
    x8t = np.ascontiguousarray(x8.astype(np.float32).T)
    q8f = q8.astype(np.float32)
    pb64 = np.packbits(X > 0, axis=1).view(np.uint64)   # n x d/64 words
    pbq64 = np.packbits(Q > 0, axis=1).view(np.uint64)
    cx, _ = ternarize(X, 0.7)
    cq, _ = ternarize(Q, 0.7)
    tp, tn = np.packbits(cx > 0, axis=1).view(np.uint64), np.packbits(cx < 0, axis=1).view(np.uint64)
    qp, qn = np.packbits(cq > 0, axis=1).view(np.uint64), np.packbits(cq < 0, axis=1).view(np.uint64)

    def float_one():
        for i in range(nq):
            s = Xt.T @ Q[i]
            np.argpartition(-s, K)[:K]

    def float_batch():
        s = Q[:nq] @ Xt
        np.argpartition(-s, K, axis=1)[:, :K]

    def int8_one():  # numpy has no int8 GEMV: the int8 codes are scored in float32
        for i in range(nq):
            s = (x8t.T @ q8f[i]) * xs8
            np.argpartition(-s, K)[:K]

    def bin_one():
        for i in range(nq):
            h = np.bitwise_count(pb64 ^ pbq64[i]).sum(1, dtype=np.int32)
            np.argpartition(h, K)[:K]

    def tern_one():  # the same 4-popcount formula as tvec_dot, in numpy
        for i in range(nq):
            same = np.bitwise_count((tp & qp[i]) | (tn & qn[i])).sum(1, dtype=np.int32)
            opp = np.bitwise_count((tp & qn[i]) | (tn & qp[i])).sum(1, dtype=np.int32)
            np.argpartition(opp - same, K)[:K]

    out = {}
    for name, fn in (("float32 matvec", float_one), ("float32 batched matmul", float_batch),
                     ("int8 codes, f32 matvec", int8_one), ("binary hamming", bin_one),
                     ("ternary popcount (numpy)", tern_one)):
        fn()  # warm up
        t = timed(fn)
        out[name] = nq / t
        print(f"  {name:28s} {nq / t:9.0f} q/s  (load {os.getloadavg()[0]:.1f})", flush=True)
    out["load"] = os.getloadavg()
    print(json.dumps(out))


# ---------------------------------------------------------------- export for tern

def cmd_export(a):
    X, Q = load()
    export(X, Q, truth(X, Q), OUT, a.k, a.center)


def export(X, Q, T, out, k, center=False):
    """Files for examples/trit_search.tern in directory `out`: corpus / query trit codes as
    40-trit ints (tvec_of chunks), int8 codes and fixed-point scales, the float top-K ids `T` and
    the ids the tern program must find (expect_TAG.npy). Returns the recalls."""
    n, d = X.shape
    cen = X.mean(0) if center else None
    cx, _ = ternarize(X, k, cen)
    cq, _ = ternarize(Q, k, cen)
    x8, xs8 = int8_codes(X)
    q8, _ = int8_codes(Q)
    xs = np.round(xs8.astype(np.float64) * 2 ** 24).astype(np.int64)  # fixed-point scales

    def pack(c):  # rows of d trits -> rows of ceil(d / 40) balanced-ternary ints, trit i weighs 3^(i % 40)
        w = (d + 39) // 40
        p = np.zeros((c.shape[0], w * 40), dtype=np.int64)
        p[:, :d] = c
        p = p.reshape(c.shape[0], w, 40)
        return (p * (3 ** np.arange(40, dtype=object)).astype(object)).sum(2).astype(np.int64)

    tag = f"k{k:g}{'c' if center else ''}"
    np.save(out / f"cx_{tag}.npy", pack(cx).reshape(-1))
    np.save(out / f"cq_{tag}.npy", pack(cq).reshape(-1))
    np.save(out / "x8.npy", x8.astype(np.int64).reshape(-1))
    np.save(out / "q8.npy", q8.astype(np.int64).reshape(-1))
    np.save(out / "xs8.npy", xs)
    np.save(out / "truth_flat.npy", T.reshape(-1).astype(np.int64))
    np.save(out / f"cx2d_{tag}.npy", cx)  # N x d int8 -1/0/+1: load_trits
    # expected ids, same tie rules as the tern program: ternary top-K (ties: lower id), shortlist
    # re-ranked with int8 (ties: earlier in the shortlist); symmetric (ternary query) and
    # asymmetric (int8 query)
    cxf, cqf, q8f = cx.astype(np.float32), cq.astype(np.float32), q8.astype(np.float32)
    sym = chunked(lambda lo, hi: cqf[lo:hi] @ cxf.T, len(Q), n, SHORT)
    asym = chunked(lambda lo, hi: q8f[lo:hi] @ cxf.T, len(Q), n, SHORT)

    def rr8(short):
        rr = np.empty((len(Q), K), dtype=np.int64)
        for r, cand in enumerate(short):
            s = (x8[cand].astype(np.int64) @ q8[r].astype(np.int64)) * xs[cand]
            rr[r] = cand[np.argsort(-s, kind="stable")[:K]]
        return rr

    srr, arr = rr8(sym), rr8(asym)
    np.save(out / f"expect_{tag}.npy",
            np.concatenate([sym[:, :K], srr, asym[:, :K], arr], 1).reshape(-1).astype(np.int64))
    res = {"tag": tag, "zeros": float((cx == 0).mean()), "sym": recall(sym, T), "sym_int8_rerank": recall(srr, T),
           "asym": recall(asym, T), "asym_int8_rerank": recall(arr, T)}
    print(f"exported {tag} to {out}: corpus {n} x {d}; {res}")
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--n", type=int, default=100_000)
    e.add_argument("--q", type=int, default=1000)
    e.add_argument("--batch", type=int, default=256)
    e.add_argument("--source", default="TinyStoriesV2-GPT4-train.txt")
    v = sub.add_parser("recall")
    v.add_argument("--ks", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.85, 1.0])
    sub.add_parser("curve")
    b = sub.add_parser("bench")
    b.add_argument("--threads", type=int, nargs="+", default=[1, 10])
    b.add_argument("--tq", type=int, default=200, help="queries timed")
    b.add_argument("--child", action="store_true")
    x = sub.add_parser("export")
    x.add_argument("--k", type=float, default=0.7)
    x.add_argument("--center", action="store_true")
    a = ap.parse_args()
    {"embed": cmd_embed, "recall": cmd_recall, "bench": cmd_bench, "curve": cmd_curve, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()
