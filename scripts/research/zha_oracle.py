"""Step 1 of applying ZHA (Lufkin et al. 2026, "Subquadratic Attention with a Hierarchical Tree-Structured Indexer",
arXiv 2610.42112) to the integer hybrid: how sparse are the global heads' attentions, and what does attending only to
an oracle top-p set of key chunks cost? No router is trained here; the selection uses the true attention.

Per window (the first T + 1 tokens of a held-out document of > T tokens, data/next-pile/valid_<src>.bin, else
next-small's):

1. dense: the checkpoint's exact forward (ctx256k.LongModel: Trainer.forward's integers, the window.npy layout, its
   two-trit q, its YaRN tables), loss per position. On every global head, at sampled query rows (every STRIDE-th),
   the exact probabilities a_j = e_j / Ss (unrounded) give:
   - the key-level top-p set size (the smallest set of keys with mass >= p; the paper's Fig. 1),
   - the mass on key 0 (the sink) and on the query's own incomplete chunk,
   - the chunk-level top-p count: complete chunks of C keys before the query's chunk (key 0 left out), their masses
     normalized among themselves, the fewest that reach p (ZHA's leaf selection with a perfect router).
2. oracle(C, p): the same forward with each global head attending only to key 0, its own incomplete chunk, and the
   top-p complete chunks by true mass; the softmax is taken over that set with the same integer ops (iexp, Q15,
   rshr(p v^, 11)) as dense attention, which is what a ZHA attention over the selected leaves computes. The local
   heads are unchanged. Loss per position and the fraction of keys the global heads attend.
3. u0 / u0:P: layer 0's global heads attend uniformly to every visible key (p = (2^15 + n/2) // n, the same integer
   ops with every e_j equal; a running mean, O(1) per decoded token), with the other global heads dense / oracle at P.

    uv run python scripts/research/zha_oracle.py CKPT T [n=4] [src=gutenberg] [C=64] [ps=0.8,0.9,0.95,0.99,u0,u0:0.5]
        [threads=4] [stride=16] [out=FILE]

Writes runs/zha/<ckpt-run>_T<T>_C<C>.json. The p = 1 selection equals dense attention bit for bit (checked first).
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ctx256k as CX  # noqa: E402
import localwindow as LW  # noqa: E402
from tern import intref_hybrid as IH  # noqa: E402

I64 = np.int64
NEG = np.iinfo(I64).min // 4
PS_KEY = (0.5, 0.8, 0.9, 0.95, 0.99)


def topp_count(mass, p):
    """Rows of mass (n, m) >= 0, each summing to 1 (or 0): the fewest entries whose sum reaches p."""
    s = -np.sort(-mass, axis=-1)
    c = np.cumsum(s, axis=-1)
    return np.minimum((c < p - 1e-12).sum(-1) + 1, mass.shape[-1])


def chunk_select(e, i, C, p):
    """The oracle key mask (rows, keys 0..K-1) for query positions i (rows,): key 0, the query's own incomplete chunk,
    and the top-p complete chunks before it by true mass (key 0 left out of chunk 0). p >= 1: every complete chunk."""
    n, K = e.shape
    nch = (K + C - 1) // C
    ef = np.zeros((n, nch * C))
    ef[:, :K] = e
    ef[:, 0] = 0.0
    cm = ef.reshape(n, nch, C).sum(-1)
    cur = i // C                                          # the query's chunk; complete chunks are < cur
    comp = np.arange(nch)[None, :] < cur[:, None]
    cm = np.where(comp, cm, 0.0)
    tot = cm.sum(-1, keepdims=True)
    if p >= 1:
        sel = comp
    else:
        frac = np.divide(cm, tot, out=np.zeros_like(cm), where=tot > 0)
        order = np.argsort(-frac, axis=-1, kind="stable")
        cs = np.cumsum(np.take_along_axis(frac, order, -1), -1)
        m = (cs < p - 1e-12).sum(-1) + 1                  # the fewest reaching p
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(nch)[None, :].repeat(n, 0), -1)
        sel = comp & (rank < m[:, None])
    j = np.arange(K)[None, :]
    keep = np.repeat(sel, C, axis=1)[:, :K]
    keep |= (j == 0) | ((j >= (cur * C)[:, None]) & (j <= i[:, None]))
    return keep


class ZModel(CX.LongModel):
    def __init__(self, ck, threads, C, stride):
        super().__init__(ck, None, threads)
        self.C, self.stride = C, stride
        self.mode = None                                  # None: dense (+ statistics); p: the oracle at p
        self.rows_stats = []                              # dense: per sampled (layer, head, row) record
        self.attended = []                                # oracle: (row, kept keys, keys) per global head row

    def attend(self, q, k, v, c, hw, sinks, layer):
        T, H, DH = c.T, c.H, c.DH
        isq = IH.isq(DH)
        bq = CX.BQ
        out = np.empty((T, c.D), np.int32)
        C, p, u0 = self.C, self.mode, False
        if isinstance(p, str):                            # "u0" / "u0:P": layer 0's global heads uniform (+ oracle P)
            u0, p = True, (float(p[3:]) if ":" in p else None)

        def head(h):
            w = int(hw[h])
            sl = slice(h * DH, (h + 1) * DH)
            qh, kh, vh = q[:, sl].astype(I64), k[:, sl].astype(I64), v[:, sl].astype(np.float64)
            acc = np.empty((T, DH), I64)
            rec, att = [], np.zeros((T, 2), I64)
            for i0 in range(0, T, bq):
                i1 = min(T, i0 + bq)
                j0 = 0 if w == 0 else max(0, i0 - w + 1)
                keys = np.arange(j0, i1)
                if w and sinks and j0 > 0:
                    keys = np.concatenate([np.arange(min(sinks, j0)), keys])
                ii = np.arange(i0, i1)
                i, j = ii[:, None], keys[None, :]
                mask = j <= i
                if w:
                    mask &= (i - j < w) | (j < sinks)
                S = IH.rshr(IH.mm(qh[i0:i1], kh[keys].T) * isq, 23)
                Sm = np.where(mask, S, NEG)
                e = np.where(mask, LW.iexp(np.where(mask, Sm - Sm.max(-1, keepdims=True), 0)), 0)
                if w == 0 and layer == 0 and u0:          # uniform over the visible keys (layer 0's global heads)
                    e = mask.astype(I64)
                elif w == 0 and p is not None:            # the oracle: the same ops over the selected keys
                    mask = mask & chunk_select(e.astype(np.float64), ii, C, p)
                    att[i0:i1, 0] = mask.sum(-1)
                    att[i0:i1, 1] = ii + 1
                    Sm = np.where(mask, S, NEG)
                    e = np.where(mask, LW.iexp(np.where(mask, Sm - Sm.max(-1, keepdims=True), 0)), 0)
                del S, Sm
                Ss = e.sum(-1, keepdims=True)
                pr = ((e << 15) + (Ss >> 1)) // Ss
                acc[i0:i1] = np.matmul(pr.astype(np.float64), vh[keys]).astype(I64)
                if w == 0 and self.mode is None:
                    rs = np.nonzero((ii % self.stride == self.stride - 1) & (ii >= 2 * C))[0]
                    if len(rs):
                        a = e[rs].astype(np.float64) / Ss[rs].astype(np.float64)
                        pos = ii[rs]
                        cur = (pos // C) * C
                        own = np.where((j >= cur[:, None]) & (j <= pos[:, None]), a, 0).sum(-1)
                        kc = np.stack([topp_count(a, pp) for pp in PS_KEY], -1)
                        nch = (a.shape[1] + C - 1) // C
                        af = np.zeros((len(rs), nch * C))
                        af[:, :a.shape[1]] = a
                        af[:, 0] = 0.0
                        cm = af.reshape(len(rs), nch, C).sum(-1)
                        cm = np.where(np.arange(nch)[None, :] < (pos // C)[:, None], cm, 0.0)
                        tot = cm.sum(-1, keepdims=True)
                        cm = cm / np.maximum(tot, 1e-300)
                        cc = np.stack([topp_count(cm, pp) for pp in PS_KEY], -1)
                        for r in range(len(rs)):
                            rec.append((layer, h, int(pos[r]), float(a[r, 0]), float(own[r]),
                                        *map(int, kc[r]), *map(int, cc[r]), int(pos[r] // C)))
            out[:, sl] = IH.clampc(IH.rshr(acc, 11), IH.I32MAX)
            return rec, (att if (w == 0 and p is not None and not (u0 and layer == 0)) else None)

        for rec, att in self.pool.map(head, range(H)):
            self.rows_stats += rec
            if att is not None:
                self.attended.append(att)
        return out


def windows(T, n, src):
    from ternary.paths import DATA
    path = next((p for p in (DATA / f"next-pile/valid_{src}.bin", DATA / f"next-small/valid_{src}.bin",
                             DATA / f"hf/next-small/valid_{src}.bin") if p.exists()))
    a, st, L = LW.docs_of(path, T)
    order = np.random.default_rng(0).permutation(len(st))[:n]
    return [(int(st[o]), a[st[o]:st[o] + T + 1].astype(I64)) for o in order]


def buckets(T):
    b = [0, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    return [(x, min(y, T)) for x, y in zip(b, b[1:]) if x < T]


def main():
    from ternary.paths import RUNS
    ck, T = sys.argv[1], int(sys.argv[2])
    o = dict(a.split("=", 1) for a in sys.argv[3:])
    n, C, stride = int(o.get("n", 4)), int(o.get("C", 64)), int(o.get("stride", 16))
    ps = [x if x.startswith("u0") else float(x) for x in o.get("ps", "0.8,0.9,0.95,0.99").split(",")]
    out = Path(o.get("out", RUNS / "zha" / f"{Path(ck).parent.name}_T{T}_C{C}.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    m = ZModel(ck, int(o.get("threads", 4)), C, stride)
    wins = windows(T, n, o.get("src", "gutenberg"))
    print(f"{ck}: T {T}, C {C}, {int((m.win[0] == 0).sum())} global heads, {len(wins)} windows, tables {m.yarn}",
          flush=True)

    # the p = 1 selection is dense attention, bit for bit (a short prefix of the first window)
    tok = wins[0][1][:3 * C + 17]
    m.mode = None
    xd = m.final(tok[:-1])
    m.mode = 1.0
    xo = m.final(tok[:-1])
    assert np.array_equal(xd, xo), "p = 1 oracle != dense"
    m.rows_stats, m.attended = [], []
    print("check: oracle at p = 1 == dense, bit for bit", flush=True)

    B = buckets(T)
    res = {"ckpt": ck, "T": T, "C": C, "stride": stride, "windows": [w[0] for w in wins], "loss": {}, "keys": {}}
    for mode in [None] + ps:
        name = "dense" if mode is None else (mode if isinstance(mode, str) else f"p{mode}")
        m.mode, m.attended = mode, []
        nll = np.zeros(T)
        t0 = time.time()
        for _, w in wins:
            x = m.final(w[:-1])
            nll += m.nll_of(x, w[1:]) / 65536.0
        nll /= len(wins)
        res["loss"][name] = {f"{a}-{b}": round(float(nll[a:b].mean()), 4) for a, b in B}
        res["loss"][name]["all"] = round(float(nll.mean()), 4)
        line = f"{name:7s} loss " + " ".join(f"{k}: {v:.4f}" for k, v in res["loss"][name].items())
        if m.attended:
            att = np.concatenate(m.attended)                  # (rows over heads, layers, windows; 2)
            kb = {}
            for a, b in B:
                s = att[(att[:, 1] > a) & (att[:, 1] <= b)]
                kb[f"{a}-{b}"] = round(float((s[:, 0] / s[:, 1]).mean()), 4)
            last = att[att[:, 1] > T - 256]
            kb["last256_keys"] = round(float(last[:, 0].mean()), 1)
            res["keys"][name] = kb
            line += f" | keys attended (global heads) {kb}"
        print(line + f" ({time.time() - t0:.0f}s)", flush=True)
        if mode is None:
            rs = np.array(m.rows_stats, dtype=np.float64)
            cols = ["layer", "head", "pos", "sink", "own"] + [f"key_p{p}" for p in PS_KEY] + \
                [f"chunk_p{p}" for p in PS_KEY] + ["nchunks"]
            res["dense_rows"] = {"cols": cols, "n": len(rs)}
            sp = {}
            for a, b in B:
                s = rs[(rs[:, 2] >= a) & (rs[:, 2] < b)]
                if len(s):
                    d = {"rows": len(s), "pos_mean": round(float(s[:, 2].mean()), 1),
                         "sink": round(float(s[:, 3].mean()), 4), "own_chunk": round(float(s[:, 4].mean()), 4)}
                    for k, p in enumerate(PS_KEY):
                        d[f"key_p{p}"] = round(float(np.median(s[:, 5 + k])), 1)
                        d[f"chunk_p{p}_frac"] = round(float((s[:, 10 + k] / s[:, 15]).mean()), 4)
                    sp[f"{a}-{b}"] = d
            res["sparsity"] = sp
            # per head: chunk-level p = 0.9 fraction at the last bucket (which heads are sparse)
            a, b = B[-1]
            s = rs[(rs[:, 2] >= a) & (rs[:, 2] < b)]
            ph = {}
            for (l, h) in sorted({(int(r[0]), int(r[1])) for r in s}):
                t = s[(s[:, 0] == l) & (s[:, 1] == h)]
                ph[f"{l}.{h}"] = {"sink": round(float(t[:, 3].mean()), 3),
                                  "key_p0.9": round(float(np.median(t[:, 7])), 1),
                                  "chunk_p0.9_frac": round(float((t[:, 12] / t[:, 15]).mean()), 3)}
            res["per_head_last_bucket"] = ph
            print("sparsity:", json.dumps(sp), flush=True)
            np.save(out.with_name(out.stem + "_rows.npy"), rs)
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
