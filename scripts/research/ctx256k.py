"""An integer hybrid checkpoint at contexts up to 262144 tokens, CPU, no training: loss by position, retrieval of
planted facts, and what the integer softmax's Q15 probabilities lose at that length.

One window per depth (default 10 / 50 / 90 %): the first T tokens of a long book (data/lfm3_books/shard0.parquet,
python -m lfm3.prep_data; the checkpoint's tokenizer) with a pass key at that depth in the long-context training's
recall format (build), asked at the end and answered teacher-forced. Per window: log p of the answer " K." and whether
the full two-level head's greedy argmax (H2.greedy) gives every token of it; loss by position bucket over the book's
tokens (the key and the question masked), averaged over the windows. The rounding:
on the global heads' last 1024 query rows of every layer, a row's probability mass sum_j p_j against 2^15, the exact
mass of the keys whose p rounds to 0, and the relative error of the attention output O against the unrounded
sum_j e_j v_j / sum_j e_j.

The forward is scripts/research/localwindow.py's lean forward (Trainer.forward's integers; checked there) with the
checkpoint's local / global layout (window.npy), its two-trit queries and its YaRN tables (or yarn=L), run by row
chunks and one attention head per thread (BLAS single-threaded) to use the cores. The trainer's T <= 8192 bound
(T_MAX) is the training backward's; the forward's integers hold at 2^18 (docs/integer_hybrid.md's bounds: Ss <=
2^48, the row mass <= 2^15 + T / 2, O <= 2^38), so the cfg's T is set past it. The probabilities' product with v^ is
in float64, exact because every partial sum is <= (2^15 + T / 2) max|v^| < 2^53 (asserted).

    uv run python scripts/research/ctx256k.py CKPT T [yarn=L] [depths=10,50,90] [book=ID] [threads=4] [out=FILE]
        T: window length (e.g. 2048 ... 262144); yarn: the RoPE tables' target length over the checkpoint's base (default:
        the checkpoint's own rope.npy); writes runs/ctx256k/<ckpt>_T<T>_<tables>.json
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import localwindow as LW  # noqa: E402
from tern import intref_hybrid as IH  # noqa: E402
from tern import intref_head2 as H2  # noqa: E402
from tern import intref_train as RT  # noqa: E402

I64 = np.int64
BQ = 256                 # query rows per attention block
RC = 2048                # rows per chunk of the per-row parts
STAT_ROWS = 1024         # the rounding statistics: the last this many query rows
BUCKETS = (0, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)


def rss_gb():
    """This process's resident set (Linux /proc; elsewhere localwindow's peak)."""
    try:
        return int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
    except OSError:
        return LW.rss_gb()


class LongModel(LW.Model):
    def __init__(self, ck, yarn=None, threads=4):
        super().__init__(ck, yarn)
        self.drop()
        self.pool = ThreadPoolExecutor(threads)
        w = np.load(Path(ck).parent / "window.npy")
        self.win = IH.window_split(w, self.cfg.NL, self.cfg.H)
        self.stats = {}

    def c(self, T):
        f = self.cfg
        c = IH.Cfg(f.V, f.D, f.NL, f.H, f.F, f.KVQ, 1, min(T, IH.T_MAX), f.CQ, f.DI, f.D0, f.NG)
        c.T = T                  # (past T_MAX: forward only, the bounds above)
        return c

    def rows(self, fn, T):
        """fn(r0, r1) over row chunks, in the pool, in order."""
        return list(self.pool.map(lambda r0: fn(r0, min(T, r0 + RC)), range(0, T, RC)))

    def final(self, tok, win=None, stats=None):
        T = len(tok)
        c = self.c(T)
        D = c.D
        tk, tq = self.table(T)
        E8 = self.W8["E"]
        x = IH.clampc(IH.rshr(E8[tok].astype(I64) * self.e["E"][tok][:, None], 16), IH.I32MAX)
        if c.DI:
            x = IH.lin(np.zeros((T, c.DI), I64), np.zeros(T, I64), self.W8["proj"], self.e["proj"], 16, IH.I32MAX,
                       res=x)
        hw_all, sinks = self.win
        L0, t00 = self.yarn          # the global heads' own tables (rope_glob.npy), the output gates (cfg GATE)
        gt = IH.glob_tables(T, c.DH, t00, L0, getattr(self.cfg, "ropeint", 1),
                            getattr(self.cfg, "rope_glob", IH.ROPE_GLOB_DEFAULT))
        for l in range(c.NL):
            q = np.empty((T, D), np.int32)
            k = np.empty((T, D), np.int32)
            v = np.empty((T, D), np.int32)
            gated = f"{l}.g" in self.W8
            gz = np.empty((T, c.H), np.int64) if gated else None
            gm = IH.glob_heads(self.win, l, c.H)
            lk = tk if gt is None else IH.layer_table(tk, gt[0], gm)
            lq = tq if gt is None else IH.layer_table(tq, gt[1], gm)

            def qkv_part(r0, r1):
                cc = self.c(r1 - r0)
                hq, ha, _ = RT.inorm(x[r0:r1], self.g[f"{l}.ga"], c.D0)
                z = IH.lin(hq, ha, self.W8[f"{l}.qkv"], self.e[f"{l}.qkv"], 20, IH.QKV_MAX)
                if gated:
                    gz[r0:r1] = IH.lin(hq, ha, self.W8[f"{l}.g"], self.e[f"{l}.g"], 16, IH.Z_MAX)
                q[r0:r1] = IH.q_quant(IH.rope(z[:, :D], cc, lq[r0:r1]), cc, self.qlevels)
                k[r0:r1] = IH.kv_quant(IH.rope(z[:, D:2 * D], cc, lk[r0:r1]), cc)
                v[r0:r1] = IH.kv_quant(z[:, 2 * D:], cc)
            self.rows(qkv_part, T)
            O = self.attend(q, k, v, c, hw_all[l], sinks, l)
            del q, k, v

            def ffn_part(r0, r1):
                Or = O[r0:r1].astype(I64)
                if gated:
                    Or = IH.gate_apply(Or, IH.gate_mul(gz[r0:r1]), c.H)
                o8, ao = IH.quant(Or)
                xm = IH.lin(o8, ao, self.W8[f"{l}.o"], self.e[f"{l}.o"], 16, IH.I32MAX, res=x[r0:r1])
                mq, ma, _ = RT.inorm(xm, self.g[f"{l}.gm"], c.D0)
                pp = IH.lin(mq, ma, self.W8[f"{l}.xy"], self.e[f"{l}.xy"], 16, IH.P_MAX)
                c8, ac, _ = IH.codes(pp, c)
                xy, axy = IH.pair(c8, ac, c)
                return IH.cube(xy, axy, self.W8[f"{l}.C"], self.e[f"{l}.C"], xm, c)
            x = np.concatenate(self.rows(ffn_part, T))
            del O
            print(f"    layer {l} ({time.time() - T0:.0f}s, RSS {rss_gb():.1f} GB)", flush=True)
        return x

    def attend(self, q, k, v, c, hw, sinks, layer):
        """LW.attend's integers, one head per task; the rounding statistics on the global heads' last rows."""
        T, H, DH = c.T, c.H, c.DH
        isq = IH.isq(DH)
        bq = BQ if T <= 65536 else BQ // 2
        out = np.empty((T, c.D), np.int32)

        def head(h):
            w = int(hw[h])
            sl = slice(h * DH, (h + 1) * DH)
            qh, kh, vh = q[:, sl].astype(I64), k[:, sl].astype(I64), v[:, sl].astype(np.float64)
            vmax = float(np.abs(vh).max())
            acc = np.empty((T, DH), I64)
            st = np.zeros(5)
            for i0 in range(0, T, bq):
                i1 = min(T, i0 + bq)
                j0 = 0 if w == 0 else max(0, i0 - w + 1)
                keys = np.arange(j0, i1)
                if w and sinks and j0 > 0:
                    keys = np.concatenate([np.arange(min(sinks, j0)), keys])
                i = np.arange(i0, i1)[:, None]
                j = keys[None, :]
                mask = j <= i
                if w:
                    mask &= (i - j < w) | (j < sinks)
                S = IH.rshr(IH.mm(qh[i0:i1], kh[keys].T) * isq, 23)
                S = np.where(mask, S, np.iinfo(I64).min // 4)
                e = np.where(mask, LW.iexp(np.where(mask, S - S.max(-1, keepdims=True), 0)), 0)
                del S
                Ss = e.sum(-1, keepdims=True)
                pr = ((e << 15) + (Ss >> 1)) // Ss
                assert (32768 + len(keys) / 2) * vmax < 2.0 ** 53
                acc[i0:i1] = np.matmul(pr.astype(np.float64), vh[keys]).astype(I64)
                if w == 0 and i1 > T - STAT_ROWS:
                    r = slice(max(0, T - STAT_ROWS - i0), i1 - i0)
                    pe, ee, Se = pr[r], e[r].astype(np.float64), Ss[r].astype(np.float64)
                    exact = (ee @ vh[keys]) / Se * 32768.0
                    got = acc[i0:i1][r].astype(np.float64)
                    st += [len(pe), np.abs(pe.sum(-1) - 32768).sum() / 32768.0,
                           ((ee * (pe == 0)).sum(-1) / Se[:, 0]).sum(),
                           (np.linalg.norm(got - exact, axis=-1)
                            / np.maximum(np.linalg.norm(exact, axis=-1), 1e-9)).sum(),
                           ((pe > 0).sum(-1) / mask[r].sum(-1)).sum()]
            out[:, sl] = IH.clampc(IH.rshr(acc, 11), IH.I32MAX)
            if st[0]:
                self.stats[f"{layer}.{h}"] = {"rows": int(st[0]), "mass_err": st[1] / st[0],
                                              "rounded_to_0_mass": st[2] / st[0], "out_rel_err": st[3] / st[0],
                                              "keys_nonzero_frac": st[4] / st[0]}
        list(self.pool.map(head, range(H)))
        return out

    def nll_of(self, x, tgt):
        """-log p (Q16) of tgt after the final residual x: Model.nll's head part."""
        out = []
        for r0 in range(0, len(tgt), 1024):
            fq, fa, _ = RT.inorm(x[r0:r0 + 1024], self.g["gf"], self.cfg.D0)
            t = np.asarray(tgt[r0:r0 + 1024], I64)
            gl = H2.group_logits(fq, fa, self.W8["grp"], self.e["grp"])
            lg, _ = self.gathered(fq, fa, t)
            out.append(H2.loss2g(lg, gl, t, self.groups)[0])
        return np.concatenate(out)

    def head_rows(self, x, rows):
        """(gl, scores(row, g)) of the two-level head at the given rows of the final residual x."""
        fq, fa, _ = RT.inorm(x[rows], self.g["gf"], self.cfg.D0)
        gl = H2.group_logits(fq, fa, self.W8["grp"], self.e["grp"])
        eE = self.e["E"]

        def scores(r, g):
            mem = self.members[g]
            acc = IH.mm(fq[r:r + 1], self.W8["E"][mem].astype(I64).T)
            mult = LW.R.rshr(fa[r:r + 1][:, None] * eE[mem][None, :], 24)
            return IH.clampc(LW.R.rshr(acc * mult, 16), IH.I32MAX)[0]
        return gl, scores


def book_tokens(tok, book_id, n):
    import pyarrow.parquet as pq
    from phase0.mix_data import clean_gutenberg
    from ternary.paths import DATA
    t = pq.read_table(DATA / "lfm3_books/shard0.parquet", columns=["id", "text"])
    ids = t.column("id").to_pylist()
    text = clean_gutenberg(t.column("text")[ids.index(book_id)].as_py())
    out = []
    for i in range(0, len(text), 200_000):              # (encode in pieces: whole-book encoding is slow)
        cut = text.rfind("\n", i, i + 200_000) + 1 if i + 200_000 < len(text) else len(text)
        out += tok.encode(text[i:cut]).ids
        if len(out) >= n:
            break
    return out[:n]


def build(tok, book, T, depth, seed=0):
    """The window (T + 1 tokens): book text with a pass key at `depth` % in the format of the long-context training's
    recall documents (examples/next_synth/recall_tasks.tern passkey: "The pass key is K. Remember it. K is the pass
    key." at a sentence boundary, asked at the end "\n\nWhat is the pass key? The pass key is" -> " K."), its loss
    mask (the book's tokens) and the answer (target positions, ids, distance back to the key)."""
    rng = np.random.default_rng(seed + depth)
    enc = lambda s: tok.encode(s).ids       # noqa: E731
    key = str(rng.integers(1000000, 10000000))
    needle = enc(f" The pass key is {key}. Remember it. {key} is the pass key.")
    q, ans = enc("\n\nWhat is the pass key? The pass key is"), enc(f" {key}.")
    nb = T + 1 - len(needle) - len(q) - len(ans)
    cut = int(depth / 100 * nb)
    dot = enc(".")[0]
    while cut < nb - 1 and book[cut - 1] != dot:      # (after the next sentence's period)
        cut += 1
    seq = list(book[:cut]) + needle + list(book[cut:nb]) + q + ans
    kind = [1] * cut + [0] * len(needle) + [1] * (nb - cut) + [0] * (len(q) + len(ans))
    assert len(seq) == T + 1, (len(seq), T + 1)
    pos = list(range(T + 1 - len(ans), T + 1))
    return np.asarray(seq, I64), np.asarray(kind[1:], bool), {"key": key, "depth": depth, "distance": T - cut,
                                                               "pos": pos, "ids": ans}


T0 = time.time()


def main():
    from tokenizers import Tokenizer
    from ternary.paths import RUNS
    ck, T = sys.argv[1], int(sys.argv[2])
    opts = dict(a.split("=", 1) for a in sys.argv[3:])
    yarn = int(opts["yarn"]) if "yarn" in opts else None
    m = LongModel(ck, yarn, int(opts.get("threads", 4)))
    tok = Tokenizer.from_file(str(Path(ck).parent / "tokenizer.json"))
    book = book_tokens(tok, opts.get("book", "45368-0"), T + 1)
    assert len(book) > T - 200, f"book has {len(book)} tokens < T"
    print(f"{ck}: T {T}, tables yarn {m.yarn}, layout: {int((m.win[0] == 0).sum())} global heads, sinks {m.win[1]}",
          flush=True)
    buckets, keys = {}, []
    for depth in [int(d) for d in opts.get("depths", "10,50,90").split(",")]:
        seq, keep, ans = build(tok, book, T, depth)
        x = m.final(seq[:-1])
        nll = m.nll_of(x, seq[1:]) / 65536.0
        for a, b in zip(BUCKETS, BUCKETS[1:]):
            if a < T:
                sel = keep[a:min(b, T)]
                buckets.setdefault(f"{a}-{min(b, T)}", []).append(float(nll[a:min(b, T)][sel].mean()))
        rows = [p - 1 for p in ans["pos"]]
        gl, scores = m.head_rows(x, np.asarray(rows))
        greedy = [H2.greedy(gl[r], lambda g, r=r: scores(r, g), m.members)[0] for r in range(len(rows))]
        keys.append({"depth": depth, "distance": ans["distance"], "logp": round(float(-nll[rows].sum()), 3),
                     "correct": bool(greedy == ans["ids"])})
        print(f"  depth {depth}: {keys[-1]} ({time.time() - T0:.0f}s)", flush=True)
    buckets = {k: round(float(np.mean(v)), 4) for k, v in buckets.items()}
    st = m.stats
    agg = {k: round(float(np.mean([s[k] for s in st.values()])), 6) for k in next(iter(st.values())) if k != "rows"}
    res = {"ckpt": ck, "T": T, "yarn": list(m.yarn), "book": opts.get("book", "45368-0"), "buckets": buckets,
           "passkey": keys, "rounding_global_heads": agg, "rounding_per_head": st, "seconds": round(time.time() - T0)}
    print(json.dumps({k: res[k] for k in ("buckets", "passkey", "rounding_global_heads", "seconds")}), flush=True)
    tables = "own" if yarn is None else f"yarn{yarn}"
    out = Path(opts.get("out", RUNS / "ctx256k" / f"{Path(ck).parent.name}_T{T}_{tables}.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
