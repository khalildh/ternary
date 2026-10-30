"""Which global heads does a long-context checkpoint need? Per-head attention statistics at T = 8192 under the
checkpoint's own window layout (docs/globalheads.md; the forward is scripts/research/localwindow.py's, integer for
integer the trainer's, here with RUN/window.npy's windows and sinks, not all heads global as localwindow.py mass).

    uv run python scripts/research/globalheads.py stats CKPT T NLONG NRECALL [out=FILE]
        per (layer, head), on NLONG long train documents (data/next-pile long_docs.npy) and NRECALL recall training
        documents (tok/train.{passkey,mqar,bookqa}.bin, 4097..T tokens, the window starting at the document):
          mass.W      attention mass on keys >= W back (W = 512, 2048, 4096; the sink key 0 excluded; queries >= W)
          copy        far-copy mass: over the queries i whose next token tok[i + 1] continues a bigram seen only >= 512
                      keys back (tok[j - 1] = tok[i], tok[j] = tok[i + 1], i - j >= 512, and no such j < 512 back),
                      the mass on those keys j (what a retrieval / induction head reads; a local W 512 head cannot)
        each for the long and the recall documents apart: runs/globalheads/stats_<ckpt>_T<T>.json
    uv run python scripts/research/globalheads.py ablate CKPT T NLONG NRECALL [W=512] [out=FILE]
        each global head made local (window W) alone, the others as the checkpoint has them: the loss change overall
        and at positions >= T / 2 (long documents) or at the far-copy targets (recall documents):
        runs/globalheads/ablate_<ckpt>_T<T>.json
    uv run python scripts/research/globalheads.py table NAME,NAME,.. [REF]
        the retrofit's results table (runs/globalheads/eval/<name>/, scripts/globalheads/retrofit.sh), the paired
        difference of the books' window losses against REF (default zs_G36: the checkpoint as it is)
    uv run python scripts/research/globalheads.py layout STATS K OUT [by=copy|mass|rank] [W=512]
        the window vector (1 + NL H, sinks first, as RUN/window.npy) that keeps the K global heads of the checkpoint
        with the highest score (rank: the mean of the heads' ranks by recall copy, long copy and long mass beyond
        2048), the others local with window W: the trainer's window_heads=OUT
    uv run python scripts/research/globalheads.py heads L.H,L.H,.. OUT [W=512]
        exactly the given heads global (e.g. the ablation's top heads), the rest local
    uv run python scripts/research/globalheads.py layers L,L,.. OUT [W=512]
        every head of the given layers global, the rest local (the simple layout to compare against)
    uv run python scripts/research/globalheads.py show STATS
        the table of the global heads by score
"""
import json
import os
import sys
import time

import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import localwindow as LW  # noqa: E402
from tern import intref_hybrid as IH  # noqa: E402
I64 = np.int64
FAR_W = (512, 2048, 4096)
COPY_W = 512
CTX = {}                # the window's tokens (tok, tgt) for the copy statistic


def attend(q, k, v, c, hw, sinks, stats=None):
    """localwindow.attend (the same integers) with this script's statistics: mass beyond FAR_W, far-copy mass."""
    T, H, DH = c.T, c.H, c.DH
    qh, kh, vh = (a.reshape(T, H, DH).transpose(1, 0, 2) for a in (q, k, v))
    isq = IH.isq(DH)
    out = np.zeros((H, T, DH), I64)
    tok, tgt = CTX["tok"], CTX["tgt"]
    prev = np.concatenate([[-1], tok[:-1]])           # tok[j - 1] for key j
    for h in range(H):
        w = 0 if hw is None else int(hw[h])
        for i0 in range(0, T, LW.BQ):
            i1 = min(T, i0 + LW.BQ)
            j0 = 0 if w == 0 else max(0, i0 - w + 1)
            keys = np.arange(j0, i1)
            if w and sinks and j0 > 0:
                keys = np.concatenate([np.arange(min(sinks, j0)), keys])
            i = np.arange(i0, i1)[:, None]
            j = keys[None, :]
            mask = j <= i
            if w:
                mask &= (i - j < w) | (j < sinks)
            S = IH.rshr(IH.mm(qh[h, i0:i1], kh[h, keys].T) * isq, 23)
            S = np.where(mask, S, np.iinfo(I64).min // 4)
            mx = S.max(-1, keepdims=True)
            e = np.where(mask, LW.iexp(np.where(mask, S - mx, 0)), 0)
            del S
            Ss = e.sum(-1, keepdims=True)
            pr = ((e << 15) + (Ss >> 1)) // Ss
            del e
            out[h, i0:i1] = IH.mm(pr, vh[h, keys])
            if stats is not None and w == 0 and i1 > COPY_W:
                st, l = stats
                p = pr / 32768.0
                for W in FAR_W:
                    if i1 > W:
                        rows = i[:, 0] >= W
                        far = (i - j >= W) & (j >= 1)
                        a = st.setdefault(f"mass.{W}", np.zeros((c.NL, H, 2)))
                        a[l, h, 0] += (p * far)[rows].sum()
                        a[l, h, 1] += rows.sum()
                # far-copy keys: bigram matches of (tok[i], tgt[i]) at keys j >= 1 (all of them, near ones included)
                m = (prev[keys][None, :] == tok[i0:i1, None]) & (tok[keys][None, :] == tgt[i0:i1, None]) & (j >= 1) & \
                    (j <= i)
                far = m & (i - j >= COPY_W)
                near = m & (i - j < COPY_W)
                rows = far.any(1) & ~near.any(1)
                if rows.any():
                    a = st.setdefault("copy", np.zeros((c.NL, H, 2)))
                    a[l, h, 0] += (p * far)[rows].sum()
                    a[l, h, 1] += rows.sum()
    return IH.clampc(IH.rshr(out, 11).transpose(1, 0, 2).reshape(T, c.D), IH.I32MAX)


def recall_windows(T, N):
    """The first T + 1 tokens from the starts of recall training documents of 4097..T tokens (passkey, mqar, bookqa
    round robin; the tail continues into the file's next documents)."""
    from ternary.paths import DATA
    srcs = []
    for s in ("passkey", "mqar", "bookqa"):
        a = np.memmap(DATA / f"next-pile/tok/train.{s}.bin", dtype=np.uint32, mode="r")
        z = np.nonzero(np.asarray(a) == 0)[0]
        st = np.concatenate([[0], z[:-1] + 1])
        L = z - st + 1
        ok = np.nonzero((L > 4096) & (L <= T) & (st + T + 1 <= len(a)))[0]
        order = np.random.default_rng(7).permutation(ok)
        srcs.append([(s, np.asarray(a[st[o]:st[o] + T + 1], I64)) for o in order])
    out = []
    while len(out) < N and any(srcs):
        for lst in srcs:
            if lst and len(out) < N:
                out.append(lst.pop(0))
    return out


def own_window(ck, cfg):
    from tern import intref_hybrid_decode as DEC
    vec = DEC.window_of(ck)
    return vec, IH.window_split(vec, cfg.NL, cfg.H)


def stats(ck, T, nlong, nrec, out):
    LW.attend = attend          # (Model.final calls the module's attend)
    t0 = time.time()
    m = LW.Model(ck)
    m.drop()
    cfg = m.cfg
    vec, win = own_window(ck, cfg)
    print(f"{ck}: yarn {m.yarn}, qlevels {m.qlevels}, global heads {int((vec[1:] == 0).sum())}, sinks {vec[0]}; "
          f"T {T}", flush=True)
    sets = {"long": [("long", w) for w in LW.train_long_windows(T, nlong)], "recall": recall_windows(T, nrec)}
    res = {"ckpt": ck, "T": T, "window": vec.tolist(), "n": {k: len(v) for k, v in sets.items()}}
    for name, wins in sets.items():
        st = {}
        for wi, (src, w) in enumerate(wins):
            hold()
            CTX["tok"], CTX["tgt"] = w[:-1], w[1:]
            m.final(w[:-1], win, st)
            print(f"  {name} {wi + 1}/{len(wins)} ({src}; {time.time() - t0:.0f}s, swap {LW.guard():.1f} GB)",
                  flush=True)
            res[name] = {k: (a[..., 0] / np.maximum(a[..., 1], 1)).round(5).tolist() for k, a in st.items()}
            res[name + "_rows"] = {k: float(a[..., 1].max()) for k, a in st.items()}
            json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)
    show(res)


def hold():
    """The shared machine's hold gate: wait while runs/gpu_hold exists (another session's timings)."""
    from ternary.paths import RUNS
    while (RUNS / "gpu_hold").exists():
        time.sleep(30)


def far_copy_rows(tok, tgt):
    """(T,) bool: the queries whose next token continues a bigram seen only >= COPY_W keys back (the copy statistic's
    rows)."""
    T = len(tok)
    prev = np.concatenate([[-1], tok[:-1]])
    out = np.zeros(T, bool)
    pos = {}
    for j in range(1, T):            # the key positions of each bigram (prev[j], tok[j])
        pos.setdefault((int(prev[j]), int(tok[j])), []).append(j)
    for i in range(COPY_W, T):
        js = pos.get((int(tok[i]), int(tgt[i])))
        if not js:
            continue
        js = np.asarray(js)
        js = js[js <= i]
        if len(js) and (i - js >= COPY_W).any() and not (i - js < COPY_W).any():
            out[i] = True
    return out


def ablate(ck, T, nlong, nrec, out, W=512):
    """Each global head made local (window W) alone: the loss change at positions >= T / 2 of long documents, at the
    far-copy targets of the recall documents, and overall."""
    t0 = time.time()
    m = LW.Model(ck)
    m.drop()
    cfg = m.cfg
    vec, win = own_window(ck, cfg)
    heads = [(l, h) for l in range(cfg.NL) for h in range(cfg.H) if win[0][l, h] == 0]
    wins = [("long", s, w) for s, w in [("long", w) for w in LW.train_long_windows(T, nlong)]] + \
        [("recall", s, w) for s, w in recall_windows(T, nrec)]
    res = {"ckpt": ck, "T": T, "W": W, "heads": [f"{l}.{h}" for l, h in heads], "docs": [], "base": [], "abl": {}}
    for di, (kind, src, w) in enumerate(wins):
        tok, tgt = w[:-1], w[1:]
        rows = np.arange(T) >= T // 2 if kind == "long" else far_copy_rows(tok, tgt)
        base = m.nll(tok, tgt, win) / 65536.0
        res["docs"].append([kind, src, int(rows.sum())])
        res["base"].append([float(base.mean()), float(base[rows].mean()) if rows.any() else 0.0])
        for l, h in heads:
            hold()
            W2 = win[0].copy()
            W2[l, h] = W
            lv = m.nll(tok, tgt, (W2, win[1])) / 65536.0
            res["abl"].setdefault(f"{l}.{h}", []).append(
                [float(lv.mean() - base.mean()), float(lv[rows].mean() - base[rows].mean()) if rows.any() else 0.0])
        print(f"  {kind} {di + 1}/{len(wins)} ({src}, {int(rows.sum())} rows; {time.time() - t0:.0f}s, "
              f"swap {LW.guard():.1f} GB)", flush=True)
        json.dump(res, open(out, "w"), indent=1)
    show_ablate(res)


def show_ablate(res):
    kinds = [d[0] for d in res["docs"]]
    rows = []
    for hd, a in res["abl"].items():
        a = np.asarray(a)
        lg = a[[k == "long" for k in kinds]]
        rc = a[[k == "recall" for k in kinds]]
        rows.append((hd, lg[:, 0].mean() if len(lg) else 0, lg[:, 1].mean() if len(lg) else 0,
                     rc[:, 0].mean() if len(rc) else 0, rc[:, 1].mean() if len(rc) else 0))
    rows.sort(key=lambda r: -(r[2] + r[4]))
    print(f"{'head':6s} {'long.all':>9s} {'long.>T/2':>9s} {'rec.all':>9s} {'rec.copy':>9s}")
    for n, r in enumerate(rows):
        print(f"{r[0]:6s} {r[1]:+9.4f} {r[2]:+9.4f} {r[3]:+9.4f} {r[4]:+9.4f}   #{n + 1}")


def scores(res):
    """{name: (NL, H) score} over the global heads (local heads: -inf), and the rank score."""
    vec = np.asarray(res["window"])
    NL = len(np.asarray(res["long"]["mass.512"]))
    H = (len(vec) - 1) // NL
    glob = vec[1:].reshape(NL, H) == 0
    sc = {"recall.copy": np.asarray(res["recall"]["copy"]), "long.copy": np.asarray(res["long"]["copy"]),
          "long.mass2048": np.asarray(res["long"]["mass.2048"]), "recall.mass2048": np.asarray(res["recall"]["mass.2048"]),
          "long.mass512": np.asarray(res["long"]["mass.512"])}
    for k in sc:
        sc[k] = np.where(glob, sc[k], -np.inf)
    rk = np.zeros((NL, H))
    keys = ("recall.copy", "long.copy", "long.mass2048")
    for k in keys:
        f = sc[k].reshape(-1)
        r = np.empty(f.size)
        r[np.argsort(-f, kind="stable")] = np.arange(f.size)
        rk += r.reshape(NL, H)
    sc["rank"] = np.where(glob, -rk / len(keys), -np.inf)
    sc["copy"] = sc["recall.copy"]
    sc["mass"] = sc["long.mass2048"]
    return sc, glob


def show(res):
    sc, glob = scores(res)
    NL, H = glob.shape
    order = sorted(((l, h) for l in range(NL) for h in range(H) if glob[l, h]), key=lambda x: sc["rank"][x],
                   reverse=True)
    print(f"{'head':6s} {'rank':>6s} {'rec.copy':>8s} {'long.copy':>9s} {'long>512':>8s} {'long>2k':>8s} "
          f"{'rec>2k':>8s}")
    for n, (l, h) in enumerate(order):
        print(f"{l:2d}.{h:<3d} {-sc['rank'][l, h]:6.1f} {sc['recall.copy'][l, h]:8.4f} {sc['long.copy'][l, h]:9.4f} "
              f"{sc['long.mass512'][l, h]:8.4f} {sc['long.mass2048'][l, h]:8.4f} {sc['recall.mass2048'][l, h]:8.4f}"
              f"   #{n + 1}")


def layout_top(res, K, by, W):
    sc, glob = scores(res)
    NL, H = glob.shape
    f = sc[by].reshape(-1)
    keep = np.argsort(-f, kind="stable")[:K]
    w = np.full(NL * H, W, I64)
    w[keep] = 0
    return np.concatenate([[res["window"][0]], w]).astype(I64)


def describe(vec, NL, H):
    w = np.asarray(vec[1:]).reshape(NL, H)
    return (f"{int((w == 0).sum())} global; per layer {[int((w[l] == 0).sum()) for l in range(NL)]}; "
            + ",".join(f"{l}.{h}" for l in range(NL) for h in range(H) if w[l, h] == 0))


def table(names, ref="zs_G36"):
    """The retrofit's results (runs/globalheads/eval/<name>/): losses at 8k (valid.bin and per source), at 1k, by
    position on books (and the difference to ref by paired windows), pass key / mqar at 8192 (and by depth). A name
    DIR:NAME reads RUNS/DIR/eval/NAME (e.g. prelaunch:g8a-gate) instead of RUNS/globalheads/eval/NAME."""
    from ternary.paths import RUNS

    def load(n):
        d, _, n = n.rpartition(":")
        E = RUNS / (d or "globalheads") / "eval"
        r = {}
        f = E / n / "eval.txt"
        if f.exists():
            for ln in open(f):
                p = ln.split()
                if p[0] not in ("eval8192", "eval1024"):        # (the eval's `eval-tables:` line)
                    continue
                src = os.path.basename(p[2]).replace("valid_", "").replace(".bin", "").replace("valid", "mix")
                r[f"{p[0][4:]}.{src}"] = float(p[3])
        f = E / n / "long.jsonl"
        if f.exists():
            d = json.loads(open(f).read())
            for k, v in d["metrics"].items():
                if k.startswith("longctx.own.8192.nll@"):
                    r["long" + k.split("@")[1]] = v
            r["long.series"] = d["series"]["longctx.own.8192.nll"]
        f = E / n / "recall.jsonl"
        if f.exists():
            d = json.loads(open(f).read())
            for t in ("passkey", "mqar"):
                k = f"tasks.next_recall_{t}_8192"
                if k + ".acc" in d["metrics"]:
                    r[t] = d["metrics"][k + ".acc"]
                    r[t + ".nll"] = d["metrics"][k + ".nll"]
                    err = np.asarray(d["series"][k + ".err"])
                    n3 = len(err) // 3
                    r[t + ".depth"] = [1 - float(err[i * n3:(i + 1) * n3].mean()) for i in range(3)] if n3 else []
        return r
    rs = {n: load(n) for n in names}
    base = rs.get(ref, {})
    cols = ["8192.mix", "8192.gutenberg", "1024.mix", "long0-256", "long2048-4096", "long4096-6144", "long6144-8192"]
    print(f"{'arm':14s} " + " ".join(f"{c:>15s}" for c in cols) + f" {'d.long vs ' + ref:>18s} {'passkey':>8s} "
          f"{'pk 10/50/90':>14s} {'mqar':>6s} {'pk nll':>7s}")
    for n, r in rs.items():
        d = ""
        if "long.series" in r and "long.series" in base:
            dd = np.asarray(r["long.series"]) - np.asarray(base["long.series"])
            d = f"{dd.mean():+.4f}±{dd.std(ddof=1) / np.sqrt(len(dd)):.4f}"
        pk = "/".join(f"{x * 100:.0f}" for x in r.get("passkey.depth", []))
        print(f"{n:14s} " + " ".join(f"{r[c]:15.4f}" if c in r else f"{'-':>15s}" for c in cols) + f" {d:>18s} "
              + (f"{r['passkey'] * 100:7.1f}% {pk:>14s} " if "passkey" in r else f"{'-':>8s} {'-':>14s} ")
              + (f"{r['mqar'] * 100:5.1f}% {r['passkey.nll']:7.3f}" if "mqar" in r else ""))


def main():
    from ternary.paths import RUNS
    if sys.argv[1] == "table":
        table(sys.argv[2].split(","), *(sys.argv[3:4]))
        return
    a = sys.argv
    opts = dict(x.split("=", 1) for x in a[2:] if "=" in x)
    pos = [x for x in a[2:] if "=" not in x]
    if a[1] == "stats":
        ck, T, nl, nr = pos[0], int(pos[1]), int(pos[2]), int(pos[3])
        os.makedirs(RUNS / "globalheads", exist_ok=True)
        out = opts.get("out", str(RUNS / "globalheads" / f"stats_{LW.ck_name(ck)}_T{T}.json"))
        stats(ck, T, nl, nr, out)
    elif a[1] == "ablate":
        ck, T, nl, nr = pos[0], int(pos[1]), int(pos[2]), int(pos[3])
        os.makedirs(RUNS / "globalheads", exist_ok=True)
        out = opts.get("out", str(RUNS / "globalheads" / f"ablate_{LW.ck_name(ck)}_T{T}.json"))
        ablate(ck, T, nl, nr, out, int(opts.get("W", 512)))
    elif a[1] == "show":
        r = json.load(open(pos[0]))
        show_ablate(r) if "abl" in r else show(r)
    elif a[1] == "layout":
        res = json.load(open(pos[0]))
        vec = layout_top(res, int(pos[1]), opts.get("by", "rank"), int(opts.get("W", 512)))
        np.save(pos[2], vec)
        NL = len(res["long"]["mass.512"])
        print(pos[2] + ":", describe(vec, NL, (len(vec) - 1) // NL))
    elif a[1] == "heads":           # heads L.H,L.H,.. OUT: exactly these heads global
        NL, H = 12, 8
        w = np.full((NL, H), int(opts.get("W", 512)), I64)
        for x in pos[0].split(","):
            l, h = (int(y) for y in x.split("."))
            w[l, h] = 0
        vec = IH.window_layout(NL, H, heads=w, sinks=1)
        np.save(pos[1], vec)
        print(pos[1] + ":", describe(vec, NL, H))
    elif a[1] == "layers":
        NL, H = 12, 8
        lay = [int(x) for x in pos[0].split(",")]
        vec = IH.window_layout(NL, H, window=int(opts.get("W", 512)), glob=lay, sinks=1)
        np.save(pos[1], vec)
        print(pos[1] + ":", describe(vec, NL, H))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
