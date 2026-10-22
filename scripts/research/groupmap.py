"""Would next6's two-level head be better with a group map built from its own trained E rows? (docs/next_pretraining.md
"The two-level head's map: the current one vs one from next6's E rows").

The head's loss of a target v is -log p(g(v) | h) - log p(v | g(v), h): a group term (a softmax over the 243 group
scores) and a within-group term (a softmax over the E . h token scores of the group's 729 members). A map that groups
tokens with similar E rows makes the group easy to pick but may make the choice inside the group harder, so both terms
are measured, on the target tokens, under the same scorer training for every map.

Everything except the group scorer is frozen, so the features don't depend on the map: one dump of next6's exact
integer forward (scripts/research/localwindow.py's lean forward, checked there against Trainer.forward) serves every
map. The within-group term is exact: the model's integer token scores (lin(fq, fa, E8, eE): E's trit rows . the
quantized final norm, with the scales), restricted to each map's group of the target, the trainer's integer softmax.
The group term is a float proxy for the trainer's integer update of grp: softmax regression on the real h = fq fa /
2^24, initialised from the members' mean real E rows (intref_head2.init_grp's init; also reported untrained), the same
Adam, steps, L2 and early stopping for every map.

    uv run python scripts/research/groupmap.py dump CK NTRAIN NEVAL [out=DIR] [--check]
        NTRAIN + NEVAL non-overlapping random T = 1024 windows of the mixed data/next-pile/valid.bin (its loss mask):
        per window fq (int8), fa, the target, the mask, the trained group scores gl and the model's own two-level loss
        (Q16): DIR/win_NNNN.npz (resumes)
    uv run python scripts/research/groupmap.py maps CK [out=DIR] [--iters 25]
        the maps compared: current (CK's groups.npy), emap (next_groups.balanced_kmeans on next6's unit E rows, the 17
        special tokens fixed in group 0, as overmann/group_maps.py on branch overmann-experiments), ctx (the same
        procedure as phase0/next_groups.py cluster with next6's own states of the training windows: per token the mean
        direction of the h that predicts it, mixed with its E row's direction below 50 contexts)
    uv run python scripts/research/groupmap.py scores CK [out=DIR]
        on the eval windows: the exact integer token scores over all 177,147 tokens (E by blocks, memory-mapped), per
        map the within-group loss of the target, the group marginal of the flat softmax, and the flat (one-level)
        loss; checks current-map gl + within == the model's two-level loss
    uv run python scripts/research/groupmap.py train CK [out=DIR] [steps=1500] [lr=0.003] [l2=1e-4] [maps=current,emap,ctx] [tag=]
        the group scorer proxies and the table: DIR/result.json

DIR defaults to runs/groupmap_next6. CPU only; peak ~3 GB (dump: the model; scores: E as float32 0.5 GB + a block).
"""
import json
import math
import os
import sys
import time

import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from tern import intref as R  # noqa: E402
from tern import intref_hybrid as IH  # noqa: E402
from tern import intref_head2 as H2  # noqa: E402
from tern import intref_train as RT  # noqa: E402
import localwindow as LW  # noqa: E402

I64 = np.int64
T = 1024
Q = 65536.0
MAPS = ("current", "emap", "ctx")


def out_dir(opts):
    from ternary.paths import RUNS
    d = opts.get("out", str(RUNS / "groupmap_next6"))
    os.makedirs(d, exist_ok=True)
    return d


def windows(n):
    """n non-overlapping random T + 1 windows of the mixed valid.bin and its loss mask (seed 0)."""
    from ternary.paths import DATA
    a = np.memmap(DATA / "next-pile/valid.bin", dtype=np.uint32, mode="r")
    m = np.memmap(DATA / "next-pile/valid.mask.bin", dtype=np.uint8, mode="r")
    rng = np.random.default_rng(0)
    offs = []
    while len(offs) < n:
        o = int(rng.integers(0, len(a) - T - 1))
        if all(abs(o - p) > T + 1 for p in offs):
            offs.append(o)
    return [(o, np.asarray(a[o:o + T + 1], I64), np.asarray(m[o + 1:o + T + 1]) > 0) for o in offs]


def dump(ck, ntr, nev, d, check):
    m = LW.Model(ck)
    cfg = m.cfg
    wins = windows(ntr + nev)
    if check:
        LW.check(m, [("mix", o, w, mk) for o, w, mk in wins])
    m.drop()
    t0 = time.time()
    for wi, (o, w, mk) in enumerate(wins):
        f = os.path.join(d, f"win_{wi:04d}.npz")
        if os.path.exists(f):
            continue
        tok, tgt = w[:-1], w[1:]
        x = m.final(tok)
        fq, fa, _ = RT.inorm(x, m.g["gf"], cfg.D0)
        gl = H2.group_logits(fq, fa, m.W8["grp"], m.e["grp"])
        lg, _ = m.gathered(fq, fa, tgt)
        lv = H2.loss2g(lg, gl, tgt, m.groups)[0]
        np.savez(f, fq=fq.astype(np.int8), fa=fa, tgt=tgt, mask=mk, gl=gl, loss=lv, off=o,
                 split="train" if wi < ntr else "eval")
        print(f"window {wi + 1}/{len(wins)} (off {o}, {'train' if wi < ntr else 'eval'}): two-level loss "
              f"{lv[mk].mean() / Q:.4f}; {time.time() - t0:.0f}s, RSS {LW.rss_gb():.2f} GB, swap {LW.guard():.1f} GB",
              flush=True)


def load(d, split):
    fs = sorted(f for f in os.listdir(d) if f.startswith("win_"))
    out = {k: [] for k in ("fq", "fa", "tgt", "gl", "loss", "win")}
    for f in fs:
        z = np.load(os.path.join(d, f))
        if str(z["split"]) != split:
            continue
        mk = z["mask"]
        for k in ("fq", "fa", "tgt", "gl", "loss"):
            out[k].append(z[k][mk])
        out["win"].append(np.full(int(mk.sum()), int(f[4:8])))
    return {k: np.concatenate(v) for k, v in out.items()}


def real_h(fq, fa):
    """The real final norm rows the head reads: fq fa / 2^24 (lin's scores = h . (W8 e / 2^32) in nats, up to the
    integer rounding)."""
    return (fq.astype(np.float64) * (fa.astype(np.float64) / 2**24)[:, None]).astype(np.float32)


def e_rows(ck):
    """E's int8 rows (trits) memory-mapped, and the row scales e (real row = W8 e / 2^32)."""
    E = np.load(os.path.join(ck, "E.npy"), mmap_mode="r")
    return E, np.load(os.path.join(ck, "E.e.npy")).astype(I64)


def maps(ck, d, iters):
    from phase0.next_groups import N_SPECIAL, balanced_kmeans, unit
    from tern import intref_hybrid_decode as DEC
    groups = DEC.load_groups(ck)
    V = len(groups)
    NG = int(groups.max()) + 1
    S = V // NG
    np.save(os.path.join(d, "groups_current.npy"), groups)
    E, eE = e_rows(ck)
    Xe = np.empty((V, E.shape[1]), np.float32)
    for a in range(0, V, 16384):                       # unit(trit row) (the row scale doesn't move the direction)
        Xe[a:a + 16384] = unit(IH.rshr(np.asarray(E[a:a + 16384], I64), 8).astype(np.float32))
    free = np.arange(N_SPECIAL, V)
    cap = np.full(NG, S)
    cap[0] -= N_SPECIAL
    info = {}
    tr = load(d, "train")
    H = real_h(tr["fq"], tr["fa"])
    H /= np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)
    sums = np.zeros((V, H.shape[1]), np.float32)
    np.add.at(sums, tr["tgt"], H)
    cnt = np.bincount(tr["tgt"], minlength=V)
    w = np.minimum(cnt / 50.0, 1.0)[:, None]
    Xc = unit(w * unit(sums) + (1 - w) * Xe).astype(np.float32)
    info["ctx"] = dict(train_positions=int(len(H)), tokens_seen=int((cnt > 0).sum()), tokens_ge_50=int((cnt >= 50).sum()),
                       positions_of_tokens_ge_50=float(cnt[cnt >= 50].sum() / max(len(H), 1)))
    del H, sums, tr
    for name, X in (("emap", Xe), ("ctx", Xc)):
        f = os.path.join(d, f"groups_{name}.npy")
        if os.path.exists(f):
            continue
        t0 = time.time()
        asg, hist = balanced_kmeans(X[free], NG, cap, iters, np.random.default_rng(0), lambda s: print(s, flush=True))
        g = np.zeros(V, I64)
        g[free] = asg
        H2.check_groups(g, V)
        np.save(f, g)
        info.setdefault(name, {}).update(kmeans_cosine=[round(h, 4) for h in hist], seconds=round(time.time() - t0))
        print(f"{name}: {len(hist)} rounds, mean cosine {hist[-1]:.4f}, {time.time() - t0:.0f}s, swap "
              f"{LW.guard():.1f} GB", flush=True)
    # how the maps relate: the share of token pairs together in one map that are together in another
    gs = {n: np.load(os.path.join(d, f"groups_{n}.npy")) for n in MAPS}
    r = np.random.default_rng(1)
    a_, b_ = r.integers(0, V, 400000), r.integers(0, V, 400000)
    for x in MAPS:
        for y in MAPS:
            if x < y:
                s = gs[x][a_] == gs[x][b_]
                info[f"pairs_{x}_also_{y}"] = float((gs[y][a_] == gs[y][b_])[s].mean())
    info["chance"] = 1.0 / NG
    json.dump(info, open(os.path.join(d, "maps.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k not in ("emap", "ctx")}, indent=1))


def scores(ck, d):
    """On the eval positions: per map the integer within-group loss of the target (Q16), the float group marginal
    -log sum_{v in g(y)} p_flat(v), and the flat integer loss."""
    ev = load(d, "eval")
    n = len(ev["tgt"])
    E, eE = e_rows(ck)
    V = len(eE)
    E8f = np.empty((V, E.shape[1]), np.float32)        # trits: every partial sum of fq . t is exact in float32
    for a in range(0, V, 16384):
        E8f[a:a + 16384] = IH.rshr(np.asarray(E[a:a + 16384], I64), 8)
    gs = {m: np.load(os.path.join(d, f"groups_{m}.npy")) for m in MAPS}
    mem = {m: H2.check_groups(g, V)[2] for m, g in gs.items()}
    NG = mem["current"].shape[0]
    res = {f"within_{m}": np.zeros(n, I64) for m in MAPS}
    res.update({f"marg_{m}": np.zeros(n) for m in MAPS})
    res["flat"] = np.zeros(n, I64)
    res["flat_rank"] = np.zeros(n, I64)
    res.update({f"margall_{m}": np.zeros((n, NG), np.float32) for m in MAPS})   # (the marginal of every group)
    B = 128
    t0 = time.time()
    fq, fa, tgt = ev["fq"], ev["fa"], ev["tgt"]
    for a in range(0, n, B):
        b = min(n, a + B)
        acc = (fq[a:b].astype(np.float32) @ E8f.T).astype(I64)            # (B, V) exact
        mult = R.rshr(fa[a:b, None] * eE[None, :], 24)
        lg = IH.clampc(R.rshr(acc * mult, 16), IH.I32MAX)
        del acc, mult
        y = tgt[a:b]
        r = np.arange(b - a)
        ly = lg[r, y]
        mx = lg.max(1)
        ex = LW.iexp(lg - mx[:, None])
        res["flat"][a:b] = RT.iln(ex.sum(1)) - (ly - mx)
        res["flat_rank"][a:b] = (lg > ly[:, None]).sum(1)
        lf = (lg - mx[:, None]) / Q                                          # float marginals
        pf = np.exp(lf)
        lz = np.log(pf.sum(1))
        for m in MAPS:
            M = mem[m]
            s = lg[:, M]                                                     # (B, NG, S)
            g = gs[m][y]
            sg = s[r, g]                                                     # (B, S): the target's group
            mt = sg.max(1)
            St = LW.iexp(sg - mt[:, None]).sum(1)
            res[f"within_{m}"][a:b] = RT.iln(St) - (ly - mt)
            pg = pf[:, M].sum(2)                                             # (B, NG)
            lpg = np.log(np.maximum(pg, 1e-300)) - lz[:, None]
            res[f"margall_{m}"][a:b] = lpg
            res[f"marg_{m}"][a:b] = -lpg[r, g]
        if (a // B) % 10 == 0:
            print(f"  {b}/{n} positions, {time.time() - t0:.0f}s, RSS {LW.rss_gb():.2f} GB, swap {LW.guard():.1f} GB",
                  flush=True)
    # the check: the current map's integer group loss (the trained gl) + its within-group loss == the model's loss
    lg_g, _ = H2._xent(ev["gl"], gs["current"][tgt], np.ones(ev["gl"].shape, bool))
    assert np.array_equal(lg_g + res["within_current"], ev["loss"]), "the current map's two terms != the model's loss"
    print(f"check: the trained gl's group loss + the current map's within-group loss == the model's two-level loss "
          f"on all {n} eval positions", flush=True)
    res["group_trained"] = lg_g
    np.savez(os.path.join(d, "scores.npz"), **res)


def softmax_nll(Z, g):
    Z = Z - Z.max(1, keepdims=True)
    lz = np.log(np.exp(Z).sum(1))
    return lz - Z[np.arange(len(g)), g]


def topk_hit(Z, g, Gs=(1, 2, 4, 8)):
    """Per position, whether g is among the G highest scores (ties: stable order) for each G."""
    order = np.argsort(-Z, axis=1, kind="stable")[:, :max(Gs)]
    hit = order == g[:, None]
    return {G: hit[:, :G].any(1) for G in Gs}


def mean_rows(ck, groups):
    """Each group's mean real E row (intref_head2.init_grp's init, in float): (NG, D)."""
    E, eE = e_rows(ck)
    V, D = E.shape
    NG = int(groups.max()) + 1
    C = np.zeros((NG, D))
    for a in range(0, V, 16384):
        Er = IH.rshr(np.asarray(E[a:a + 16384], I64), 8) * (eE[a:a + 16384, None] / 2**32)
        np.add.at(C, groups[a:a + 16384], Er)
    return C / np.bincount(groups, minlength=NG)[:, None]


def fit(Xtr, gtr, Xva, gva, W0, steps, lr, l2, log):
    """Softmax regression Z = X W^T from W0 (no bias: the head has none), full-batch Adam on the mean NLL + l2 |W|^2 /
    2; returns (val NLL, W, step) of the best validation NLL over the steps (checked every 25)."""
    W = W0.astype(np.float32)
    m1 = np.zeros_like(W)
    m2 = np.zeros_like(W)
    best = (math.inf, W.copy(), 0)
    n = len(gtr)
    oh = np.zeros((n, W.shape[0]), np.float32)
    oh[np.arange(n), gtr] = 1
    for t in range(1, steps + 1):
        Z = Xtr @ W.T
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(1, keepdims=True)
        G = (P - oh).T @ Xtr / n + l2 * W
        m1 = 0.9 * m1 + 0.1 * G
        m2 = 0.999 * m2 + 0.001 * G * G
        W -= lr * (m1 / (1 - 0.9 ** t)) / (np.sqrt(m2 / (1 - 0.999 ** t)) + 1e-8)
        if t % 25 == 0 or t == steps:
            v = float(softmax_nll(Xva @ W.T, gva).mean())
            if v < best[0]:
                best = (v, W.copy(), t)
            if t % 100 == 0:
                log(f"    step {t}: val group nll {v:.4f} (best {best[0]:.4f} at {best[2]})")
    return best


def se_of(x):
    return float(np.std(x, ddof=1) / math.sqrt(len(x)))


def win_se(x, win):
    """The standard error of the mean over windows (positions within a window are correlated)."""
    u = np.unique(win)
    mw = np.array([x[win == w].mean() for w in u])
    return float(mw.std(ddof=1) / math.sqrt(len(u)))


def train(ck, d, steps, lr, l2, only=MAPS, tag=""):
    tr = load(d, "train")
    ev = load(d, "eval")
    sc = dict(np.load(os.path.join(d, "scores.npz")))
    Xall = real_h(tr["fq"], tr["fa"])
    Xev = real_h(ev["fq"], ev["fa"])
    # the training windows' last 15 % (by window) validate the early stopping
    wins = np.unique(tr["win"])
    va_w = wins[int(len(wins) * 0.85):]
    va = np.isin(tr["win"], va_w)
    Xtr, Xva = Xall[~va], Xall[va]
    n = len(ev["tgt"])
    yev = ev["tgt"]
    rows = {}
    per = {}

    def add(name, grp_nll, within, Z_or_hits, g):
        hits = topk_hit(Z_or_hits, g) if not isinstance(Z_or_hits, dict) else Z_or_hits
        tot = grp_nll + within
        per[name] = tot
        rows[name] = dict(total=float(tot.mean()), group=float(grp_nll.mean()), within=float(within.mean()),
                          se_total=se_of(tot), se_total_windows=win_se(tot, ev["win"]),
                          **{f"top{G}": float(h.mean()) for G, h in hits.items()})
        r = rows[name]
        print(f"  {name:28s} total {r['total']:.4f}±{r['se_total']:.4f}  group {r['group']:.4f}  within "
              f"{r['within']:.4f}  top1/2/4/8 {r['top1']:.3f} {r['top2']:.3f} {r['top4']:.3f} {r['top8']:.3f}",
              flush=True)

    log = lambda s: print(s, flush=True)  # noqa: E731
    flat = sc["flat"] / Q
    rows["flat"] = dict(total=float(flat.mean()), se_total=se_of(flat), se_total_windows=win_se(flat, ev["win"]),
                        top1_token=float((sc["flat_rank"] == 0).mean()))
    per["flat"] = flat
    print(f"  {'flat softmax over all V':28s} total {flat.mean():.4f}±{se_of(flat):.4f}", flush=True)
    fits = {}
    for m in only:
        g = np.load(os.path.join(d, f"groups_{m}.npy"))
        within = sc[f"within_{m}"] / Q
        gtr_all = g[tr["tgt"]]
        gev = g[yev]
        if m == "current":
            add("current: trained grp (real)", sc["group_trained"] / Q, within, ev["gl"].astype(np.float64), gev)
        add(f"{m}: E-marginal (exact)", sc[f"marg_{m}"], within, sc[f"margall_{m}"].astype(np.float64), gev)
        W0 = mean_rows(ck, g)
        add(f"{m}: mean E rows (untrained)", softmax_nll(Xev @ W0.T, gev), within, Xev @ W0.T, gev)
        log(f"  fitting {m} ({len(Xtr)} train, {len(Xva)} val positions)")
        t0 = time.time()
        vbest, W, st = fit(Xtr, gtr_all[~va], Xva, gtr_all[va], W0, steps, lr, l2, log)
        fits[m] = dict(best_step=st, val_nll=vbest, seconds=round(time.time() - t0))
        add(f"{m}: proxy-trained", softmax_nll(Xev @ W.T, gev), within, Xev @ W.T, gev)
    # paired differences of the totals (same eval positions)
    diffs = {}
    for a_, b_ in (("emap: proxy-trained", "current: proxy-trained"), ("ctx: proxy-trained", "current: proxy-trained"),
                   ("emap: E-marginal (exact)", "current: E-marginal (exact)"),
                   ("emap: mean E rows (untrained)", "current: mean E rows (untrained)"),
                   ("current: trained grp (real)", "current: proxy-trained"),
                   ("current: trained grp (real)", "flat")):
        if a_ not in per or b_ not in per:
            continue
        x = per[a_] - per[b_]
        diffs[f"{a_} - {b_}"] = dict(mean=float(x.mean()), se=se_of(x), se_windows=win_se(x, ev["win"]))
        print(f"  {a_} - {b_}: {x.mean():+.4f} ± {se_of(x):.4f} (positions), ± {win_se(x, ev['win']):.4f} (windows)",
              flush=True)
    for m in only:
        x = sc[f"within_{m}"] / Q - sc["within_current"] / Q
        if m != "current":
            diffs[f"within {m} - current"] = dict(mean=float(x.mean()), se=se_of(x), se_windows=win_se(x, ev["win"]))
    out = dict(ckpt=ck, eval_positions=n, eval_windows=int(len(np.unique(ev["win"]))), train_positions=int(len(Xtr)),
               val_positions=int(len(Xva)), steps=steps, lr=lr, l2=l2, fits=fits, rows=rows, diffs=diffs)
    json.dump(out, open(os.path.join(d, f"result{tag}.json"), "w"), indent=1)
    print(json.dumps(diffs, indent=1))


def main():
    mode, ck = sys.argv[1], sys.argv[2]
    opts = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a and not a.startswith("-"))
    d = out_dir(opts)
    if mode == "dump":
        dump(ck, int(sys.argv[3]), int(sys.argv[4]), d, "--check" in sys.argv)
    elif mode == "maps":
        maps(ck, d, int(opts.get("iters", 25)))
    elif mode == "scores":
        scores(ck, d)
    elif mode == "train":
        train(ck, d, int(opts.get("steps", 1500)), float(opts.get("lr", 0.003)), float(opts.get("l2", 1e-4)),
              tuple(opts.get("maps", ",".join(MAPS)).split(",")), opts.get("tag", ""))


if __name__ == "__main__":
    main()
