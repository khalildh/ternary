"""Follow-up (v2) of the recursive-generalization pilot: the document split, the TopK SAE on the codes, the units of
all five kinds, the judge's files (split A) and the blind simulation files (split B) with their key
(docs/recursive_generalization.md "Follow-up").

    run.sh scripts/research_recgen/v2_units.py

Writes under runs/recgen/v2/: split.npz, sae_L<l>.npz, units.json, judge_<kind>.md (A: 20 top contexts per unit),
sim_<kind>.md (B: 8 shuffled snippets per unit, no activations), key.json (the snippets' true activations: read only
by v2_score.py).
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common as K  # noqa: E402
import units as UN  # noqa: E402

V2 = K.OUT / "v2"
V2.mkdir(exist_ok=True)
N_TOP, SNIP, N_SIM = 20, 14, 4
SAE_M, SAE_K, SAE_STEPS, SAE_BATCH, SAE_LR = 640, 8, 3000, 2048, 1e-3
ALIVE = 1e-3


# ------------------------------------------------------------------ the document split

def doc_split(n=4096):
    v = np.memmap(K.VALID, dtype=np.uint32, mode="r")
    L = K.WLEN - 1
    rng = np.random.default_rng(0)
    starts = np.sort(rng.choice(len(v) // L, n, replace=False)) * L      # as common.windows(n, seed=0)
    zeros = np.flatnonzero(np.asarray(v) == 0)
    d0 = np.searchsorted(zeros, starts, side="left")                   # documents ended before the start
    d1 = np.searchsorted(zeros, starts + L - 1, side="left")
    inB = lambda d: ((d.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(1 << 32)) / float(1 << 32) < 0.3  # noqa: E731
    split = np.full(n, -1, np.int8)                                     # -1: touches both splits (dropped)
    for w in range(n):
        ds = np.arange(d0[w], d1[w] + 1)
        b = inB(ds)
        if b.all():
            split[w] = 1
        elif not b.any():
            split[w] = 0
    return split, d0, d1


# ------------------------------------------------------------------ TopK SAE (numpy)

def train_sae(X, seed):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    Wd = rng.standard_normal((SAE_M, d)).astype(np.float32)
    Wd /= np.linalg.norm(Wd, axis=1, keepdims=True)
    We = Wd.T.copy()
    be = np.zeros(SAE_M, np.float32)
    bd = X[rng.choice(n, 4096)].mean(0).astype(np.float32)
    P = [We, be, Wd, bd]
    m1 = [np.zeros_like(p) for p in P]
    m2 = [np.zeros_like(p) for p in P]
    for step in range(1, SAE_STEPS + 1):
        x = X[rng.choice(n, SAE_BATCH)]
        pre = (x - bd) @ We + be
        idx = np.argpartition(-pre, SAE_K, axis=1)[:, :SAE_K]
        z = np.zeros_like(pre)
        rows = np.arange(len(x))[:, None]
        z[rows, idx] = np.maximum(pre[rows, idx], 0)
        r = z @ Wd + bd - x
        g = 2 * r / len(x)
        gWd = z.T @ g
        gbd = g.sum(0)
        gz = g @ Wd.T
        gz[z <= 0] = 0
        gWe = (x - bd).T @ gz
        gbe = gz.sum(0)
        G = [gWe, gbe, gWd, gbd]
        for i, (p, gr) in enumerate(zip(P, G)):
            m1[i] = 0.9 * m1[i] + 0.1 * gr
            m2[i] = 0.999 * m2[i] + 0.001 * gr * gr
            p -= SAE_LR * (m1[i] / (1 - 0.9 ** step)) / (np.sqrt(m2[i] / (1 - 0.999 ** step)) + 1e-8)
        Wd /= np.maximum(np.linalg.norm(Wd, axis=1, keepdims=True), 1e-8)
        if step % 1000 == 0:
            fvu = float((r ** 2).sum() / ((x - x.mean(0)) ** 2).sum())
            print(f"  sae step {step} fvu {fvu:.3f}", flush=True)
    return {"We": We, "be": be, "Wd": Wd, "bd": bd}


def sae_encode(S, X, feats=None, chunk=16384):
    out = []
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk]
        pre = (x - S["bd"]) @ S["We"] + S["be"]
        idx = np.argpartition(-pre, SAE_K, axis=1)[:, :SAE_K]
        z = np.zeros_like(pre)
        rows = np.arange(len(x))[:, None]
        z[rows, idx] = np.maximum(pre[rows, idx], 0)
        out.append((z > 0).sum(0) if feats is None else z[:, feats])
    return np.sum(out, axis=0) / len(X) if feats is None else np.concatenate(out)


# ------------------------------------------------------------------ main

def main():
    Z = dict(np.load(K.OUT / "acts_317449.npz"))
    W = Z["windows"]
    nwin = len(W)
    split, d0, d1 = doc_split(nwin)
    np.savez(V2 / "split.npz", split=split, d0=d0, d1=d1)
    print("windows A / B / dropped:", (split == 0).sum(), (split == 1).sum(), (split == -1).sum(), flush=True)
    A, B = split == 0, split == 1
    rowsA = np.zeros((nwin, K.WLEN), bool)
    rowsA[A, 1:] = True
    rowsA = rowsA.reshape(-1)
    old = json.load(open(K.OUT / "units.json"))["units"]
    nb = np.load(K.OUT / "units_b.npz")
    defs = {}
    for k in nb.files:
        uid, f = k.split("|")
        defs.setdefault(uid, {})[f] = nb[k]
    for d in defs.values():
        d["sigma"] = float(d["sigma"])
    rng = np.random.default_rng(2027)
    boundary_old = {"b.L2.u0+", "b.L2.u5-", "b.L6.u3-", "b.L6.u6+", "b.L10.u1-"}
    pick = lambda xs, n: [xs[i] for i in sorted(rng.choice(len(xs), n, replace=False))]  # noqa: E731
    units = pick([u for u in old if u["kind"] == "a"], 20)
    units += pick([u for u in old if u["kind"] == "b" and u["id"] not in boundary_old], 20)
    units += pick([u for u in old if u["kind"] == "c"], 20)
    ck = K.Ckpt(K.FINAL, max(K.LAYERS) + 1)
    D0 = ck.cfg.D0
    acts = {}
    # (d) SAE features
    for li, l in enumerate(K.LAYERS):
        X = Z[f"codes_{l}"].astype(np.float32)
        S = train_sae(X[rowsA], seed=10 + l)
        np.savez(V2 / f"sae_L{l}.npz", **S)
        freq = sae_encode(S, X[rowsA])
        alive = np.flatnonzero(freq >= ALIVE)
        nf = 13 if li < 2 else 14
        feats = sorted(rng.choice(alive, nf, replace=False).tolist())
        zf = sae_encode(S, X, feats)
        print(f"L{l}: alive {len(alive)}/{SAE_M}, picked {feats}", flush=True)
        for j, f in enumerate(feats):
            uid = f"d.L{l}.f{f}+"
            units.append({"id": uid, "kind": "d", "layer": l, "index": int(f), "pole": 1, "freq": float(freq[f])})
            acts[uid] = zf[:, j]
        del X, zf
    # (e) bilinear units across the spectrum
    for li, l in enumerate(K.LAYERS):
        C = ck.C_real(l)
        w, Vv = np.linalg.eigh(C @ C.T)
        order = np.argsort(-w)
        n = 13 if li < 2 else 14
        edges = np.linspace(15, 768, n + 1).astype(int)
        ranks = [int(rng.integers(edges[i], edges[i + 1])) for i in range(n)]
        for r in ranks:
            u = Vv[:, order[r]]
            M = (u @ C).reshape(80, 80)
            Uu, Ss, Vt = np.linalg.svd(M)
            pole = int(rng.choice([1, -1]))
            uid = f"e.L{l}.u{r}{'+' if pole > 0 else '-'}"
            units.append({"id": uid, "kind": "e", "layer": l, "index": r, "pole": pole,
                          "out_energy": float(w[order[r]] / w.sum())})
            acts[uid] = pole * UN.act_b(Z[f"codes_{l}"], Uu[:, 0], Vt[0], float(Ss[0]), D0)
        del C
    for u in units:
        if u["kind"] in "abc":
            acts[u["id"]] = UN.unit_act(u, Z, defs, D0)
    print("rss", K.rss_gb(), flush=True)

    piece = UN.Pieces(K.tokenizer())
    judge = {k: [] for k in "abcde"}
    sim = {k: [] for k in "abcde"}
    key = {}
    sel = {}
    for u in units:
        uid = u["id"]
        v = acts[uid].reshape(nwin, K.WLEN)
        V1 = v[:, 1:]
        pos = V1.argmax(1) + 1
        mx = V1.max(1)
        wa = np.nonzero(A)[0]
        wa = wa[np.argsort(-mx[wa])][:N_TOP]
        wb = np.nonzero(B)[0]
        wbt = wb[np.argsort(-mx[wb])][:N_TOP]
        sel[uid] = [(int(w), int(pos[w])) for w in wa]
        cur = [W[w, pos[w]] for w in wa]
        u["boundary_share"] = float(np.mean([c in (0, 4) for c in cur]))
        u["max_all"] = float(V1.max())
        # simulation snippets
        snips = []
        for w in sorted(rng.choice(wbt, N_SIM, replace=False)):
            t = int(pos[w])
            o = int(rng.integers(4, SNIP))
            s0 = min(max(1, t - o), K.WLEN - SNIP)
            snips.append(("top", int(w), s0))
        for _ in range(N_SIM):
            w = int(rng.choice(wb))
            snips.append(("rand", w, int(rng.integers(1, K.WLEN - SNIP + 1))))
        order = rng.permutation(len(snips))
        snips = [snips[i] for i in order]
        lines = [f"### {uid}"]
        key[uid] = []
        for si, (tag, w, s0) in enumerate(snips):
            toks = W[w, s0:s0 + SNIP]
            lines.append(f"S{si}: " + " ".join(f"[{j}]{piece(t)}" for j, t in enumerate(toks)))
            key[uid].append({"tag": tag, "w": w, "s0": s0, "act": [float(x) for x in v[w, s0:s0 + SNIP]]})
        sim[u["kind"]].append("\n".join(lines))
    # judge files (heads: the most-attended key)
    attn = {}
    for l in K.LAYERS:
        need = sorted({w for u in units if u["kind"] == "c" and u["layer"] == l for w, _ in sel[u["id"]]})
        for b0 in range(0, len(need), 16):
            ws = need[b0:b0 + 16]
            out = ck.forward(W[ws], [l], want_probs=l)
            for r, w in enumerate(ws):
                attn[(l, w)] = out["probs"][r]
    for u in units:
        uid = u["id"]
        v = acts[uid].reshape(nwin, K.WLEN)
        lines = [f"### {uid}  (max {u['max_all']:.3g})"]
        for i, (w, t) in enumerate(sel[uid]):
            s = f"{i:2d} {v[w, t]:8.3g} | {UN.show(W, w, t, piece)}"
            if u["kind"] == "c":
                p = attn[(u["layer"], w)][u["index"], t, :t + 1]
                j = int(p.argmax())
                s += f"   <- attends {piece(W[w, j])!r} (-{t - j}, p {p[j] / 32768:.2f})"
            lines.append(s)
        judge[u["kind"]].append("\n".join(lines))
    for k in "abcde":
        (V2 / f"judge_{k}.md").write_text("\n\n".join(judge[k]) + "\n")
        (V2 / f"sim_{k}.md").write_text("\n\n".join(sim[k]) + "\n")
    json.dump(key, open(V2 / "key.json", "w"))
    json.dump({"units": units, "sel": sel}, open(V2 / "units.json", "w"), indent=1)
    np.savez(V2 / "acts_units.npz", **{u["id"]: acts[u["id"]].astype(np.float32) for u in units})
    print("done, rss", K.rss_gb())


if __name__ == "__main__":
    main()
