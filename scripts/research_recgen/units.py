"""The pilot's units, their activations, the judge's files and the judge-free proxies.

    run.sh scripts/research_recgen/units.py

Reads runs/recgen/acts_317449.npz (collect.py) and the final checkpoint's weights. Writes runs/recgen/units.json
(every unit's definition: kind, layer, pole, and for kind b the directions in units_b.npz), runs/recgen/judge_<kind>.md
(what the judge reads: split A only), runs/recgen/proxies.json (judge-free statistics over many more units).
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common as K  # noqa: E402

PER_LAYER_A, PER_LAYER_B = 15, 15
N_TOP, N_TAIL, TAIL_TO = 16, 8, 200
BEFORE, AFTER = 12, 3


def bilinear_units(ck, l, k):
    """The top k output directions u of C_real (D x F^2) at layer l and M_u's top singular pair for each."""
    C = ck.C_real(l)
    F = ck.cfg.F
    w, V = np.linalg.eigh(C @ C.T)                  # D x D
    order = np.argsort(-w)[:k]
    out = []
    for r, j in enumerate(order):
        u = V[:, j]
        M = (u @ C).reshape(F, F)
        U, S, Vt = np.linalg.svd(M)
        out.append({"rank": r, "out_energy": float(w[j] / w.sum()), "u": u, "a": U[:, 0], "b": Vt[0],
                    "sigma": float(S[0]), "sigma_share": float(S[0] ** 2 / (S ** 2).sum())})
    return out


def act_b(codes, a, b, sigma, D0):
    F = len(a)
    x = codes[:, :F].astype(np.float32) @ a.astype(np.float32)
    y = codes[:, F:].astype(np.float32) @ b.astype(np.float32)
    return np.sqrt(D0) * sigma * x * y


def unit_act(u, Z, defs_b=None, D0=768):
    """A unit's pole-signed activation over all rows of Z (the acts npz)."""
    l = u["layer"]
    if u["kind"] == "a":
        v = Z[f"codes_{l}"][:, u["index"]].astype(np.float32)
    elif u["kind"] == "b":
        d = defs_b[u["id"]]
        v = act_b(Z[f"codes_{l}"], d["a"], d["b"], d["sigma"], D0)
    else:
        v = Z[f"heads_{l}"][:, u["index"]].astype(np.float32)
    return v * u["pole"]


def top_contexts(v, nwin, mask_win, n_top=N_TOP, n_tail=N_TAIL, tail_to=TAIL_TO, seed=0):
    """(window, position, value) of the top contexts (one per window: its max over positions 1..63) among the
    windows mask_win selects, plus n_tail drawn from ranks n_top..tail_to."""
    V = v.reshape(nwin, K.WLEN)[:, 1:]
    pos = V.argmax(1) + 1
    mx = V.max(1)
    ws = np.nonzero(mask_win)[0]
    ws = ws[np.argsort(-mx[ws])]
    top = [(int(w), int(pos[w]), float(mx[w])) for w in ws[:n_top]]
    rng = np.random.default_rng(seed)
    tail_ix = np.sort(rng.choice(np.arange(n_top, min(tail_to, len(ws))), n_tail, replace=False))
    tail = [(int(ws[i]), int(pos[ws[i]]), float(mx[ws[i]]), int(i)) for i in tail_ix]
    return top, tail, ws[:tail_to], pos


class Pieces:
    def __init__(self, tok):
        self.tok, self.cache = tok, {}

    def __call__(self, i):
        i = int(i)
        if i not in self.cache:
            s = self.tok.decode([i]) if i != 0 else "<BOS>"
            self.cache[i] = s.replace("\n", "⏎").replace("\t", "⇥")
        return self.cache[i]


def show(W, w, t, piece):
    ids = W[w]
    left = "".join(piece(i) for i in ids[max(1, t - BEFORE):t])
    right = "".join(piece(i) for i in ids[t + 1:t + 1 + AFTER])
    return f"{left}[[{piece(ids[t])}]]{right}"


def main():
    Z = dict(np.load(K.OUT / "acts_317449.npz"))
    W, split = Z["windows"], Z["split"]
    nwin = len(W)
    A = split == 0
    ck = K.Ckpt(K.FINAL, max(K.LAYERS) + 1)
    D0, F, H = ck.cfg.D0, ck.cfg.F, ck.cfg.H
    rng = np.random.default_rng(2026)
    piece = Pieces(K.tokenizer())

    units, defs_b = [], {}
    for l in K.LAYERS:
        for i in rng.choice(2 * F, PER_LAYER_A, replace=False):
            half = "x" if i < F else "y"
            units.append({"id": f"a.L{l}.{half}{i % F}", "kind": "a", "layer": l, "index": int(i),
                          "pole": int(rng.choice([1, -1]))})
    for l in K.LAYERS:
        for d in bilinear_units(ck, l, PER_LAYER_B):
            uid = f"b.L{l}.u{d['rank']}"
            defs_b[uid] = d
            units.append({"id": uid, "kind": "b", "layer": l, "index": d["rank"], "pole": int(rng.choice([1, -1])),
                          "out_energy": d["out_energy"], "sigma": d["sigma"], "sigma_share": d["sigma_share"]})
    for l in K.LAYERS:
        for h in range(H):
            units.append({"id": f"c.L{l}.h{h}", "kind": "c", "layer": l, "index": h, "pole": 1})
    for u in units:
        for k in ("pole",):
            u[k] = int(u[k])
        u["pole_str"] = "+" if u["pole"] > 0 else "-"
        if u["kind"] != "c":
            u["id"] += u["pole_str"]
    for u in units:                                 # defs_b keyed by the id with its pole
        if u["kind"] == "b":
            defs_b[u["id"]] = defs_b.pop(u["id"][:-1])
    np.savez(K.OUT / "units_b.npz", **{f"{k}|{f}": v[f] for k, v in defs_b.items() for f in ("u", "a", "b")},
             **{f"{k}|sigma": np.array(v["sigma"]) for k, v in defs_b.items()})

    # head attention for the judge: the most-attended key of each shown context
    files = {"a": [], "b": [], "c": []}
    sel = {}
    for u in units:
        v = unit_act(u, Z, defs_b, D0)
        top, tail, ranked, pos = top_contexts(v, nwin, A)
        sel[u["id"]] = (top, tail)
        V = v.reshape(nwin, K.WLEN)
        cur = [W[w, pos[w]] for w in ranked]
        ids, cnt = np.unique(cur, return_counts=True)
        o = np.argsort(-cnt)[:6]
        u["top200_tokens"] = [[piece(ids[j]), int(cnt[j])] for j in o]
        u["top200_distinct"] = int(len(ids))
        allv = V[:, 1:][A]
        u["max"] = float(V[:, 1:][A].max())
        u["p99"] = float(np.quantile(allv, 0.99))
        u["median"] = float(np.median(allv))
    attn = {}
    for l in K.LAYERS:
        need = sorted({(w) for u in units if u["kind"] == "c" and u["layer"] == l
                       for (w, t, *_) in sel[u["id"]][0] + sel[u["id"]][1]})
        P = {}
        for b0 in range(0, len(need), 16):
            ws = need[b0:b0 + 16]
            out = ck.forward(W[ws], [l], want_probs=l)
            for r, w in enumerate(ws):
                P[w] = out["probs"][r]                # (H, T, T)
        attn[l] = P
    for u in units:
        top, tail = sel[u["id"]]
        lines = [f"### {u['id']}  (max {u['max']:.3g}, p99 {u['p99']:.3g}, median {u['median']:.3g}; "
                 f"top-200 current tokens: " + ", ".join(f"{p!r} {c}" for p, c in u["top200_tokens"])
                 + f"; {u['top200_distinct']} distinct)"]
        if u["kind"] == "b":
            lines[0] += f" [out energy {u['out_energy']:.3f}, sigma1 share {u['sigma_share']:.2f}]"
        for tag, rows in (("top", top), ("tail", tail)):
            for r in rows:
                w, t, val = r[0], r[1], r[2]
                rank = r[3] if len(r) > 3 else None
                s = f"{'T' if tag == 'top' else 'r' + str(rank):>4} {val:8.3g} | {show(W, w, t, piece)}"
                if u["kind"] == "c":
                    p = attn[u["layer"]][w][u["index"], t, :t + 1]
                    j = int(p.argmax())
                    s += f"   <- attends {piece(W[w, j])!r} (-{t - j}, p {p[j] / 32768:.2f})"
                lines.append(s)
        files[u["kind"]].append("\n".join(lines))
    for k, L in files.items():
        (K.OUT / f"judge_{k}.md").write_text("\n\n".join(L) + "\n")
    json.dump({"units": units, "sel": {k: {"top": v[0], "tail": v[1]} for k, v in sel.items()}},
              open(K.OUT / "units.json", "w"), indent=1)

    # judge-free proxies: current-token concentration of the top 100 (A) contexts, over many units
    prox = {}
    rngp = np.random.default_rng(7)

    def conc(v):
        Vv = v.reshape(nwin, K.WLEN)[:, 1:]
        pos = Vv.argmax(1) + 1
        mx = Vv.max(1)
        ws = np.nonzero(A)[0]
        ws = ws[np.argsort(-mx[ws])][:100]
        _, c = np.unique(W[ws, pos[ws]], return_counts=True)
        p = c / c.sum()
        return float(c.max() / c.sum()), float(np.exp(-(p * np.log(p)).sum()))

    for l in K.LAYERS:
        cd = Z[f"codes_{l}"].astype(np.float32)
        rows = {"raw": [], "random_dir": [], "eig_mode": [], "bilinear": []}
        for i in range(2 * F):
            for s in (1, -1):
                rows["raw"].append(conc(s * cd[:, i]))
        for _ in range(2 * F):
            half = rngp.integers(2)
            r = rngp.standard_normal(F)
            r /= np.linalg.norm(r)
            v = cd[:, half * F:(half + 1) * F] @ r.astype(np.float32)
            for s in (1, -1):
                rows["random_dir"].append(conc(s * v))
        T3 = ck.C_real(l).reshape(-1, F, F)
        for half, G in ((0, np.einsum("dij,dkj->ik", T3, T3)), (1, np.einsum("dij,dik->jk", T3, T3))):
            w_, V_ = np.linalg.eigh(G)
            for j in np.argsort(-w_)[:20]:
                v = cd[:, half * F:(half + 1) * F] @ V_[:, j].astype(np.float32)
                for s in (1, -1):
                    rows["eig_mode"].append(conc(s * v))
        for d in bilinear_units(ck, l, 40):
            v = act_b(cd, d["a"], d["b"], d["sigma"], D0)
            for s in (1, -1):
                rows["bilinear"].append(conc(s * v))
        prox[l] = {k: {"n": len(r), "top1_share_mean": float(np.mean([x[0] for x in r])),
                       "top1_share_median": float(np.median([x[0] for x in r])),
                       "eff_tokens_median": float(np.median([x[1] for x in r])),
                       "share_ge_0.5": float(np.mean([x[0] >= 0.5 for x in r]))} for k, r in rows.items()}
        print(l, json.dumps(prox[l]), flush=True)
    json.dump(prox, open(K.OUT / "proxies.json", "w"), indent=1)
    print("rss", K.rss_gb())


if __name__ == "__main__":
    main()
