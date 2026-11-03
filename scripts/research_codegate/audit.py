"""The blind interpretability audit of the code-gate retrofit (docs/next_pretraining.md "Sparse gate on the FFN codes",
"Blind audit"): raw FFN code coordinates of two retrofit arms (runs/codegate-retro/none and polyramp, both from
runs/codegate-ab/base/step_14649), judged under PR #162's v2 protocol (docs/recursive_generalization.md "Follow-up":
20 top contexts per unit on split A, labelled jobs, the 16 / 20 and 3 / 20 thresholds, blind token-level simulation of
8 split-B snippets, a unit failing simulation below detection AUROC 0.75 counted unexplained).

    scripts/research_recgen/run.sh scripts/research_codegate/audit.py collect ARM ...   # codes of the audited layers
    scripts/research_recgen/run.sh scripts/research_codegate/audit.py units             # the blind files
    scripts/research_recgen/run.sh scripts/research_codegate/audit.py score             # unblind and score

Blinding: `units` draws the same number of (layer, coordinate, pole) units per arm and layer, the same way, shuffles
all of them together and names them U000.. . judge.md / sim.md carry only those names and the tokens (activations as
a share of the unit's maximum, no layer); the arm, layer and coordinate of each name are in blind.json and the true
snippet activations in key.json, read only by `score`. The judge's explanations (audit_explanations.py) and
predictions (audit_pred.txt) are written from judge.md / sim.md and committed before `score` runs.

Python, not tern: it reuses the integer reference forward of scripts/research_codegate/proxy.py and the v2 tooling
of scripts/research_recgen/ (numpy), as the earlier audit did.
"""

import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "research_recgen"))
import proxy as PX  # noqa: E402
from ternary.paths import DATA, RUNS  # noqa: E402
from ternary.tokens import BOS, Tokenizer  # noqa: E402

RETRO = RUNS / "codegate-retro"
OUT = RUNS / "codegate-audit"
STEP = "step_04883"
ARMS = ["none", "polyramp"]
LAYERS = [1, 3, 5]                 # of 6: the spread of the earlier audit's 2 / 6 / 10 of 12
PER_LAYER = 16                     # units per arm and layer
NWIN = 4096
VALID = DATA / "next-pile" / "valid.bin"
WLEN = PX.WLEN
N_TOP, SNIP, N_SIM = 20, 14, 4
BEFORE, AFTER = 12, 3
FAIL_AUC = 0.75
CLASSES = ["one", "related", "unrelated", "unexplained"]
END = 4                            # <|end|>


def doc_split(n=NWIN):
    """scripts/research_recgen/v2_units.py doc_split on this corpus: windows as proxy.windows(VALID, n, seed 0); a
    window is B if all its documents hash into B (30%), A if none do, else dropped (-1)."""
    v = np.memmap(VALID, dtype=np.uint32, mode="r")
    L = WLEN - 1
    rng = np.random.default_rng(0)
    starts = np.sort(rng.choice(len(v) // L, n, replace=False)) * L
    zeros = np.flatnonzero(np.asarray(v) == 0)
    d0 = np.searchsorted(zeros, starts, side="left")
    d1 = np.searchsorted(zeros, starts + L - 1, side="left")
    inB = lambda d: ((d.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(1 << 32)) / float(1 << 32) < 0.3  # noqa: E731
    split = np.full(n, -1, np.int8)
    for w in range(n):
        b = inB(np.arange(d0[w], d1[w] + 1))
        split[w] = 1 if b.all() else 0 if not b.any() else -1
    return split


def collect(arm):
    ck = PX.Ckpt(RETRO / arm / STEP)
    W = PX.windows(VALID, NWIN, 0)
    F = ck.cfg.F
    acts = {l: np.empty((NWIN * WLEN, 2 * F), np.float32) for l in LAYERS}
    for i0 in range(0, NWIN, 32):
        part = ck.codes(W[i0:i0 + 32])
        for l in LAYERS:
            a = part[l][0]
            acts[l][i0 * WLEN:i0 * WLEN + len(a)] = a
        if i0 % 512 == 0:
            print(arm, i0, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"acts_{arm}.npz", windows=W, **{f"codes_{l}": acts[l] for l in LAYERS})
    print("wrote", OUT / f"acts_{arm}.npz")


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


def units():
    split = doc_split()
    A, B = split == 0, split == 1
    print("windows A / B / dropped:", A.sum(), B.sum(), (split == -1).sum(), flush=True)
    piece = Pieces(Tokenizer(RETRO / "none" / "tokenizer.json"))
    rng = np.random.default_rng(2028)
    pool = []                                       # (arm, layer, index, pole, act)
    W = None
    for arm in ARMS:
        Z = np.load(OUT / f"acts_{arm}.npz")
        W = Z["windows"] if W is None else W
        assert (W == Z["windows"]).all()
        for l in LAYERS:
            cd = Z[f"codes_{l}"]
            F2 = cd.shape[1]
            cand = []
            for i in range(F2):
                for s in (1, -1):
                    mx = (s * cd[:, i]).reshape(NWIN, WLEN)[:, 1:].max(1)
                    if (mx[A] > 0).sum() >= N_TOP and (mx[B] > 0).sum() >= N_TOP:
                        cand.append((i, s))
            pick = sorted(rng.choice(len(cand), PER_LAYER, replace=False))
            print(f"{arm} L{l}: {len(cand)} of {2 * F2} poles active", flush=True)
            for j in pick:
                i, s = cand[j]
                pool.append((arm, l, int(i), int(s), (s * cd[:, i]).astype(np.float32)))
        del Z
    order = rng.permutation(len(pool))
    blind, judge, sim, key, acts = {}, [], [], {}, {}
    for n, k in enumerate(order):
        arm, l, i, s, v = pool[k]
        uid = f"U{n:03d}"
        acts[uid] = v
        V1 = v.reshape(NWIN, WLEN)[:, 1:]
        pos = V1.argmax(1) + 1
        mx = V1.max(1)
        wa = np.nonzero(A)[0]
        wa = wa[np.argsort(-mx[wa], kind="stable")][:N_TOP]
        wb = np.nonzero(B)[0]
        wbt = wb[np.argsort(-mx[wb], kind="stable")][:N_TOP]
        top = float(V1.max())
        cur = [W[w, pos[w]] for w in wa]
        blind[uid] = {"arm": arm, "layer": l, "index": i, "pole": s, "max_all": top,
                      "boundary_share": float(np.mean([c in (BOS, END) for c in cur])),
                      "sel": [(int(w), int(pos[w])) for w in wa]}
        lines = [f"### {uid}"]
        for r, w in enumerate(wa):
            lines.append(f"{r:2d} {v.reshape(NWIN, WLEN)[w, pos[w]] / top:5.2f} | {show(W, w, pos[w], piece)}")
        judge.append("\n".join(lines))
        snips = []
        for w in sorted(rng.choice(wbt, N_SIM, replace=False)):
            t = int(pos[w])
            o = int(rng.integers(4, SNIP))
            snips.append(("top", int(w), min(max(1, t - o), WLEN - SNIP)))
        for _ in range(N_SIM):
            snips.append(("rand", int(rng.choice(wb)), int(rng.integers(1, WLEN - SNIP + 1))))
        snips = [snips[j] for j in rng.permutation(len(snips))]
        lines = [f"### {uid}"]
        key[uid] = []
        vv = v.reshape(NWIN, WLEN)
        for si, (tag, w, s0) in enumerate(snips):
            lines.append(f"S{si}: " + " ".join(f"[{j}]{piece(t)}" for j, t in enumerate(W[w, s0:s0 + SNIP])))
            key[uid].append({"tag": tag, "w": w, "s0": s0, "act": [float(x) for x in vv[w, s0:s0 + SNIP]]})
        sim.append("\n".join(lines))
    (OUT / "judge.md").write_text("\n\n".join(judge) + "\n")
    (OUT / "sim.md").write_text("\n\n".join(sim) + "\n")
    json.dump(key, open(OUT / "key.json", "w"))
    json.dump(blind, open(OUT / "blind.json", "w"), indent=1)
    np.savez(OUT / "acts_units.npz", **acts)
    print(f"{len(blind)} units written (judge.md, sim.md); the arms are in blind.json")


# ------------------------------------------------------------------ scoring (after the judge's files are committed)

def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def newcombe(k1, n1, k2, n2):
    """95% interval of p1 - p2 (Newcombe's hybrid score method, from the two Wilson intervals)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return (d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


def fisher_two_sided(k1, n1, k2, n2):
    from math import comb
    K, N = k1 + k2, n1 + n2
    pr = lambda k: comb(n1, k) * comb(n2, K - k) / comb(N, K)  # noqa: E731
    p0 = pr(k1)
    return float(sum(pr(k) for k in range(max(0, K - n2), min(n1, K) + 1) if pr(k) <= p0 * (1 + 1e-9)))


def label_class(x):
    from collections import Counter
    c = Counter(ch for ch in x["labels"] if ch != ".")
    big = {k: v for k, v in c.items() if v >= 3}
    if c and max(c.values()) >= 16 and len(big) == 1:
        return "one"
    if len(big) >= 2 and sum(big.values()) >= 16:
        return x["rel"]
    return "unexplained"


def read_preds(path):
    P, uid = {}, None
    for line in Path(path).read_text().splitlines():
        if line.startswith("### "):
            uid = line[4:].strip()
            P[uid] = {}
        elif line.startswith("S") and uid:
            s, rest = line.split(":", 1)
            P[uid][int(s[1:])] = {int(a): float(b) for a, b in re.findall(r"(\d+)=(\d+(?:\.\d+)?)", rest)}
    return P


def auroc(pos, neg):
    return float(np.mean([1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg]))


def score():
    from audit_explanations import X
    key = json.load(open(OUT / "key.json"))
    blind = json.load(open(OUT / "blind.json"))
    P = read_preds(HERE / "audit_pred.txt")
    acts = np.load(OUT / "acts_units.npz")
    W = np.load(OUT / f"acts_{ARMS[0]}.npz")["windows"]
    rows = []
    for uid, b in sorted(blind.items()):
        x = X[uid]
        pred, true, top_s, rnd_s = [], [], [], []
        for si, s in enumerate(key[uid]):
            pp = [P.get(uid, {}).get(si, {}).get(j, 0.0) for j in range(len(s["act"]))]
            pred += pp
            true += [max(0.0, a) for a in s["act"]]
            (top_s if s["tag"] == "top" else rnd_s).append(max(pp))
        pred, true = np.array(pred), np.array(true)
        corr = float(np.corrcoef(pred, true)[0, 1]) if pred.std() > 0 and true.std() > 0 else 0.0
        auc = auroc(top_s, rnd_s)
        lab = label_class(x)
        prox = PX.conc(acts[uid], W, NWIN)
        rows.append({"id": uid, **{k: b[k] for k in ("arm", "layer", "index", "pole")}, "label_class": lab,
                     "sim_corr": corr, "sim_auc": auc, "class": lab if auc >= FAIL_AUC else "unexplained",
                     "boundary": b["boundary_share"] >= 0.5 or "boundary" in x.get("note", ""),
                     "top1_share": prox[0], "eff_tokens": prox[1], "jobs": x["jobs"], "labels": x["labels"]})
    json.dump(rows, open(OUT / "scores.json", "w"), indent=1)
    summ = {}
    for arm in ARMS:
        R = [r for r in rows if r["arm"] == arm and not r["boundary"]]
        n = len(R)
        cnt = {c: sum(r["class"] == c for r in R) for c in CLASSES}
        lab = {c: sum(r["label_class"] == c for r in R) for c in CLASSES}
        s = {"n": n, "boundary": sum(r["boundary"] for r in rows if r["arm"] == arm),
             "counts": {c: [cnt[c], *wilson(cnt[c], n)] for c in CLASSES}, "label_counts": lab,
             "corr_mean": float(np.mean([r["sim_corr"] for r in R])), "auc_mean": float(np.mean([r["sim_auc"] for r in R])),
             "fails": sum(r["sim_auc"] < FAIL_AUC for r in R),
             "top1_share_mean": float(np.mean([r["top1_share"] for r in R])),
             "eff_tokens_median": float(np.median([r["eff_tokens"] for r in R])),
             "per_layer": {l: {c: sum(r["class"] == c for r in R if r["layer"] == l) for c in CLASSES} for l in LAYERS}}
        summ[arm] = s
        print(f"{arm:9s} n {n:2d} (boundary {s['boundary']})  " + "  ".join(
            f"{c} {cnt[c]:2d} {100 * cnt[c] / n:3.0f}% [{100 * s['counts'][c][1]:.0f}-{100 * s['counts'][c][2]:.0f}]"
            for c in CLASSES) + f"  corr {s['corr_mean']:.2f} auc {s['auc_mean']:.2f} fails {s['fails']}"
            f"  top1 {s['top1_share_mean']:.3f} eff {s['eff_tokens_median']:.1f}  labels {lab}  per layer {s['per_layer']}")
    a, b = summ[ARMS[1]], summ[ARMS[0]]
    for c in ("one", "clean"):
        k = (lambda s: s["counts"]["one"][0]) if c == "one" else (lambda s: s["counts"]["one"][0] + s["counts"]["related"][0])
        d = newcombe(k(a), a["n"], k(b), b["n"])
        p = fisher_two_sided(k(a), a["n"], k(b), b["n"])
        summ[f"diff_{c}"] = {"diff": k(a) / a["n"] - k(b) / b["n"], "ci": d, "fisher_p": p}
        print(f"{ARMS[1]} - {ARMS[0]}, {c}: {100 * (k(a) / a['n'] - k(b) / b['n']):+.0f} pts "
              f"[{100 * d[0]:+.0f}, {100 * d[1]:+.0f}], Fisher p {p:.3g}")
    json.dump(summ, open(OUT / "summary.json", "w"), indent=1)
    for r in rows:
        print(f"{r['id']} {r['arm']:9s} L{r['layer']} x{r['index']:<3d}{'+' if r['pole'] > 0 else '-'} "
              f"{r['label_class']:11s} corr {r['sim_corr']:5.2f} auc {r['sim_auc']:.2f} -> {r['class']:11s} "
              f"top1 {r['top1_share']:.2f}{' BOUNDARY' if r['boundary'] else ''}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "collect":
        for arm in sys.argv[2:] or ARMS:
            collect(arm)
    elif cmd == "units":
        units()
    elif cmd == "score":
        score()
