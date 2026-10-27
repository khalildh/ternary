"""Score the judge's explanations on the held-out split B (docs/recursive_generalization.md "Pre-registered protocol").

    run.sh scripts/research_recgen/score.py

Per unit: positives = its 50 top B contexts (one per window), negatives = 1000 random scored B positions (one fixed
draw for all units); recall, fpr, balanced accuracy of the union of its jobs' predicates, each job's coverage of the
positives, the verdict (win / tie / lose), the pre-registered class (the judge's, moved to unexplained on a loss) and
an exploratory B-based class (the jobs covering >= 15% of the positives). Writes runs/recgen/scores.json and prints
the counts with 95% Wilson intervals.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common as K  # noqa: E402
import units as UN  # noqa: E402
from explanations import E  # noqa: E402

N_POS, N_NEG, COVER = 50, 1000, 0.15
WIN_BA, WIN_REC, LOSE_BA = 0.75, 0.5, 0.6
CLASSES = ["one", "related", "unrelated", "unexplained"]


class Ctx:
    def __init__(self, pieces, t):
        self.p, self.t = pieces, t
        self.cur = pieces[t]
        self.nxt = pieces[t + 1] if t + 1 < len(pieces) else ""

    def prev(self, k=1):
        return self.p[self.t - k] if self.t - k >= 0 else ""

    def left(self, n):
        return "".join(self.p[max(0, self.t - n):self.t])


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main():
    Z = dict(np.load(K.OUT / "acts_317449.npz"))
    W, split = Z["windows"], Z["split"]
    nwin = len(W)
    B = split == 1
    meta = json.load(open(K.OUT / "units.json"))
    units = meta["units"]
    nb = np.load(K.OUT / "units_b.npz")
    defs_b = {}
    for k in nb.files:
        uid, f = k.split("|")
        defs_b.setdefault(uid, {})[f] = nb[k]
    for d in defs_b.values():
        d["sigma"] = float(d["sigma"])
    piece = UN.Pieces(K.tokenizer())
    pieces = {}

    def pw(w):
        if w not in pieces:
            pieces[w] = [piece(i) for i in W[w]]
        return pieces[w]

    rng = np.random.default_rng(99)
    bw = np.nonzero(B)[0]
    neg = [(int(rng.choice(bw)), int(rng.integers(1, K.WLEN))) for _ in range(N_NEG)]
    out = []
    for u in units:
        uid = u["id"]
        ex = E[uid]
        v = UN.unit_act(u, Z, defs_b, 768).reshape(nwin, K.WLEN)[:, 1:]
        pos_t = v.argmax(1) + 1
        mx = v.max(1)
        ws = bw[np.argsort(-mx[bw])][:N_POS]
        pos = [(int(w), int(pos_t[w])) for w in ws]
        jobs = ex["jobs"]
        jp = np.array([[bool(f(Ctx(pw(w), t))) for _, f in jobs] for w, t in pos])
        jn = np.array([[bool(f(Ctx(pw(w), t))) for _, f in jobs] for w, t in neg])
        rec = float(jp.any(1).mean())
        fpr = float(jn.any(1).mean())
        ba = (rec + 1 - fpr) / 2
        verdict = "win" if ba >= WIN_BA and rec >= WIN_REC else ("lose" if ba < LOSE_BA else "tie")
        cov = [float(c) for c in jp.mean(0)]
        prereg = ex["cls"] if verdict != "lose" else "unexplained"
        big = [i for i, c in enumerate(cov) if c >= COVER]
        if verdict == "lose" or not big:
            bcls = "unexplained"
        elif len(big) == 1:
            bcls = "one"
        else:
            bcls = ex["rel"]
        out.append({"id": uid, "kind": u["kind"], "layer": u["layer"], "judge": ex["cls"], "axis": ex["axis"],
                    "root": ex["root"], "recall": rec, "fpr": fpr, "ba": ba, "verdict": verdict, "prereg": prereg,
                    "bclass": bcls, "jobs": [{"desc": d, "cover": c, "fpr": float(jn[:, i].mean())}
                                             for i, ((d, _), c) in enumerate(zip(jobs, cov))]})
    json.dump(out, open(K.OUT / "scores.json", "w"), indent=1)
    summary = {}
    for kind in ("a", "b", "c"):
        rows = [r for r in out if r["kind"] == kind]
        n = len(rows)
        s = {"n": n}
        for col in ("judge", "prereg", "bclass"):
            s[col] = {c: [sum(r[col] == c for r in rows), *wilson(sum(r[col] == c for r in rows), n)] for c in CLASSES}
        s["verdicts"] = {v: sum(r["verdict"] == v for r in rows) for v in ("win", "tie", "lose")}
        s["ba_median"] = float(np.median([r["ba"] for r in rows]))
        s["by_layer"] = {l: {c: sum(r["prereg"] == c for r in rows if r["layer"] == l) for c in CLASSES} for l in K.LAYERS}
        summary[kind] = s
        print(f"\n== kind {kind} (n={n}) verdicts {s['verdicts']} median BA {s['ba_median']:.2f}")
        for col in ("judge", "prereg", "bclass"):
            print(f"  {col:7s} " + "  ".join(f"{c} {s[col][c][0]} [{s[col][c][1]:.2f},{s[col][c][2]:.2f}]" for c in CLASSES))
        print("  by layer (prereg):", s["by_layer"])
    json.dump(summary, open(K.OUT / "summary.json", "w"), indent=1)
    for r in out:
        js = "; ".join(f"{j['desc']} {j['cover']:.2f}/{j['fpr']:.2f}" for j in r["jobs"])
        print(f"{r['id']:12s} judge {r['judge']:11s} B {r['verdict']:4s} rec {r['recall']:.2f} fpr {r['fpr']:.2f} "
              f"BA {r['ba']:.2f} -> {r['prereg']:11s} | bcls {r['bclass']:11s} | {js}")


if __name__ == "__main__":
    main()
