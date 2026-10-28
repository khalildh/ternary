"""Score the v2 protocol (docs/recursive_generalization.md "Follow-up"): classes from the judge's labels, the blind
simulation against the key, the Goodfire-comparable table with Wilson intervals, clean rate vs bilinear rank.

    run.sh scripts/research_recgen/v2_score.py
"""

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common as K  # noqa: E402
from explanations_v2 import X  # noqa: E402

V2 = K.OUT / "v2"
PRED = Path(__file__).parent / "v2_pred"
FAIL_AUC = 0.75
CLASSES = ["one", "related", "unrelated", "unexplained"]
NAMES = {"a": "raw code coordinates", "b": "top bilinear units (top 15 output directions)", "c": "attention heads",
         "d": "TopK SAE features on the codes", "e": "bilinear units across the spectrum (ranks 15-767)"}


def label_class(x):
    c = Counter(l for l in x["labels"] if l != ".")
    big = {k: v for k, v in c.items() if v >= 3}
    if c and max(c.values()) >= 16 and len(big) == 1:
        return "one"
    if len(big) >= 2 and sum(big.values()) >= 16:
        return x["rel"]
    return "unexplained"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def read_preds():
    P = {}
    for f in sorted(PRED.glob("pred_*.txt")):
        uid = None
        for line in f.read_text().splitlines():
            if line.startswith("### "):
                uid = line[4:].strip()
                P[uid] = {}
            elif line.startswith("S") and uid:
                s, rest = line.split(":", 1)
                P[uid][int(s[1:])] = {int(a): float(b) for a, b in re.findall(r"(\d+)=(\d+(?:\.\d+)?)", rest)}
    return P


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    return float(np.mean([1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg]))


def main():
    key = json.load(open(V2 / "key.json"))
    meta = json.load(open(V2 / "units.json"))
    units = meta["units"]
    P = read_preds()
    rows = []
    for u in units:
        uid = u["id"]
        x = X[uid]
        snips = key[uid]
        pred, true, top_s, rnd_s = [], [], [], []
        for si, s in enumerate(snips):
            pp = [P.get(uid, {}).get(si, {}).get(j, 0.0) for j in range(len(s["act"]))]
            tt = s["act"] if u["kind"] == "c" else [max(0.0, a) for a in s["act"]]
            pred += pp
            true += tt
            (top_s if s["tag"] == "top" else rnd_s).append(max(pp))
        pred, true = np.array(pred), np.array(true)
        corr = float(np.corrcoef(pred, true)[0, 1]) if pred.std() > 0 and true.std() > 0 else 0.0
        auc = auroc(top_s, rnd_s)
        lab = label_class(x)
        boundary = u.get("boundary_share", 0) >= 0.5 or "boundary" in x.get("note", "")
        final = lab if auc >= FAIL_AUC else "unexplained"
        rank = u["index"] if u["kind"] in "be" else None
        rows.append({"id": uid, "kind": u["kind"], "layer": u["layer"], "rank": rank, "label_class": lab,
                     "sim_corr": corr, "sim_auc": auc, "class": final, "boundary": bool(boundary),
                     "artifact": "artifact" in x.get("note", ""), "axis": x["axis"],
                     "jobs": x["jobs"], "labels": x["labels"]})
    json.dump(rows, open(V2 / "scores_v2.json", "w"), indent=1)
    summ = {}
    print(f"{'kind':4s} {'n':>3s}  " + "  ".join(f"{c:>22s}" for c in CLASSES) + "   corr  AUC  fail  (labels only)")
    for k in "abcde":
        R = [r for r in rows if r["kind"] == k and not r["boundary"]]
        n = len(R)
        cnt = {c: sum(r["class"] == c for r in R) for c in CLASSES}
        lab = {c: sum(r["label_class"] == c for r in R) for c in CLASSES}
        s = {"n": n, "boundary": sum(r["boundary"] for r in rows if r["kind"] == k),
             "counts": {c: [cnt[c], *wilson(cnt[c], n)] for c in CLASSES}, "label_counts": lab,
             "corr_mean": float(np.mean([r["sim_corr"] for r in R])), "corr_median": float(np.median([r["sim_corr"] for r in R])),
             "auc_mean": float(np.nanmean([r["sim_auc"] for r in R])),
             "fails": sum(r["sim_auc"] < FAIL_AUC for r in R),
             "corr_one": float(np.mean([r["sim_corr"] for r in R if r["label_class"] == "one"] or [np.nan]))}
        summ[k] = s
        print(f"{k:4s} {n:3d}  " + "  ".join(f"{cnt[c]:3d} {100*cnt[c]/n:3.0f}% [{100*s['counts'][c][1]:2.0f}-{100*s['counts'][c][2]:3.0f}%]"
                                          for c in CLASSES)
              + f"   {s['corr_mean']:.2f}  {s['auc_mean']:.2f}  {s['fails']:2d}   {lab}")
    # bilinear clean rate vs rank (b: ranks 0-14; e: 15-767)
    bins = [(0, 15), (15, 100), (100, 300), (300, 768)]
    rk = []
    for lo, hi in bins:
        R = [r for r in rows if r["kind"] in "be" and not r["boundary"] and lo <= r["rank"] < hi]
        clean = sum(r["class"] in ("one", "related") for r in R)
        rk.append({"ranks": [lo, hi - 1], "n": len(R), "clean": clean, "ci": wilson(clean, len(R)),
                   "corr_mean": float(np.mean([r["sim_corr"] for r in R])) if R else None})
        print(f"bilinear ranks {lo:3d}-{hi - 1:3d}: n {len(R):2d}, one+related {clean:2d} "
              f"[{100*rk[-1]['ci'][0]:.0f}-{100*rk[-1]['ci'][1]:.0f}%], mean corr {rk[-1]['corr_mean']:.2f}")
    summ["rank_bins"] = rk
    json.dump(summ, open(V2 / "summary_v2.json", "w"), indent=1)
    for r in rows:
        print(f"{r['id']:13s} {r['label_class']:11s} corr {r['sim_corr']:5.2f} auc {r['sim_auc']:.2f} -> {r['class']:11s}"
              f"{' BOUNDARY' if r['boundary'] else ''}{' artifact' if r['artifact'] else ''}")


if __name__ == "__main__":
    main()
