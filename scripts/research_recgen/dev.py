"""Development traces of the multi-job units (docs/recursive_generalization.md "Development").

    run.sh scripts/research_recgen/dev.py

Reads runs/recgen/acts_<step>_dev.npz (collect.py --subset dev: 1024 fixed B windows at every kept checkpoint), the
units and the judge's explanations. A unit's activation at step s: a raw coordinate keeps its index; a bilinear unit
keeps the final checkpoint's directions (u, a_1, b_1) applied to step s's codes; the match is checked by the Pearson
correlation of the step's activations with the final's over every dev position, and, for a bilinear unit, by the best
correlation among step s's own top-20 bilinear units of that layer (recomputed from its C).

A job's contexts: the dev positions in the final's top 1% (pole-signed) that the job's predicate accepts. Its strength
at step s: the mean z-score (against all dev positions at step s) of the step's activation there. Its rise: the
first kept step at which it reaches half its final strength. Writes runs/recgen/dev.json and a table.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common as K  # noqa: E402
import units as UN  # noqa: E402
from explanations import E  # noqa: E402
from score import Ctx  # noqa: E402

TOP = 0.01
MIN_CTX = 5
OWN = 20


class CView:
    """Just C_real of a checkpoint's layers (what bilinear_units reads), loaded per call."""

    def __init__(self, step):
        self.d = K.RUN / f"step_{step}"
        self.cfg = type("C", (), {"F": 80})

    def C_real(self, l):
        from tern import intref_hybrid as IH
        W8 = IH.w8(np.load(self.d / f"{l}.C.npy").astype(np.int64)).astype(np.float64)
        return W8 * (np.load(self.d / f"{l}.C.e.npy").astype(np.float64)[:, None] / 2.0 ** 32)


def main():
    scores = {r["id"]: r for r in json.load(open(K.OUT / "scores.json"))}
    meta = json.load(open(K.OUT / "units.json"))
    units = [u for u in meta["units"] if u["kind"] in ("a", "b") and scores[u["id"]]["prereg"] in ("related", "unrelated")]
    nb = np.load(K.OUT / "units_b.npz")
    defs_b = {}
    for k in nb.files:
        uid, f = k.split("|")
        defs_b.setdefault(uid, {})[f] = nb[k]
    for d in defs_b.values():
        d["sigma"] = float(d["sigma"])
    acts = {s: dict(np.load(K.OUT / f"acts_{s}_dev.npz")) for s in K.STEPS}
    W = acts[K.FINAL]["windows"]
    nwin = len(W)
    piece = UN.Pieces(K.tokenizer())
    P = [[piece(i) for i in w] for w in W]
    valid = np.ones((nwin, K.WLEN), bool)
    valid[:, 0] = False
    valid = valid.reshape(-1)
    # matched bilinear units per step and layer (the step's own top-40), only for the layers needed
    own = {}
    need_b = sorted({u["layer"] for u in units if u["kind"] == "b"})
    for s in K.STEPS:
        ck = CView(s)
        for l in need_b:
            cd = acts[s][f"codes_{l}"]
            own[(s, l)] = [UN.act_b(cd, d["a"], d["b"], d["sigma"], 768) for d in UN.bilinear_units(ck, l, OWN)]
        print("own units", s, K.rss_gb(), flush=True)
    out = []
    for u in units:
        ex = E[u["id"]]
        fin = UN.unit_act(u, acts[K.FINAL], defs_b, 768)
        thr = np.quantile(fin[valid], 1 - TOP)
        hi = np.nonzero(valid & (fin >= thr))[0]
        jobs = []
        for d, f in ex["jobs"]:
            ix = [i for i in hi if f(Ctx(P[i // K.WLEN], i % K.WLEN))]
            jobs.append({"desc": d, "n": len(ix), "ix": ix, "z": []})
        corr, match = [], []
        for s in K.STEPS:
            a = UN.unit_act(u, acts[s], defs_b, 768)
            m, sd = a[valid].mean(), a[valid].std() + 1e-12
            for j in jobs:
                j["z"].append(float(((a[j["ix"]] - m) / sd).mean()) if j["n"] >= MIN_CTX else None)
            corr.append(float(np.corrcoef(a[valid], fin[valid])[0, 1]))
            if u["kind"] == "b":
                cs = [abs(float(np.corrcoef(o[valid], fin[valid])[0, 1])) for o in own[(s, u["layer"])]]
                match.append([int(np.argmax(cs)), float(max(cs))])
        for j in jobs:
            del j["ix"]
            z = j["z"]
            if z[-1] is None or z[-1] <= 0:
                j["rise"] = None
                continue
            j["rise"] = next(K.STEPS[i] for i, v in enumerate(z) if v is not None and v >= 0.5 * z[-1])
        root = ex["root"]
        rj = next((j for j in jobs if j["desc"] == root), None)
        others = [j for j in jobs if j is not rj and j["n"] >= MIN_CTX and j["rise"] is not None]
        if rj is None or rj["rise"] is None or not others:
            pred = "n/a"
        else:
            later = [K.STEPS.index(j["rise"]) - K.STEPS.index(rj["rise"]) for j in others]
            first_both = rj["rise"] == K.STEPS[0] and all(j["rise"] == K.STEPS[0] for j in others)
            pred = "uninformative (all at the first checkpoint)" if first_both else (
                "supports (root first)" if all(d > 0 for d in later) else
                "ties" if all(d >= 0 for d in later) else "contradicts (a branch first)")
        out.append({"id": u["id"], "kind": u["kind"], "class": scores[u["id"]]["prereg"], "root": root, "jobs": jobs,
                    "corr_with_final": corr, "matched": match, "prediction": pred})
        print(f"\n{u['id']} ({scores[u['id']]['prereg']}; root: {root}) -> {pred}")
        print("   corr w/ final: " + " ".join(f"{c:.2f}" for c in corr))
        if match:
            print("   best own-unit |corr|: " + " ".join(f"{m[1]:.2f}" for m in match))
        for j in jobs:
            zs = " ".join("  -  " if v is None else f"{v:5.2f}" for v in j["z"])
            print(f"   {j['desc'][:48]:48s} n={j['n']:3d} rise={j['rise']} | {zs}")
    json.dump({"steps": K.STEPS, "units": out}, open(K.OUT / "dev.json", "w"), indent=1)
    print("rss", K.rss_gb())


if __name__ == "__main__":
    main()
