"""lens/explain.py's audit protocol on the v2 subset: the committed test texts (v2_audit_tests.py) through the exact
forward, each text's share = its largest pole-signed activation (BOS excluded) over the unit's maximum on the 4096
windows, scored by lens/explain.py's own `report` (STRONG 0.30, separation, wins / ties / loses).

    run.sh scripts/research_recgen/v2_audit.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import common as K  # noqa: E402
import units as UN  # noqa: E402
import v2_units as V  # noqa: E402
from lens.explain import report  # noqa: E402
from v2_audit_tests import T  # noqa: E402


def main():
    meta = {u["id"]: u for u in json.load(open(V.V2 / "units.json"))["units"]}
    nb = np.load(K.OUT / "units_b.npz")
    defs_b = {}
    for k in nb.files:
        uid, f = k.split("|")
        defs_b.setdefault(uid, {})[f] = nb[k]
    for d in defs_b.values():
        d["sigma"] = float(d["sigma"])
    ck = K.Ckpt(K.FINAL, max(K.LAYERS) + 1)
    tok = K.tokenizer()
    sae = {l: dict(np.load(V.V2 / f"sae_L{l}.npz")) for l in K.LAYERS}
    edef = {}
    for uid in T:
        u = meta[uid]
        if u["kind"] == "e":
            C = ck.C_real(u["layer"])
            w, Vv = np.linalg.eigh(C @ C.T)
            uu = Vv[:, np.argsort(-w)[u["index"]]]
            Uu, Ss, Vt = np.linalg.svd((uu @ C).reshape(80, 80))
            edef[uid] = (Uu[:, 0], Vt[0], float(Ss[0]))

    def act(u, out):
        l = u["layer"]
        cd = out[l]["codes"]
        if u["kind"] == "a":
            v = cd[:, u["index"]]
        elif u["kind"] == "b":
            d = defs_b[u["id"]]
            v = UN.act_b(cd, d["a"], d["b"], d["sigma"], 768)
        elif u["kind"] == "c":
            O = out[l]["O"].astype(np.float64).reshape(-1, 8, 96) / 65536.0
            v = np.sqrt((O ** 2).sum(-1))[:, u["index"]]
        elif u["kind"] == "d":
            v = V.sae_encode(sae[l], cd.astype(np.float32), [u["index"]])[:, 0]
        else:
            a, b, s = edef[u["id"]]
            v = UN.act_b(cd, a, b, s, 768)
        return np.asarray(v, np.float64) * u["pole"]

    res = {}
    for uid, groups in T.items():
        u = meta[uid]
        ref = u["max_all"]
        shares = {}
        for g, texts in groups.items():
            shares[g] = []
            for t in texts:
                ids = np.array([[0] + tok.encode(t)])
                out = ck.forward(ids, [u["layer"]], want_heads=(u["kind"] == "c"))
                shares[g].append(float(act(u, out)[1:].max() / ref))
        rep = report({"positives": shares["positives"], "near_misses": shares["near_misses"],
                      "distant": shares["distant"]}, ref)
        res[uid] = {"shares": shares, "verdict": rep["verdict"], "separation": rep["separation"],
                    "strong_rate": rep["strong_rate"]}
        sr = rep["strong_rate"]
        sep = rep["separation"]
        print(f"{uid:12s} {rep['verdict']:6s} sep {sep:.2f} strong pos {sr['positives']:.2f} near {sr['near_misses']:.2f} "
              f"distant {sr['distant']:.2f} | pos " + " ".join(f"{x:.2f}" for x in shares["positives"])
              + " | near " + " ".join(f"{x:.2f}" for x in shares["near_misses"]), flush=True)
    json.dump(res, open(V.V2 / "audit.json", "w"), indent=1)


if __name__ == "__main__":
    main()
