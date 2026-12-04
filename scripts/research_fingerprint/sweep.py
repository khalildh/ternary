"""Pick the fingerprint config on stories dev (0..199; query stats for norm=side from stories 200..399 queries,
which are not in dev)."""
import itertools, json, numpy as np
from retrieve import *
from paths import load as L, WORK, RESULTS
M, Q = L("stories_memory"), L("stories_query")
dev, cal = np.arange(200), np.arange(200, 400)
Md, Qd, Qc = sub(M, dev), sub(Q, dev), sub(Q, cal)
LAY = {"early": [0, 1, 2, 3], "mid": [4, 5, 6, 7], "late": [8, 9, 10, 11], "spread": [2, 5, 8, 11]}
rows = []
for sp, pool, norm, lay in itertools.product(("code", "pair", "resid"), ("mean", "max", "last"), ("bank", "side", "none"), LAY):
    if sp == "pair" and pool != "mean":
        continue
    f = Fingerprinter(sp, LAY[lay], 20, pool, norm).fit(Md, Qc)
    for idf in (True, False):
        m = metrics(fp_scores(f, Md, Qd, idf))
        rows.append(dict(space=sp, pool=pool, norm=norm, layers=lay, idf=idf, **m))
rows.sort(key=lambda r: -r["mrr"])
for r in rows[:15]:
    print(r)
print("worst", rows[-1])
json.dump(rows, open(RESULTS / "sweep_dev.json", "w"))
