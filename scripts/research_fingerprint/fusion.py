import json, numpy as np, data
from retrieve import *
from paths import load as L, WORK, RESULTS
M, Q = L("stories_memory"), L("stories_query"); st = data.stories()
te, dv = np.arange(200, 600), np.arange(200)
fpS = fp_scores(Fingerprinter("code", [2,5,8,11], 20, "mean", "side").fit(sub(M, te), sub(Q, dv)), sub(M, te), sub(Q, te))
bm = bm25_scores([st[i]["memory"] for i in te], [st[i]["query"] for i in te])
mini = np.load(WORK / "minilm.npz"); mn = mini["stories_query"][te] @ mini["stories_memory"][te].T
res = {}
rr = lambda S: 1.0 / (60 + np.argsort(np.argsort(-S, 1), 1))
for name, S in [("BM25", bm), ("BM25 + fingerprint (RRF)", rr(bm) + rr(fpS)), ("MiniLM", mn), ("MiniLM + fingerprint (RRF)", rr(mn) + rr(fpS)), ("BM25 + MiniLM (RRF)", rr(bm) + rr(mn))]:
    m = metrics(S); res[name] = m; print(f"{name:28s} R@1 {m['r1']:.3f} R@5 {m['r5']:.3f} MRR {m['mrr']:.3f}")
json.dump(res, open(RESULTS / "fusion.json", "w"), indent=1)
