import json, numpy as np, data
from retrieve import *
from paths import load as L, WORK, RESULTS
mini = np.load(WORK / "minilm.npz")
SP = [2, 5, 8, 11]; ALL = list(range(12))
out = {}

def table(tag, bank, qs, qcal, btxt, qtxt, mb, mq, extra=None):
    res = {}
    def add(name, S, nbytes):
        m = metrics(S); m["bytes"] = nbytes; res[name] = m
        if extra is not None:
            t = S.argmax(1); m.update({k: float(np.mean(v[t] == v)) for k, v in extra.items()})
    add("BM25 (words)", bm25_scores(btxt, qtxt), None)
    add("MiniLM-L6 dense (384 x f32)", mq @ mb.T, 1536)
    for n in (5, 10, 20, 40, 80):
        add(f"fingerprint code {n}+{n} x4 layers", fp(lambda: Fingerprinter("code", SP, n, "mean", "side"), bank, qs, qcal), 16 * n)
    add("fingerprint code 20+20, norm=bank", fp(lambda: Fingerprinter("code", SP, 20, "mean", "bank"), bank, qs, qcal), 320)
    add("fingerprint resid 20+20 x4", fp(lambda: Fingerprinter("resid", SP, 20, "mean", "side"), bank, qs, qcal), 320)
    add("fingerprint pair 20+20 x4", fp(lambda: Fingerprinter("pair", SP, 20, "mean", "side"), bank, qs, qcal), 320)
    add("dense code, same 4 layers (640 x f32)", dense_side(bank, qs, qcal, "code", SP), 2560)
    add("dense code, 12 layers (1920 x f32)", dense_side(bank, qs, qcal, "code", ALL), 7680)
    add("dense resid, 12 layers (9216 x f32)", dense_side(bank, qs, qcal, "resid", ALL), 36864)
    out[tag] = res
    print("==", tag)
    for k, m in res.items():
        print(f"  {k:42s} {str(m['bytes']):>6}B  R@1 {m['r1']:.3f}  R@5 {m['r5']:.3f}  MRR {m['mrr']:.3f}" +
              "".join(f"  {e}@1 {m[e]:.2f}" for e in (extra or {})))

def dense_side(bank, qs, qcal, key, lay):
    X, Q, C = raw(bank, key, lay), raw(qs, key, lay), raw(qcal, key, lay)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6); Q = (Q - C.mean(0)) / (C.std(0) + 1e-6)
    X, Q = X.reshape(len(X), -1), Q.reshape(len(Q), -1)
    return (Q / np.linalg.norm(Q, axis=1, keepdims=True)) @ (X / np.linalg.norm(X, axis=1, keepdims=True)).T

# stories: test 200..599, query stats from the dev queries
M, Q = L("stories_memory"), L("stories_query"); st = data.stories()
te, dv = np.arange(200, 600), np.arange(200)
def fp(make, bank, qs, qcal):
    if isinstance(qcal, tuple):          # facts: cross-fit over the two halves of the names
        S = np.zeros((len(qs["code"]), len(bank["code"])))
        for part in qcal:
            S[part] = fp_scores(make().fit(bank, sub(qs, np.where(~part)[0])), bank, sub(qs, np.where(part)[0]))
        return S
    return fp_scores(make().fit(bank, qcal), bank, qs)
table("stories test (400 memories)", sub(M, te), sub(Q, te), sub(Q, dv), [st[i]["memory"] for i in te], [st[i]["query"] for i in te],
      mini["stories_memory"][te], mini["stories_query"][te])

f = data.facts(); FM = L("facts_memory")
names = np.array([x["name"] for x in f]); kinds = np.array([x["kind"] for x in f])
half = np.isin(names, [n for n, _ in data.NAMES[:10]])
_ds = dense_side
for qk in ("question", "cloze"):
    FQ = L(f"facts_{qk}")
    # dense same-model: query stats cross-fit as well
    def dense_side(bank, qs, qcal, key, lay):
        S = np.zeros((160, 160))
        for part in (half, ~half):
            S[part] = _ds(bank, sub(qs, np.where(part)[0]), sub(qs, np.where(~part)[0]), key, lay)
        return S
    table(f"facts, {qk} queries (160 memories)", FM, FQ, (half, ~half), [x["memory"] for x in f], [x[qk] for x in f],
          mini["facts_memory"], mini[f"facts_{qk}"], dict(name=names, kind=kinds))
    dense_side = _ds
json.dump(out, open(RESULTS / "final.json", "w"), indent=1)
