"""End to end on the facts: prefill the cloze prompt, retrieve top-1 memory, prepend it, read the answer's
first-token rank / log-prob from the integer model. Conditions: none, oracle, BM25, MiniLM, fingerprint, dense."""
import json, sys, numpy as np, hooked, data
import inthybrid as IH
from retrieve import *

m = hooked.model(); tok = hooked.tokenizer()
f = data.facts()
from paths import load as L, WORK, RESULTS
Mz, Cz = L("facts_memory"), L("facts_cloze")
cfg = json.loads(sys.argv[1]) if len(sys.argv) > 1 else dict(space="code", pool="mean", norm="side", layers=[2, 5, 8, 11])
names = np.array([x["name"] for x in f])
half = np.isin(names, [n for n, _ in data.NAMES[:10]])


def fp_top1():
    # norm=side: the query stats come from the other half of the names' cloze prompts (not the scored ones)
    S = np.zeros((160, 160))
    for part in (half, ~half):
        fpr = Fingerprinter(cfg["space"], cfg["layers"], cfg.get("n", 20), cfg["pool"], cfg["norm"]).fit(Mz, sub(Cz, np.where(~part)[0]))
        S[part] = fp_scores(fpr, Mz, sub(Cz, np.where(part)[0]), cfg.get("idf", True))
    return S


mini = np.load(WORK / "minilm.npz")
retr = dict(
    none=None, oracle=np.arange(160),
    bm25=bm25_scores([x["memory"] for x in f], [x["cloze"] for x in f]).argmax(1),
    minilm=(mini["facts_cloze"] @ mini["facts_memory"].T).argmax(1),
    fingerprint=fp_top1().argmax(1),
    dense_resid=dense_scores(Mz, Cz, "resid", list(range(12))).argmax(1),
)


def last_logits(seqs, rows=40):
    out = [None] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    for b in range(0, len(order), rows):
        idx = order[b:b + rows]
        Tm = max(len(seqs[i]) for i in idx)
        dec = hooked.Hooked(m, len(idx), tmax=Tm)
        for t in range(Tm):
            lg = dec.step([seqs[i][t] if t < len(seqs[i]) else 0 for i in idx], lambda *a: None)
            for r, i in enumerate(idx):
                if t == len(seqs[i]) - 1:
                    out[i] = lg[r].astype(np.float64) / 65536
    return out


ans = [tok.encode(("" if x["cloze"].endswith('"') else " ") + x["answer"]).ids[0] for x in f]
res = {}
for cond, top in retr.items():
    seqs = [[0] + tok.encode((f[top[i]]["memory"] + " " if top is not None else "") + x["cloze"]).ids for i, x in enumerate(f)]
    lgs = last_logits(seqs)
    lp, r1 = [], []
    for i, lg in enumerate(lgs):
        z = lg - lg.max(); z = z - np.log(np.exp(z).sum())
        lp.append(z[ans[i]]); r1.append(int(lg.argmax() == ans[i]))
    hit = None if top is None else float(np.mean(top == np.arange(160)))
    res[cond] = dict(retrieval_r1=hit, answer_top1=float(np.mean(r1)), answer_logprob=float(np.mean(lp)))
    print(cond, res[cond], flush=True)
json.dump(res, open(RESULTS / "e2e.json", "w"), indent=1)
