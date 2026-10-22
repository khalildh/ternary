"""Are the embedding rows usable SDRs? (docs/overmann_experiments.md)

Each token's embedding row E[v] is turned into an SDR by FlyHash (centred on the table's rows, a sparse random
projection to N units, the P largest). If the embeddings carry meaning the way Overmann's SDRs should, the overlap of
two tokens' SDRs tracks their similarity: measured against the cosine of the rows (rank correlation over random token
pairs, and agreement of the nearest neighbours), and shown for word pairs one expects to be close or far.

    uv run --with torch python -m overmann.emb_sdr runs/overmann/lm [--out runs/overmann/emb_sdr.json]
"""

import argparse
import json

import numpy as np

from overmann import books
from overmann.tam import FlyHash

WORDS = ("ship boat sea river king queen man woman father mother son daughter house home room door cat dog horse "
         "red green blue black white said asked replied ran walked went eat drink bread wine one two three day night "
         "morning evening good bad happy sad gold silver money war peace god church").split()
PAIRS = [("ship", "boat"), ("king", "queen"), ("man", "woman"), ("father", "mother"), ("house", "home"),
         ("cat", "dog"), ("red", "green"), ("said", "asked"), ("ran", "walked"), ("eat", "drink"), ("one", "two"),
         ("day", "night"), ("good", "bad"), ("gold", "silver"), ("war", "peace"),
         ("ship", "bread"), ("king", "green"), ("cat", "said"), ("house", "two"), ("gold", "walked"), ("night", "dog")]


def rank(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def overlaps(K, i, j):
    """|SDR(i) ∩ SDR(j)| for index arrays i, j."""
    return np.array([len(np.intersect1d(K[a], K[b], assume_unique=True)) for a, b in zip(i, j)])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--N", type=int, default=2048)
    ap.add_argument("--P", type=int, default=24)
    ap.add_argument("--pairs", type=int, default=20000)
    ap.add_argument("--out", default="runs/overmann/emb_sdr.json")
    a = ap.parse_args(argv)
    from overmann import lm
    E = lm.load(a.model).E.weight.detach().numpy().astype(np.float32)
    V, D = E.shape
    tok = books.tokenizer()
    counts = np.bincount(books.load("train"), minlength=V)
    common = np.argsort(-counts)[:4000]                 # tokens seen often enough for their rows to be trained
    K = FlyHash(D, a.N, a.P, seed=0).fit(E[common])(E)
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    rng = np.random.default_rng(0)
    i, j = rng.choice(common, a.pairs), rng.choice(common, a.pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    ov, cs = overlaps(K, i, j), (En[i] * En[j]).sum(1)
    res = {"model": a.model, "N": a.N, "P": a.P, "spearman_overlap_cosine": spearman(ov, cs),
           "mean_overlap_random": float(ov.mean()), "overlap_hist": np.bincount(ov).tolist()}
    # nearest neighbours among the common tokens: by SDR overlap vs by cosine (agreement of the top 10)
    agree = []
    for v in rng.choice(common, 300, replace=False):
        o = overlaps(K, np.full(len(common), v), common)
        o[common == v] = -1
        c = En[common] @ En[v]
        c[common == v] = -2
        agree.append(len(set(common[np.argsort(-o, kind="stable")[:10]]) & set(common[np.argsort(-c)[:10]])) / 10)
    res["top10_agreement"] = float(np.mean(agree))
    ids = {}
    for w in WORDS:
        e = tok.encode(" " + w).ids
        if len(e) == 1:
            ids[w] = e[0]
    res["pairs"] = []
    for x, y in PAIRS:
        if x in ids and y in ids:
            res["pairs"].append({"pair": f"{x}/{y}", "overlap": int(overlaps(K, [ids[x]], [ids[y]])[0]),
                                 "cosine": round(float(En[ids[x]] @ En[ids[y]]), 3)})
    res["neighbours"] = {}
    for w in ("ship", "king", "red", "said", "gold", "night"):
        if w in ids:
            o = overlaps(K, np.full(len(common), ids[w]), common)
            o[common == ids[w]] = -1
            res["neighbours"][w] = [tok.decode([int(t)]).strip() for t in common[np.argsort(-o, kind="stable")[:8]]]
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "overlap_hist"}, indent=1))


if __name__ == "__main__":
    main()
