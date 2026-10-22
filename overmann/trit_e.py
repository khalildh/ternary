"""Is a trit embedding table a set of signed SDRs? (docs/overmann_experiments.md)

next6's E (docs/next_pretraining.md: trit E, every value in {-1, 0, +1} with a row scale) read directly as signed
sparse codes, no hashing: per row the support (nonzero positions) and the signs. Measured: the rows' density; for word
pairs expected to be close or far, the support overlap against chance at that density and the trit dot product
(agreeing minus disagreeing signs); over random pairs of common tokens, how the trit dot ranks against the cosine of
the scaled rows; and nearest neighbours by trit dot. For comparison, FlyHash SDRs of the same rows (overmann/emb_sdr.py).

    uv run python -m overmann.trit_e runs/next6-slim-full/step_47616 [--out runs/overmann/trit_e.json]

"Common" tokens are ids 256 .. 20000 (the byte-level BPE's merge order roughly follows frequency; there is no corpus
for this tokenizer here to count them).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from overmann.emb_sdr import PAIRS, WORDS, rank, spearman
from overmann.tam import FlyHash


def signed_topk(H, R, k):
    """Signed sparse codes: the k largest |H R^T| units with their signs, as sets over 2 N elements (unit u positive:
    2u, negative: 2u + 1), so Overmann's binary memory stores them unchanged and set overlap counts sign agreements."""
    a = H @ R.T
    top = np.argpartition(-np.abs(a), k - 1, axis=1)[:, :k]
    neg = np.take_along_axis(a, top, 1) < 0
    return np.sort(2 * top + neg, axis=1)


def compare_codes(W, Ef, rows, common, ids, td, i, j, rng, N=2048, k=24):
    """How well 24-of-2048 codes of the rows keep the trit-dot similarity: flyhash (binary), signed top-k of a dense
    and of a sparse random +-1 projection, and the dense one with 64 .. 512 elements. Rank correlation with the trit dot over the random pairs, top-10 neighbour
    agreement with the trit dot (200 probe tokens), and the related / unrelated probe pairs' mean overlap."""
    D = W.shape[1]
    Wr = W[rows].astype(np.float32)
    at = np.full(W.shape[0], -1)
    at[rows] = np.arange(len(rows))
    dense = rng.choice([-1.0, 1.0], (N, D)).astype(np.float32)
    sparse = dense * (rng.random((N, D)) < 0.1)
    codes = {"flyhash": FlyHash(D, N, k, seed=0).fit(Ef[common])(Ef[rows]),
             "signed dense": signed_topk(Wr, dense, k), "signed sparse": signed_topk(Wr, sparse, k)}
    for kk in (64, 128, 256, 512):          # larger codes keep more of the similarity (and separate it less sharply)
        codes[f"signed dense k={kk}"] = signed_topk(Wr, dense, kk)
    m = min(len(i), 5000)
    probes = rng.choice(common, 200, replace=False)
    out = {}
    for name, K in codes.items():
        M = np.zeros((len(rows), 2 * N), np.float32)
        M[np.arange(len(rows))[:, None], K] = 1
        ov = (M[at[i[:m]]] * M[at[j[:m]]]).sum(1)
        agree = []
        Mc = M[at[common]]
        Wc = W[common].astype(np.float32)
        for v in probes:
            o = Mc @ M[at[v]]
            d = Wc @ W[v].astype(np.float32)
            o[common == v] = -1
            d[common == v] = -1e9
            agree.append(len(set(np.argsort(-o, kind="stable")[:10]) & set(np.argsort(-d)[:10])) / 10)
        rel = [(M[at[ids[x]]] * M[at[ids[y]]]).sum() for x, y in PAIRS[:15] if x in ids and y in ids]
        unrel = [(M[at[ids[x]]] * M[at[ids[y]]]).sum() for x, y in PAIRS[15:] if x in ids and y in ids]
        out[name] = {"spearman_with_tritdot": spearman(ov, td[:m]), "top10_agreement": float(np.mean(agree)),
                     "related_mean": float(np.mean(rel)), "unrelated_mean": float(np.mean(unrel)),
                     "random_mean": float(ov.mean())}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--pairs", type=int, default=20000)
    ap.add_argument("--out", default="runs/overmann/trit_e.json")
    a = ap.parse_args(argv)
    from tokenizers import Tokenizer
    ck = Path(a.ckpt)
    tok = Tokenizer.from_file(str(ck.parent / "tokenizer.json"))
    Eall = np.load(ck / "E.npy", mmap_mode="r")
    V, D = Eall.shape
    ids = {}
    for w in WORDS:
        e = tok.encode(" " + w).ids
        if len(e) == 1:
            ids[w] = e[0]
    # only the rows used (common tokens and the probe words): the whole table as floats is several GB
    rows = np.unique(np.concatenate([np.arange(256, 20000), np.array(list(ids.values()), np.int64)]))
    W = np.zeros((V, D), np.int8)
    W[rows] = (np.asarray(Eall[rows]).astype(np.int32) >> 8).astype(np.int8)   # the forward's W8 = rshr(P, 8)
    assert set(np.unique(W[rows]).tolist()) <= {-1, 0, 1}, np.unique(W[rows])
    scale = np.load(ck / "E.e.npy").astype(np.float32)
    nz = (W != 0)
    dens = nz.mean(1)
    common = np.arange(256, 20000)
    def tdot(i, j):
        return (W[i].astype(np.int32) * W[j].astype(np.int32)).sum(-1)
    def supp(i, j):
        return (nz[i] & nz[j]).sum(-1)
    rng = np.random.default_rng(0)
    i, j = rng.choice(common, a.pairs), rng.choice(common, a.pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    td, so = tdot(i, j), supp(i, j)
    Ef = np.zeros((V, D), np.float32)
    Ef[rows] = W[rows].astype(np.float32) * scale[rows, None]
    En = Ef[rows] / np.maximum(np.linalg.norm(Ef[rows], axis=1, keepdims=True), 1e-9)
    at = np.full(V, -1)
    at[rows] = np.arange(len(rows))
    cs = (En[at[i]] * En[at[j]]).sum(1)
    K = np.zeros((V, 24), np.int64)
    K[rows] = FlyHash(D, 2048, 24, seed=0).fit(Ef[common])(Ef[rows])
    fo = np.array([len(np.intersect1d(K[x], K[y], assume_unique=True)) for x, y in zip(i[:5000], j[:5000])])
    res = {"ckpt": str(ck), "V": int(V), "D": int(D),
           "density": {"mean": float(dens.mean()), "common_mean": float(dens[common].mean()),
                       "p10": float(np.quantile(dens[common], 0.1)), "p90": float(np.quantile(dens[common], 0.9))},
           "random_pairs": {"support_overlap_mean": float(so.mean()), "chance": float((dens[common].mean() ** 2) * D),
                            "trit_dot_mean": float(td.mean()), "trit_dot_sd": float(td.std()),
                            "spearman_tritdot_cosine": spearman(td, cs),
                            "flyhash_overlap_mean": float(fo.mean())}}
    res["pairs"] = []
    for x, y in PAIRS:
        if x in ids and y in ids:
            p, q = ids[x], ids[y]
            res["pairs"].append({"pair": f"{x}/{y}", "trit_dot": int(tdot(p, q)), "support": int(supp(p, q)),
                                 "chance_support": round(float(dens[p] * dens[q] * D), 1),
                                 "flyhash": int(len(np.intersect1d(K[p], K[q]))),
                                 "z": round(float((tdot(p, q) - td.mean()) / td.std()), 2)})
    res["neighbours"] = {}
    for w in ("ship", "king", "red", "said", "gold", "night", "father", "one"):
        if w in ids:
            d = tdot(np.full(len(common), ids[w]), common)
            d[common == ids[w]] = -1e9
            res["neighbours"][w] = [tok.decode([int(t)]).strip() for t in common[np.argsort(-d)[:10]]]
    res["codes"] = compare_codes(W, Ef, rows, common, ids, td, i, j, rng)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
