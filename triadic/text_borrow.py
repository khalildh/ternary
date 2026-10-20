"""Codes borrowed from a trained model's token embedding, in a delta-rule triadic memory on text (README section 63).

The triadic memory generalized on facts when similar items had overlapping codes (sections 2-3, 57-58: structured or
learned codes, delta writes, several passes); with random codes it only memorizes. Text has no hand-built
similarity, but a trained language model's token embedding has it (" dog" next to " dogs", " puppy"; " Paris" next to
" Geneva", " Madrid"). Here the codes come from such an embedding: a fixed random projection of each token's row
(768 -> n), the top p entries by size with their signs, so tokens with similar rows share signed positions.

    tokens     the embedding's own BPE tokenizer (--tokenizer, --embedding: the hybrid model's tokenizer.json and
               its int8 tied embedding, V x 768)
    memory     section 3's: a float cube n x n x n, x = code(token t-2), y = code(token t-1), z = code(token t);
               read r = sum_ij x_i y_j C[i, j, :]; delta writes C[i, j, :] += x_i y_j (z - r / p^2), P passes over the
               training text in order
    decode     every token of the training text's vocabulary scored by its z code against r; the top one
    codes      context side (x, y) and target side (z), each `random` (a random p-of-n signed code per token) or
               `borrow` (from the embedding)

Trained on the first --train tokens of the Wikipedia text, then frozen and read on held-out Wikipedia (from 80% of the
text on) and the news (section 50's corpora). Top-1, split by whether the (t-2, t-1) context occurred in training; the
last training pass's accuracy (each token predicted before that pass writes it) is what it memorized.

    uv run --with tokenizers python -m triadic.text_borrow --tokenizer T.json --embedding E.npy [--codes rr,br,bb]
"""

import argparse
import time
from pathlib import Path

import numpy as np


def random_codes(V, n, p, seed):
    g = np.random.default_rng(seed)
    pos = np.argsort(g.random((V, n)), 1)[:, :p]
    return pos, g.choice([-1.0, 1.0], (V, p))


def borrowed_codes(E, n, p, seed):
    g = np.random.default_rng(seed)
    R = g.normal(0, 1, (E.shape[1], n)) / np.sqrt(E.shape[1])
    h = (E - E.mean(0)) @ R
    pos = np.argsort(-np.abs(h), 1)[:, :p]
    return pos, np.sign(np.take_along_axis(h, pos, 1))


def dense(pos, sg, n):
    out = np.zeros((len(pos), n), np.float32)
    out[np.arange(len(pos))[:, None], pos] = sg
    return out


class Cube:
    def __init__(self, n, p):
        self.n, self.p = n, p
        self.C = np.zeros((n * n, n), np.float32)

    def rows(self, cx, cy):
        (px, sx), (py, sy) = cx, cy
        return (px[:, None] * self.n + py[None, :]).ravel(), (sx[:, None] * sy[None, :]).ravel().astype(np.float32)

    def read(self, idx, w):
        return w @ self.C[idx]

    def write(self, idx, w, z, r):
        self.C[idx] += np.outer(w, z - r / self.p ** 2)


def run(train, tests, ctx, tgt, n, p, passes, lexicon):
    cube = Cube(n, p)
    Z = dense(*tgt, n)[lexicon]                                       # (L, n): the candidates' target codes
    lex_of = {int(v): i for i, v in enumerate(lexicon)}
    code = lambda v: (ctx[0][v], ctx[1][v])
    from collections import Counter, defaultdict
    cont = defaultdict(Counter)
    for t in range(2, len(train)):
        cont[(int(train[t - 2]), int(train[t - 1]))][int(train[t])] += 1
    out = {"train": [], "ceiling": sum(c.most_common(1)[0][1] for c in cont.values()) / (len(train) - 2)}
    uniq = []
    for ps in range(passes):
        hits = []
        for t in range(2, len(train)):
            idx, w = cube.rows(code(train[t - 2]), code(train[t - 1]))
            r = cube.read(idx, w)
            if ps == passes - 1:
                hits.append(lexicon[int(np.argmax(Z @ r))] == train[t])
                if len(cont[(int(train[t - 2]), int(train[t - 1]))]) == 1:
                    uniq.append(hits[-1])
            zt = np.zeros(n, np.float32)
            zt[tgt[0][train[t]]] = tgt[1][train[t]]
            cube.write(idx, w, zt, r)
        if hits:
            out["train"] = np.array(hits)
            out["unique"] = float(np.mean(uniq))
    seen = set(zip(train[:-1].tolist(), train[1:].tolist()))
    for nm, x in tests.items():
        hit, new = np.zeros(len(x), bool), np.zeros(len(x), bool)
        for t in range(2, len(x)):
            idx, w = cube.rows(code(x[t - 2]), code(x[t - 1]))
            hit[t] = lexicon[int(np.argmax(Z @ cube.read(idx, w)))] == x[t]
            new[t] = (int(x[t - 2]), int(x[t - 1])) not in seen
        ok = np.isin(x, lexicon)
        ok[:2] = False
        out[nm] = (hit[ok].mean(), hit[ok & ~new].mean(), hit[ok & new].mean(), new[ok].mean())
        _ = lex_of
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", default="runs/text")
    ap.add_argument("--tokenizer", default="runs/borrow/tokenizer.json")
    ap.add_argument("--embedding", default="runs/borrow/E.npy")
    ap.add_argument("--train", type=int, default=150000)
    ap.add_argument("--test", type=int, default=30000, help="tokens per held-out set")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--p", type=int, default=10)
    ap.add_argument("--codes", default="rr,br,bb", help="context + target: r random, b borrowed")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(a.tokenizer)
    enc = lambda f: np.array(tk.encode(Path(f).read_text(encoding="utf8", errors="replace")).ids, np.int64)
    wiki, news = enc(Path(a.text) / "wiki.txt"), enc(Path(a.text) / "news.txt")
    train = wiki[: a.train]
    h0 = int(len(wiki) * 0.8)
    tests = {"wiki held-out": wiki[h0: h0 + a.test], "news": news[: a.test]}
    E = np.load(a.embedding).astype(np.float32)
    V = len(E)
    lexicon = np.unique(train)
    codes = {"r": random_codes(V, a.n, a.p, a.seed), "b": borrowed_codes(E, a.n, a.p, a.seed)}
    print(f"{len(train)} training tokens ({len(lexicon)} distinct), {a.passes} passes, then frozen; held-out "
          f"{', '.join(f'{k} {len(v)}' for k, v in tests.items())} tokens; n {a.n}, p {a.p}; top-1 on targets in the "
          f"training vocabulary (all / seen / new (t-2, t-1) context)", flush=True)
    print("| context codes | target codes | training text, last pass (ceiling) | one-answer contexts recalled | "
          + " | ".join(tests) + " |")
    print("|---|---|---|---|" + "---|" * len(tests))
    for spec in a.codes.split(","):
        t0 = time.time()
        o = run(train, tests, codes[spec[0]], codes[spec[1]], a.n, a.p, a.passes, lexicon)
        name = {"r": "random", "b": "borrowed"}
        print(f"| {name[spec[0]]} | {name[spec[1]]} | {o['train'].mean():.3f} ({o['ceiling']:.3f}) | {o['unique']:.3f} | "
              + " | ".join(
            f"{o[k][0]:.3f} / {o[k][1]:.3f} / {o[k][2]:.3f} (new {o[k][3]:.2f})" for k in tests)
            + f" | ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
