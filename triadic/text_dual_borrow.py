"""An exact sequence memory beside a generalizing one keyed by borrowed codes (triadic/README.md section 63).

The deep temporal memory recalls long sequences exactly because its chunk codes are fresh random codes (one per
n-gram: rarely shared, used evenly), and for the same reason it cannot carry similarity. The generalizing memory
here is keyed by codes borrowed from a trained model's token embedding (triadic/text_borrow.py: similar tokens share
signed positions when the codes are dense). Each keeps what it is good at, as the city facts' exact and generalizing
memories (sections 58, 62):

    exact      triadic/text_dtm.py's ternary deep temporal memory: random p-of-n codes per token and per n-gram
               chunk, x = t1 | t4 | w, y = t2 | t7 | w, trit cells with 2-trit accumulators (eta 0.5), soft decode
    general    section 3's delta-rule cube (float, n_g wide), x = code(token t-2), y = code(token t-1) with dense
               codes (p_g of n_g): `borrowed` from the embedding, or `random` at the same density (the control);
               target codes random and sparse (p of n_g)
    dual       argmax over the training vocabulary of z(s_exact) + lam z(s_general), z() each score vector
               standardized over the vocabulary; lam chosen on the first half of the held-out Wikipedia text

Trained on the first --train tokens of the Wikipedia text for --passes passes (every token predicted, then written),
then frozen and read on held-out Wikipedia (val / test halves) and the news. Top-1 on targets in the training
vocabulary, all / seen / new (t-2, t-1) context; the training text's last pass shows what was memorized.

    uv run --with tokenizers python -m triadic.text_dual_borrow [--train 20000] [--passes 3]
"""

import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from triadic.creating_text import Mem
from triadic.text_borrow import Cube, borrowed_codes, dense, random_codes
from triadic.text_dtm import Chunks, bundle

LAMS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, "general only")


WEIGHTS = ("fixed", "peak", "gap")
FMUS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)


def confidence(z, how):
    """a cube's confidence at this position, from its standardized scores: fixed 1; peak, how many spreads the top
    token sits above the mean (0 for an empty read); gap, the top token's lead over the second"""
    if how == "fixed":
        return 1.0
    top2 = np.partition(z, len(z) - 2)[-2:]
    return float(max(top2.max(), 0.0)) if how == "peak" else float(top2.max() - top2.min())


def fast_eval(a, tests, step, lexicon, seen, V, nf=300, pf=10):
    """the frozen slow pair (exact + general) beside a fast cube for the current document: random sparse codes keyed
    (t-2, t-1), delta writes, one-shot, emptied every --fast-doc tokens; the three votes added as
    c_e z_e + slow_lam c_g z_g + mu c_f z_f, the c's each cube's confidence at this position (WEIGHTS)"""
    fcode = random_codes(V, nf, pf, a.seed + 21)
    ftgt = random_codes(V, nf, pf, a.seed + 23)
    Zf = dense(*ftgt, nf)[lexicon]
    res = {}
    for nm, x in tests.items():
        h = {(wv, mu): np.zeros(len(x), bool) for wv in WEIGHTS for mu in FMUS}
        new, rep_ = np.zeros(len(x), bool), np.zeros(len(x), bool)
        fast, doc_ctx = None, set()
        for t in range(2, len(x)):
            if (t - 2) % a.fast_doc == 0:
                fast, doc_ctx = Cube(nf, pf), set()
            se, sg = step(x, t, False)["scores"]
            key = (int(x[t - 2]), int(x[t - 1]))
            fi, fw = fast.rows((fcode[0][key[0]], fcode[1][key[0]]), (fcode[0][key[1]], fcode[1][key[1]]))
            r = fast.read(fi, fw)
            sf = zs(Zf @ r)
            for wv in WEIGHTS:
                slow = confidence(se, wv) * se + a.slow_lam * confidence(sg, wv) * sg
                cf = confidence(sf, wv) * sf
                for mu in FMUS:
                    h[(wv, mu)][t] = lexicon[int(np.argmax(slow + mu * cf))] == x[t]
            new[t] = key not in seen
            rep_[t] = key in doc_ctx
            doc_ctx.add(key)
            zt = np.zeros(nf, np.float32)
            zt[ftgt[0][x[t]]] = ftgt[1][x[t]]
            fast.write(fi, fw, zt, r)
        ok = np.isin(x, lexicon)
        ok[:2] = False
        res[nm] = {k: (v[ok].mean(), v[ok & new].mean(), v[ok & rep_].mean(), v[ok & ~rep_].mean(), rep_[ok].mean())
                   for k, v in h.items()}
    print(f"\nfast in-context cube: documents of {a.fast_doc} tokens; slow pair mixed at {a.slow_lam}; mu chosen on wiki "
          f"val per weighting; contexts already seen earlier in the same document: "
          + ", ".join(f"{nm} {res[nm][('fixed', 0.0)][4]:.2f}" for nm in tests))
    print("| weighting | mu | " + " | ".join(f"{nm}: all / new to training / repeated in document / not repeated"
                                          for nm in tests) + " |")
    print("|---|---|" + "---|" * len(tests))
    for wv in WEIGHTS:
        best = max([mu for mu in FMUS if mu > 0], key=lambda mu: res["wiki val"][(wv, mu)][0])
        for mu in (0.0, best):
            label = "slow only" if mu == 0 else f"{mu} (chosen)"
            print(f"| {wv} | {label} | " + " | ".join(" / ".join(f"{v:.3f}" for v in res[nm][(wv, mu)][:4])
                                                    for nm in tests) + " |", flush=True)


def zs(s):
    return (s - s.mean()) / (s.std() + 1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", default="runs/text")
    ap.add_argument("--tokenizer", default="runs/borrow/tokenizer.json")
    ap.add_argument("--embedding", default="runs/borrow/E.npy")
    ap.add_argument("--train", type=int, default=20000)
    ap.add_argument("--test", type=int, default=10000)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--n", type=int, default=300, help="the exact memory's code width")
    ap.add_argument("--p", type=int, default=10)
    ap.add_argument("--ng", type=int, default=500, help="the general memory's code width")
    ap.add_argument("--pg", type=int, default=60, help="the general memory's active positions")
    ap.add_argument("--general", default="borrowed", choices=["borrowed", "random"])
    ap.add_argument("--window", type=int, default=1, help="the general memory's x: the K tokens before the last one, "
                    "each borrowed embedding through its own random projection, weighted decay^k, summed, ternarized")
    ap.add_argument("--decay", type=float, default=0.7)
    ap.add_argument("--fast-doc", type=int, default=0, help="add a fast in-context cube on the held-out text, emptied every "
                    "this many tokens (a document): each token written one-shot right after it is predicted")
    ap.add_argument("--slow-lam", type=float, default=0.5, help="the slow pair's own mix when the fast cube is added")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(a.tokenizer)
    enc = lambda f: np.array(tk.encode(Path(f).read_text(encoding="utf8", errors="replace")).ids, np.int64)
    wiki, news = enc(Path(a.text) / "wiki.txt"), enc(Path(a.text) / "news.txt")
    train = wiki[: a.train]
    h0 = int(len(wiki) * 0.8)
    tests = {"wiki val": wiki[h0: h0 + a.test // 2], "wiki test": wiki[h0 + a.test // 2: h0 + a.test],
             "news": news[: a.test]}
    E = np.load(a.embedding).astype(np.float32)
    V = len(E)
    lexicon = np.unique(train)
    n, p, ng, pg = a.n, a.p, a.ng, a.pg
    # the exact memory: random codes (tokens; n-gram chunks made on first sight)
    g = np.random.default_rng(a.seed)
    wcode = np.zeros((V, n), np.int8)
    rp = np.argsort(g.random((V, n)), 1)[:, :p]
    wcode[np.arange(V)[:, None], rp] = g.choice([-1, 1], (V, p))
    lex_e = wcode[lexicon].astype(np.float32)
    chunks = Chunks(n, p, a.seed + 1)
    Mem.soft = True
    exact = Mem(n * n, n, p, wcode.astype(np.float32), np.random.default_rng(101))
    # the general memory: dense context codes, sparse random target codes
    ctx = borrowed_codes(E, ng, pg, a.seed) if a.general == "borrowed" else random_codes(V, ng, pg, a.seed + 5)
    K = a.window
    if K > 1:                                       # one projection per offset: the order is in the code
        gR = np.random.default_rng(a.seed + 11)
        Ec = E - E.mean(0)
        Rk = [gR.normal(0, 1, (E.shape[1], ng)).astype(np.float32) / np.sqrt(E.shape[1]) for _ in range(K)]

    def window_code(hist):
        h = sum(a.decay ** k * (Ec[hist[-2 - k]] @ Rk[k]) for k in range(K))
        pos = np.argsort(-np.abs(h))[:pg]
        return pos, np.sign(h[pos])
    tgt = random_codes(V, ng, p, a.seed + 9)
    Zg = dense(*tgt, ng)[lexicon]
    general = Cube(ng, pg)

    def step(x, t, learn):
        y = int(x[t])
        L = max(8, K + 1)
        hist = tuple(int(v) for v in x[max(t - L, 0): t])
        hist = (0,) * (L - len(hist)) + hist
        lv = {k: chunks(hist[-(k + 1):]) for k in (1, 2, 4, 7)}
        w = wcode[hist[-1]]
        (px, sx), (py, sy) = bundle([lv[1], lv[4], w]), bundle([lv[2], lv[7], w])
        rows, wt = (px[:, None] * n + py[None, :]).ravel(), (sx[:, None] * sy[None, :]).ravel()
        _, est = exact.read(rows, wt)
        xg = window_code(hist) if K > 1 else (ctx[0][hist[-2]], ctx[1][hist[-2]])
        gi, gw = general.rows(xg, (ctx[0][hist[-1]], ctx[1][hist[-1]]))
        r = general.read(gi, gw)
        se, sg = zs(lex_e @ est), zs(Zg @ r)
        pred = {}
        for lam in LAMS:
            sc = sg if lam == "general only" else se + lam * sg
            pred[lam] = lexicon[int(np.argmax(sc))]
            pred[(lam, 5)] = lexicon[np.argpartition(-sc, 5)[:5]]
        pred["scores"] = (se, sg)
        if learn:
            exact.write(rows, wt, y, est, 0.5)
            zt = np.zeros(ng, np.float32)
            zt[tgt[0][y]] = tgt[1][y]
            general.write(gi, gw, zt, r)
        return pred

    cont = defaultdict(Counter)
    for t in range(2, len(train)):
        cont[(int(train[t - 2]), int(train[t - 1]))][int(train[t])] += 1
    ceiling = sum(c.most_common(1)[0][1] for c in cont.values()) / (len(train) - 2)
    t0 = time.time()
    for ps in range(a.passes):
        hits = {lam: [] for lam in LAMS}
        one = {lam: [] for lam in LAMS}
        for t in range(2, len(train)):
            pred = step(train, t, True)
            for lam in LAMS:
                h = pred[lam] == train[t]
                hits[lam].append(h)
                if len(cont[(int(train[t - 2]), int(train[t - 1]))]) == 1:
                    one[lam].append(h)
        print(f"  pass {ps + 1}: training text top-1, exact {np.mean(hits[0.0]):.3f}, general "
              f"{np.mean(hits['general only']):.3f} ({time.time() - t0:.0f} s)", flush=True)
    seen = set(cont)
    res = {}
    if a.fast_doc:
        return fast_eval(a, tests, step, lexicon, seen, V)
    for nm, x in tests.items():
        h = {lam: np.zeros(len(x), bool) for lam in LAMS}
        h5 = {lam: np.zeros(len(x), bool) for lam in LAMS}
        new = np.zeros(len(x), bool)
        for t in range(2, len(x)):
            pred = step(x, t, False)
            for lam in LAMS:
                h[lam][t] = pred[lam] == x[t]
                h5[lam][t] = x[t] in pred[(lam, 5)]
            new[t] = (int(x[t - 2]), int(x[t - 1])) not in seen
        ok = np.isin(x, lexicon)
        ok[:2] = False
        res[nm] = {lam: (h[lam][ok].mean(), h[lam][ok & ~new].mean(), h[lam][ok & new].mean(), new[ok].mean(),
                         h5[lam][ok & new].mean())
                   for lam in LAMS}
    best = max([lam for lam in LAMS if lam != "general only"], key=lambda lam: res["wiki val"][lam][0])
    print(f"\ngeneral memory codes: {a.general} ({pg} of {ng}), window {K} (decay {a.decay}); {len(train)} training tokens, {a.passes} passes, frozen; "
          f"training ceiling (most frequent continuation) {ceiling:.3f}; new (t-2, t-1) contexts: "
          + ", ".join(f"{nm} {res[nm][0.0][3]:.2f}" for nm in tests) + f"; lam chosen on wiki val: {best}")
    print("| model | training text, last pass | one-answer contexts | " + " | ".join(tests) + " |")
    print("|---|---|---|" + "---|" * len(tests))
    for lam in LAMS:
        name = {0.0: "exact (deep temporal memory) alone", "general only": f"general ({a.general} codes) alone"}.get(
            lam, f"dual, lam {lam}" + (" (chosen)" if lam == best else ""))
        print(f"| {name} | {np.mean(hits[lam]):.3f} | {np.mean(one[lam]):.3f} | " + " | ".join(
            f"{res[nm][lam][0]:.3f} / {res[nm][lam][1]:.3f} / {res[nm][lam][2]:.3f} (top-5 new {res[nm][lam][4]:.3f})"
            for nm in tests) + " |", flush=True)


if __name__ == "__main__":
    main()
