"""The two-level head's groups from co-occurrence alone, no model (docs/next_pretraining.md "Getting the groups",
the co-occurrence option), and a model-free score to compare group maps.

  cluster  the left-context sketches of examples/cooc_groups.tern (PREFIX.x.npy, PREFIX.n.npy) -> a groups file:
           per token the sketch blocks (the token 1, 2, ... positions back) each normalized, weighted (--decay per
           position back), concatenated and normalized; tokens never seen get random directions; then the balanced
           spherical k-means of phase0/next_groups.py into exactly NG x S, the 17 special tokens fixed in group 0
  score    group maps on held-out tokens with a class-based bigram model: p(w_t | c) = p(g(w_t) | c) p(w_t | g(w_t)),
           c the token d positions back, both factors counted on the training tokens (p(g | c) interpolated with p(g),
           p(w | g) add-1/2). The in-group factor ignores the context, so a map scores well when the tokens of a group
           are used in the same contexts. Reported per d, in bits per token, split into the group and the in-group
           parts, and by the target's training count. Baselines: random balanced groups, groups of consecutive ids.

    uv run python -m tern.compiler examples/cooc_groups.tern --run -- TOKENS.bin 177147 build/cooc 256 4 2 0 N_TRAIN
    uv run python -m phase0.cooc_groups cluster build/cooc --out build/cooc_groups.npy
    uv run python -m phase0.cooc_groups score TOKENS.bin --train N_TRAIN build/cooc_groups.npy data/next/groups.npy

Python, not tern: the clustering reuses next_groups.py's numpy k-means (177k x 512 floats against 243 centres per
round), and the score is a few large numpy count tables; the pass over the token stream is the tern program.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .next_groups import N_SPECIAL, balanced_kmeans, unit

NG, S = 243, 729
V = NG * S


def cluster(a):
    x = np.load(f"{a.prefix}.x.npy")
    n = np.load(f"{a.prefix}.n.npy")
    L = len(x) // (V * a.k)
    x = x.reshape(V, L, a.k).astype(np.float32)
    blocks = [unit(x[:, d]) * a.decay ** d for d in range(L)]
    X = unit(np.concatenate(blocks, axis=1))
    rng = np.random.default_rng(a.seed)
    unseen = n == 0
    X[unseen] = unit(rng.standard_normal((int(unseen.sum()), X.shape[1])).astype(np.float32))
    free = np.arange(N_SPECIAL, V)
    cap = np.full(NG, S)
    cap[0] -= N_SPECIAL
    asg, hist = balanced_kmeans(X[free], NG, cap, a.iters, rng, lambda s: print(s, flush=True))
    groups = np.zeros(V, np.int64)
    groups[free] = asg
    np.save(a.out, groups)
    print(f"{a.out}: {int((n > 0).sum())} tokens seen, {int(unseen.sum())} unseen (random), "
          f"k-means mean cosine {hist[-1]:.4f} after {len(hist)} rounds")


def baselines(seed=0):
    rnd = np.zeros(V, np.int64)
    perm = np.random.default_rng(seed).permutation(np.arange(N_SPECIAL, V))
    rnd[perm] = (np.arange(N_SPECIAL, V)) // S                      # group 0 keeps the specials and 712 random tokens
    ids = np.arange(V) // S
    return {"random": rnd, "id order": ids}


def score_map(g, tr, te, ntr, d, alpha):
    """Bits per held-out token of the class bigram model at distance d: (total, group part, in-group part, per
    target)."""
    c_tr, w_tr = tr[:-d], tr[d:]
    gc = np.bincount(c_tr * NG + g[w_tr], minlength=V * NG).reshape(V, NG).astype(np.float64)
    cn = gc.sum(1)
    pg = np.bincount(g[tr], minlength=NG) + 0.5
    pg /= pg.sum()
    nw = ntr + 0.5
    ng_ = np.bincount(g, weights=nw, minlength=NG)
    c_te, w_te = te[:-d], te[d:]
    gt = g[w_te]
    p_group = (gc[c_te, gt] + alpha * pg[gt]) / (cn[c_te] + alpha)
    p_in = nw[w_te] / ng_[gt]
    bg, bi = -np.log2(p_group), -np.log2(p_in)
    return bg + bi, bg, bi


def score(a):
    ids = np.fromfile(a.tokens, dtype=np.uint32 if a.width == 4 else np.uint16).astype(np.int64)
    tr, te = ids[:a.train], ids[a.train:a.train + a.test] if a.test else ids[a.train:]
    ntr = np.bincount(tr, minlength=V)
    maps = baselines()
    for f in a.maps:
        g = np.load(f).astype(np.int64)
        assert len(g) == V and (np.bincount(g, minlength=NG) == S).all(), f"{f}: not {NG} groups of {S}"
        maps[Path(f).name] = g
    edges = [0, 10, 100, 1000, 10 ** 12]
    rep = {}
    for d in a.dist:
        print(f"\nd = {d}: the context is the token {d} position(s) back; bits per held-out token "
              f"({len(te) - d} targets). total = group + in-group; by the target's training count:")
        head = "  ".join(f"n<{edges[i + 1]}" if edges[i + 1] < 10 ** 12 else f"n>={edges[i]}" for i in range(4))
        print(f"  {'map':<28} {'total':>7} {'group':>7} {'in-group':>8}   {head}")
        w_te = te[d:]
        bucket = np.searchsorted(edges, ntr[w_te], side="right") - 1
        for name, g in maps.items():
            t, bg, bi = score_map(g, tr, te, ntr, d, a.alpha)
            by = [float(t[bucket == b].mean()) if (bucket == b).any() else float("nan") for b in range(4)]
            rep.setdefault(str(d), {})[name] = dict(total=float(t.mean()), group=float(bg.mean()),
                                                    in_group=float(bi.mean()), by_count=by)
            print(f"  {name:<28} {t.mean():7.3f} {bg.mean():7.3f} {bi.mean():8.3f}   "
                  + "  ".join(f"{v:7.2f}" for v in by))
        share = [float((bucket == b).mean()) for b in range(4)]
        print(f"  {'(share of targets)':<28} {'':>7} {'':>7} {'':>8}   " + "  ".join(f"{v:7.3f}" for v in share))
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    c = sub.add_parser("cluster")
    c.add_argument("prefix")
    c.add_argument("--out", required=True)
    c.add_argument("--k", type=int, default=256, help="the sketch width K of examples/cooc_groups.tern")
    c.add_argument("--decay", type=float, default=0.5, help="weight of the block d positions back: decay^(d-1)")
    c.add_argument("--iters", type=int, default=25)
    c.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("tokens")
    s.add_argument("maps", nargs="*")
    s.add_argument("--train", type=int, required=True, help="the first TRAIN tokens are counted, the rest scored")
    s.add_argument("--test", type=int, default=0, help="score only this many tokens after them (0: all)")
    s.add_argument("--width", type=int, default=4, help="bytes per token id (4: uint32)")
    s.add_argument("--dist", type=int, nargs="+", default=[1, 3])
    s.add_argument("--alpha", type=float, default=20.0, help="p(g | c)'s interpolation weight of p(g)")
    s.add_argument("--json")
    a = p.parse_args(argv)
    dict(cluster=cluster, score=score)[a.stage](a)


if __name__ == "__main__":
    main()
