"""Learned ternary codes in the triadic memory sims' format (triadic/structured.py, creating_gen.py; README sections 2,
42): a code is (positions, signs), p sorted positions in 0..n-1 and their signs (int8 +-1), as structured.py's `sortc`
returns, with n = the SAE's m and p = its k (or fewer: --p keeps the p largest |pre|).

    uv run python -m sae.triadic --sae runs/sae/l6-trit-k32.npz --acts runs/acts/mix-l6 --rows 200000 \\
        --tokens 50 --out runs/sae/l6-codes.npz
    uv run python -m sae.triadic --demo runs/sae/l6-codes.npz

The export holds per-occurrence codes (`pos`, `sign`: (N, p), with `tok`, `off`, `text` labels) of the --tokens most
frequent token ids (at most --per-token occurrences each), and per token a consensus code (`tok_pos`, `tok_sign`:
the p latents with the largest |sum of signed occurrence codes|, with that sum's sign): learned analogues of the hand-built
codes of section 2, where a city's code is its country's shared bits plus identity bits. `load_codes` gives them as
structured.py's (pos, sign) tuples.

The demo is a sparse triadic counter memory (section 2's ternary counter cube, C += x (x) y (x) z, a read is the top p
of |sum over the p^2 rows C[i, j, :]| with signs; stored as sorted keys, since n^3 cells at n = m don't fit): it
writes (token code, relation, value) with a random value code per token, then queries with the token's own
consensus code (exact recall) and with the codes of its individual occurrences (contexts the memory never saw: does a
context's learned code retrieve its token's fact?), against a random-code baseline.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import model as SM
from .train import DumpRows


def sortc(pos, sg):
    o = np.argsort(pos)
    return np.asarray(pos)[o].astype(np.int64), np.asarray(sg)[o].astype(np.int8)


def codes_of(p, cfg, x, n_keep=None):
    """(pos (N, p) int32 sorted, sign (N, p) int8) of raw rows x: the trit codes' nonzeros (topk: the active latents,
    sign +1), the p = n_keep (default k) of largest score."""
    idx, vals, score, _ = SM.encode(p, cfg, x)
    k = idx.shape[1] if n_keep is None else min(n_keep, idx.shape[1])
    o = np.argsort(-score, axis=1)[:, :k]
    pos = np.take_along_axis(idx, o, axis=1)
    sg = np.sign(np.take_along_axis(vals, o, axis=1)).astype(np.int8)
    sg[sg == 0] = 1
    s = np.argsort(pos, axis=1)
    return np.take_along_axis(pos, s, axis=1).astype(np.int32), np.take_along_axis(sg, s, axis=1)


def consensus(pos, sign, n, p):
    """One code from several: the p positions of largest |sum of signs|, with the sum's sign."""
    acc = np.zeros(n, np.int64)
    np.add.at(acc, pos.reshape(-1), sign.reshape(-1).astype(np.int64))
    cnt = np.zeros(n, np.int64)
    np.add.at(cnt, pos.reshape(-1), 1)
    top = np.lexsort((-cnt, -np.abs(acc)))[:p]           # ties: the more frequent latent
    sg = np.sign(acc[top])
    sg[sg == 0] = 1
    return sortc(top, sg)


def export(p, cfg, dump, rows=200_000, n_tokens=50, per_token=64, n_keep=None, min_pos=0, ctx=8, seed=0):
    from .features import Decoder, context, find_tokenizer
    src = DumpRows(dump, range(dump.n_shards), min_pos)
    xs, toks, offs, got = [], [], [], 0
    for i in src.shards:
        r = src.load(i)
        xs.append(r.x[:rows - got])
        toks.append(r.tok[:rows - got])
        offs.append(r.off[:rows - got])
        got += len(xs[-1])
        if got >= rows:
            break
    x, tok, off = np.concatenate(xs), np.concatenate(toks), np.concatenate(offs)
    ids, cnt = np.unique(tok, return_counts=True)
    chosen = ids[np.argsort(-cnt, kind="stable")[:n_tokens]]
    rng = np.random.default_rng(seed)
    sel = np.concatenate([rng.permutation(np.nonzero(tok == t)[0])[:per_token] for t in chosen])
    pos, sign = codes_of(p, cfg, x[sel], n_keep)
    P = pos.shape[1]
    tp, ts = zip(*[consensus(pos[tok[sel] == t], sign[tok[sel] == t], cfg.m, P) for t in chosen])
    data = np.memmap(dump.meta["bin"], dtype=np.uint16, mode="r")
    dec = Decoder(find_tokenizer(dump, None))
    return dict(n=np.int64(cfg.m), p=np.int64(P), pos=pos, sign=sign, tok=tok[sel].astype(np.int32),
                off=off[sel].astype(np.int64), text=np.array([context(data, dec, o, ctx) for o in off[sel]]),
                tokens=chosen.astype(np.int32), token_text=np.array([dec([t]) for t in chosen]),
                tok_pos=np.array(tp, np.int32), tok_sign=np.array(ts, np.int8),
                kind=np.array(cfg.kind), layer=np.int64(dump.layer))


def load_codes(path):
    """The export as the sims' format: dict(n, p, occurrences=[(pos, sign)], tokens=[(pos, sign)], labels...)."""
    z = np.load(path)
    return dict(n=int(z["n"]), p=int(z["p"]), occurrences=[sortc(a, b) for a, b in zip(z["pos"], z["sign"])],
                tokens=[sortc(a, b) for a, b in zip(z["tok_pos"], z["tok_sign"])], tok=z["tok"],
                token_ids=z["tokens"], token_text=list(z["token_text"]), text=list(z["text"]))


class SparseCube:
    """Section 2's ternary counter cube C[i, j, k] += sx_i sy_j sz_k, stored sparsely (keys (i n + j) n + k)."""

    def __init__(self, n):
        self.n = n
        self.keys = np.zeros(0, np.int64)
        self.vals = np.zeros(0, np.int64)
        self._k, self._v = [], []

    def write(self, x, y, z):
        n = self.n
        f = ((x[0][:, None, None] * n + y[0][None, :, None]) * n + z[0][None, None, :]).ravel()
        s = (x[1][:, None, None].astype(np.int64) * y[1][None, :, None] * z[1][None, None, :]).ravel()
        self._k.append(f)
        self._v.append(s)

    def seal(self):
        k = np.concatenate([self.keys] + self._k)
        v = np.concatenate([self.vals] + self._v)
        self.keys, inv = np.unique(k, return_inverse=True)
        self.vals = np.bincount(inv, weights=v).astype(np.int64)
        self._k, self._v = [], []

    def read(self, x, y, p):
        n = self.n
        bases = ((np.asarray(x[0], np.int64)[:, None] * n + np.asarray(y[0], np.int64)[None, :]) * n).ravel()
        w = (np.asarray(x[1], np.int64)[:, None] * np.asarray(y[1], np.int64)[None, :]).ravel()
        a = np.searchsorted(self.keys, bases)
        lens = np.searchsorted(self.keys, bases + n) - a
        ix = np.repeat(a, lens) + np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
        r = np.bincount(self.keys[ix] - np.repeat(bases, lens), weights=np.repeat(w, lens) * self.vals[ix],
                        minlength=n).astype(np.int64)
        top = np.argsort(-np.abs(r), kind="stable")[:p]
        return sortc(top, np.sign(r[top]))


def exact(a, b):
    return bool(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))


def demo(path, seed=0, queries=200):
    c = load_codes(path)
    n, p = c["n"], c["p"]
    rng = np.random.default_rng(seed)

    def rnd():
        return sortc(rng.choice(n, p, replace=False), rng.choice([-1, 1], p))

    rel = rnd()
    vals = [rnd() for _ in c["tokens"]]
    cube = SparseCube(n)
    for x, z in zip(c["tokens"], vals):
        cube.write(x, rel, z)
    cube.seal()
    which = {int(t): j for j, t in enumerate(c["token_ids"])}
    own = float(np.mean([exact(cube.read(x, rel, p), z) for x, z in zip(c["tokens"], vals)]))
    occ = rng.permutation(len(c["occurrences"]))[:queries]
    hit, ov, ov_code = [], [], []
    for o in occ:
        j = which[int(c["tok"][o])]
        got = cube.read(c["occurrences"][o], rel, p)
        hit.append(exact(got, vals[j]))
        ov.append(len(set(zip(got[0], got[1])) & set(zip(vals[j][0], vals[j][1]))) / p)
        ov_code.append(len(set(zip(*c["occurrences"][o])) & set(zip(*c["tokens"][j]))) / p)
    base = float(np.mean([exact(cube.read(rnd(), rel, p), vals[0]) for _ in range(20)]))
    res = dict(n=n, p=p, facts=len(vals), own_exact=own, occurrence_exact=float(np.mean(hit)),
               occurrence_overlap=float(np.mean(ov)), occurrence_code_vs_token_code=float(np.mean(ov_code)),
               random_query_exact=base)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sae")
    ap.add_argument("--acts")
    ap.add_argument("--rows", type=int, default=200_000)
    ap.add_argument("--tokens", type=int, default=50)
    ap.add_argument("--per-token", type=int, default=64)
    ap.add_argument("--p", type=int, default=None, help="positions per code (default k)")
    ap.add_argument("--min-pos", type=int, default=None)
    ap.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--out")
    ap.add_argument("--demo", help="run the memory demo on an export")
    a = ap.parse_args(argv)
    if a.demo:
        print(json.dumps(demo(a.demo), indent=2))
        return
    import mlx.core as mx
    from .acts import Dump
    mx.set_default_device(mx.gpu if a.device == "gpu" else mx.cpu)
    p, cfg, meta = SM.load(a.sae)
    ex = export(p, cfg, Dump(a.acts), a.rows, a.tokens, a.per_token, a.p,
                meta.get("min_pos", 0) if a.min_pos is None else a.min_pos)
    out = a.out or str(a.sae) + ".codes.npz"
    np.savez(out, **ex)
    print(f"wrote {out}: {len(ex['pos'])} occurrence codes of {len(ex['tokens'])} tokens, n {ex['n']} p {ex['p']}")


if __name__ == "__main__":
    main()
