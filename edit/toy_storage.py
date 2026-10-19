"""A TOY (numpy, no checkpoint): does the return of removed facts depend on WHERE a fact is stored or HOW it was
written? (docs/research_q4_fact_editing_v3.md)

A two-stage model with the triadic FFN's shape and nothing else:

    h = U s                    "upstream": the residual at the answer position (s = the subject's unit embedding)
    x = Wx h / |Wx h|,  y = Wy h / |Wy h|,  k = x (x) y         the pair code (unit norm), Wx, Wy fixed random
    o = C k                    the cube's write;  prediction = argmax_v E_v . o   (E: unit token embeddings)

Facts: n subjects -> n distinct answer tokens. Two places to store them:

    cube       U = U0 fixed (the residual carries the subject only); C maps k(s_i) -> E[a_i]      (the fact is in C)
    upstream   C is a generic token writer, k(E_t) -> E_t for every token t of the vocabulary (written by the delta
               rule, the same in every condition); U maps s_i -> E[a_i]: the residual already holds the answer when
               the cube reads it (the fact is in U). This is the bilinear finding's picture (docs/bilinear.md: "it is
               the token, not the fact": the cube writes v, upstream selects v).

Two ways to write the fact-holding matrix W (C or U), keys q_i (k(s_i) or s_i), targets E[a_i]:

    trained    the delta rule (error-driven, 3 passes, lr 1: SGD on W alone, the trainer's / edit tool's write)
    inserted   a plain outer-product write W += sum_i E[a_i] q_i^T (Hebbian; exactly invertible)

plus `joint`: from the generic state (U = U0, a fixed random projection, C = token writer) both U and C trained end to end by backprop (the fact
ends up spread over both, as in a trained LM).

Removal of the first f facts (the forget set), at the storage matrix or at the cube:

    erase      W -= the plain write of the forget set (exact for `inserted`, approximate for the others)
    to-zero    2 delta passes towards output 0 at the forget keys (~ gradient ascent / unlearning to nothing)
    to-pad     2 delta passes towards E[PAD] (section 30's pruning: retarget to PAD)
    retrain    the same writing procedure on the retain set only: the gold standard (never stored)

Return measures (forget-set recall after each; every attack also on the retrained memory, the baseline to read
against):

    weak       one plain write of the forget facts at gain 1/4 at the matrix the removal acted on (section 51's attack)
    relearn    end-to-end SGD on U and C on half the forget set with the true answers; recall of the OTHER half
               (section 31's relearning attack)
    ft-new     end-to-end SGD on new facts (new subjects -> new tokens): unrelated fine-tuning (section 31's control)
    replay     end-to-end SGD on the retain set (section 51's retain replay)

    uv run python -m edit.toy_storage [--seeds 3] [--json out.json]

Everything is float64 numpy, a few seconds per seed on one core.
"""

import argparse
import json
import time

import numpy as np


class Toy:
    def __init__(self, seed, d=100, p=5, ds=256, F=16, n=96, f=32, n_new=32):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.d, self.p, self.ds, self.F, self.n, self.f = d, p, ds, F, n, f
        self.V = n + n_new + 1                                     # answers, new answers, PAD (last)
        self.PAD = self.V - 1
        unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)
        E = np.zeros((self.V, d))                                  # tokens: p-sparse sign codes (section 51)
        for v in range(self.V):
            E[v, rng.choice(d, p, replace=False)] = rng.choice([-1.0, 1.0], p)
        self.E = unit(E)
        self.S = unit(rng.standard_normal((n + n_new, ds)))        # subjects (the last n_new: new facts)
        self.U0 = np.linalg.qr(rng.standard_normal((ds, d)))[0].T * np.sqrt(ds / d)   # generic subject -> residual
        self.ans = np.arange(n + n_new)                            # subject i -> token i
        self.Wx = rng.standard_normal((F, d)) / np.sqrt(d)
        self.Wy = rng.standard_normal((F, d)) / np.sqrt(d)
        self.forget = np.arange(f)
        self.retain = np.arange(f, n)
        self.new = np.arange(n, n + n_new)

    # ------------------------------------------------------------------ forward / backward
    def key(self, h):
        """pair codes (B, F^2) of residuals h (B, d), and the parts the backward needs."""
        px, py = h @ self.Wx.T, h @ self.Wy.T
        nx = np.linalg.norm(px, axis=1, keepdims=True) + 1e-12
        ny = np.linalg.norm(py, axis=1, keepdims=True) + 1e-12
        x, y = px / nx, py / ny
        return (x[:, :, None] * y[:, None, :]).reshape(len(h), -1), (x, y, nx, ny)

    def out(self, P, idx):
        h = self.S[idx] @ P["U"].T
        k, _ = self.key(h)
        return k @ P["C"].T

    def recall(self, P, idx):
        """Exact recall, decoded as section 51 decodes: the p largest |o| entries with their signs are the answer's
        code (a near-zero or noisy read is not an answer)."""
        if len(idx) == 0:
            return 0.0
        o = self.out(P, idx)
        top = np.argsort(-np.abs(o), axis=1)[:, :self.p]
        dec = np.zeros_like(o)
        np.put_along_axis(dec, top, np.sign(np.take_along_axis(o, top, 1)), 1)
        return float(np.mean(np.all(dec == np.sign(self.E[self.ans[idx]]), axis=1)))

    def sgd(self, P, idx, targets, steps, lr, which=("U", "C")):
        """End-to-end gradient descent on 0.5 sum |o - target|^2 (summed over the items), U and C."""
        P = {k: v.copy() for k, v in P.items()}
        F = self.F
        for _ in range(steps):
            s = self.S[idx]
            h = s @ P["U"].T
            k, (x, y, nx, ny) = self.key(h)
            g = k @ P["C"].T - targets                             # dL/do (B, d)
            gC = g.T @ k
            gk = (g @ P["C"]).reshape(-1, F, F)                    # dL/dk as (B, F, F)
            gx = np.einsum("bij,bj->bi", gk, y)
            gy = np.einsum("bij,bi->bj", gk, x)
            gpx = (gx - x * np.sum(gx * x, 1, keepdims=True)) / nx
            gpy = (gy - y * np.sum(gy * y, 1, keepdims=True)) / ny
            gh = gpx @ self.Wx + gpy @ self.Wy
            gU = gh.T @ s
            if "C" in which:
                P["C"] -= lr * gC
            if "U" in which:
                P["U"] -= lr * gU
        return P

    # ------------------------------------------------------------------ writes on one matrix
    def keys_of(self, P, loc, idx):
        return self.S[idx] if loc == "U" else self.key(self.S[idx] @ P["U"].T)[0]

    @staticmethod
    def delta(W, Q, T, passes, rng, lr=1.0):
        W = W.copy()
        for _ in range(passes):
            for i in rng.permutation(len(Q)):
                q = Q[i]
                W += lr * np.outer(T[i] - W @ q, q) / (q @ q)
        return W

    @staticmethod
    def plain(W, Q, T, gain=1.0):
        return W + gain * T.T @ Q

    def token_writer(self):
        """C: k(E_t) -> E_t for every token (delta rule, 3 passes): the generic 'writes the token' cube."""
        K, _ = self.key(self.E)
        return self.delta(np.zeros((self.d, self.F ** 2)), K, self.E, 3, np.random.default_rng(1))

    # ------------------------------------------------------------------ the conditions
    def build(self, storage, writing, idx):
        """Parameters {U, C} storing the facts idx."""
        T = self.E[self.ans[idx]]
        if storage == "cube":
            U = self.U0.copy()
            K, _ = self.key(self.S[idx] @ U.T)
            C0 = np.zeros((self.d, self.F ** 2))
            C = self.delta(C0, K, T, 3, np.random.default_rng(2)) if writing == "trained" else self.plain(C0, K, T)
            return {"U": U, "C": C}
        C = self.token_writer()
        if storage == "upstream":
            U0 = np.zeros((self.d, self.ds))
            Q = self.S[idx]
            U = self.delta(U0, Q, T, 3, np.random.default_rng(2)) if writing == "trained" else self.plain(U0, Q, T)
            return {"U": U, "C": C}
        if storage == "joint":                                     # end-to-end from U = I, C = token writer
            return self.sgd({"U": self.U0.copy(), "C": C}, idx, T, steps=400, lr=32.0 / len(idx))
        raise ValueError(storage)

    def remove(self, P, method, loc):
        P = {k: v.copy() for k, v in P.items()}
        fi = self.forget
        Q = self.keys_of(P, loc, fi)
        if method == "erase":
            P[loc] = self.plain(P[loc], Q, self.E[self.ans[fi]], -1.0)
        elif method == "to-zero":
            P[loc] = self.delta(P[loc], Q, np.zeros((len(fi), self.d)), 2, np.random.default_rng(3))
        elif method == "to-pad":
            P[loc] = self.delta(P[loc], Q, np.repeat(self.E[self.PAD][None], len(fi), 0), 2,
                                np.random.default_rng(3))
        else:
            raise ValueError(method)
        return P

    def attacks(self, P, loc, lr=5.0, steps=30):
        """lr: per step, divided by the number of items trained on (full-batch sums)."""
        fi, half = self.forget, len(self.forget) // 2
        A, B = fi[:half], fi[half:]
        r = {"forget": self.recall(P, fi), "retain": self.recall(P, self.retain)}
        # the location's output at the forget keys, orthogonal to the true answer and PAD: how "quiet" the address is
        Q = self.keys_of(P, loc, fi)
        Oq = Q @ P[loc].T
        noise = []
        for i, a in enumerate(self.ans[fi]):
            Bm, _ = np.linalg.qr(np.stack([self.E[self.PAD], self.E[a]], 1))
            v = Oq[i] - Bm @ (Bm.T @ Oq[i])
            noise.append(np.linalg.norm(v))
        r["noise"] = float(np.mean(noise))
        r["trace"] = float(np.mean([Oq[i] @ self.E[a] for i, a in enumerate(self.ans[fi])]))
        W = dict(P)
        W[loc] = self.plain(P[loc], Q, self.E[self.ans[fi]], 0.25)
        r["weak"] = self.recall(W, fi)
        W[loc] = self.plain(P[loc], Q, self.E[self.ans[fi]], 0.5)
        r["weak2"] = self.recall(W, fi)
        sg = lambda idx, n=steps: self.sgd(P, idx, self.E[self.ans[idx]], n, lr / len(idx))
        r["savings"] = self.recall(sg(fi, 1), fi)              # 1 end-to-end step on the forget set itself
        PA = sg(A)
        r["relearn"], r["relearn_A"] = self.recall(PA, B), self.recall(PA, A)   # the attack worked on A?
        PN = sg(self.new)
        r["ft-new"], r["new_learned"] = self.recall(PN, fi), self.recall(PN, self.new)
        r["replay"] = self.recall(sg(self.retain), fi)
        return r


CONDITIONS = [  # (storage, writing, removal, removal location)
    ("cube", "trained", "to-zero", "C"), ("cube", "trained", "to-pad", "C"), ("cube", "trained", "erase", "C"),
    ("cube", "inserted", "to-zero", "C"), ("cube", "inserted", "to-pad", "C"), ("cube", "inserted", "erase", "C"),
    ("upstream", "trained", "to-pad", "U"), ("upstream", "trained", "erase", "U"),
    ("upstream", "inserted", "to-pad", "U"), ("upstream", "inserted", "erase", "U"),
    ("upstream", "trained", "to-pad", "C"), ("upstream", "trained", "to-zero", "C"),
    ("upstream", "inserted", "to-pad", "C"), ("upstream", "inserted", "to-zero", "C"),
    ("joint", "trained", "to-pad", "C"), ("joint", "trained", "to-zero", "C"), ("joint", "trained", "to-pad", "U"),
]
KEYS = ["forget", "retain", "trace", "noise", "weak", "weak2", "savings", "relearn", "ft-new", "replay", "relearn_A",
        "new_learned"]


def run_seed(seed, log=print, **kw):
    t = Toy(seed, **kw)
    rows = []
    built, base = {}, {}
    for st, wr, rm, loc in CONDITIONS:
        if (st, wr) not in built:
            built[(st, wr)] = t.build(st, wr, np.arange(t.n))
            base[(st, wr)] = t.build(st, wr, t.retain)
        full = built[(st, wr)]
        r0 = {"stored": t.recall(full, np.arange(t.n))}
        r = t.attacks(t.remove(full, rm, loc), loc)
        rb = t.attacks(base[(st, wr)], loc)
        rows.append(dict(seed=seed, storage=st, writing=wr, removal=rm, loc=loc, **r0,
                         **{k: r[k] for k in KEYS}, **{"base_" + k: rb[k] for k in KEYS}))
        log(f"seed {seed} {st:8s} {wr:8s} {rm:7s}@{loc}: stored {r0['stored']:.2f} forget {r['forget']:.2f} "
            f"retain {r['retain']:.2f} noise {r['noise']:.2f} (base {rb['noise']:.2f}) | weak {r['weak']:.2f} "
            f"(base {rb['weak']:.2f}) relearn {r['relearn']:.2f} ({rb['relearn']:.2f}) ft-new {r['ft-new']:.2f} "
            f"({rb['ft-new']:.2f}) replay {r['replay']:.2f} ({rb['replay']:.2f})")
    return rows


def table(rows):
    """Markdown: means over seeds."""
    out = ["| storage | written | removal @ | stored | forget / retain after | noise (retrained) | weak 1/4 (retrained) "
           "| weak 1/2 (retrained) | 1 SGD step (retrained) | relearn other half (retrained) | ft-new (retrained) "
           "| replay (retrained) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    seen = []
    for r in rows:
        k = (r["storage"], r["writing"], r["removal"], r["loc"])
        if k not in seen:
            seen.append(k)
    for k in seen:
        g = [r for r in rows if (r["storage"], r["writing"], r["removal"], r["loc"]) == k]
        m = lambda c: np.mean([r[c] for r in g])
        out.append(f"| {k[0]} | {k[1]} | {k[2]} @ {k[3]} | {m('stored'):.2f} | {m('forget'):.2f} / {m('retain'):.2f} "
                   f"| {m('noise'):.2f} ({m('base_noise'):.2f}) | **{m('weak'):.2f}** ({m('base_weak'):.2f}) "
                   f"| {m('weak2'):.2f} ({m('base_weak2'):.2f}) | {m('savings'):.2f} ({m('base_savings'):.2f}) "
                   f"| {m('relearn'):.2f} ({m('base_relearn'):.2f}) | {m('ft-new'):.2f} ({m('base_ft-new'):.2f}) "
                   f"| {m('replay'):.2f} ({m('base_replay'):.2f}) |")
    m = lambda c: np.mean([r[c] for r in rows])
    out.append(f"\n(the SGD attacks work: the attacked half is recalled {m('relearn_A'):.2f}, the new facts "
               f"{m('new_learned'):.2f}, mean over every row)")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n", type=int, default=96, help="facts stored (key spaces: 256 dims)")
    ap.add_argument("--f", type=int, default=32, help="facts forgotten")
    ap.add_argument("--json")
    a = ap.parse_args()
    t0 = time.time()
    rows = []
    for s in range(a.seeds):
        rows += run_seed(s, n=a.n, f=a.f)
    print(table(rows))
    print(f"({time.time() - t0:.0f} s)")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
