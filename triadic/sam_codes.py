"""Learned ternary codes for the generalizing triadic memory (README section 57, docs/sam.md).

Sections 2-7 and 42: a counter cube with sparse ternary codes (p signed positions of n), written by the delta rule,
answers a held-out city's country facts exactly when the city's code shares bits with its country's other cities,
and still memorizes every city's own facts. But the codes were hand-built ("the similarity is in the codes; the
memory only propagates it"). Here the codes are learned from raw features:

    city features   f_i = sqrt(a) mu_country + sqrt(1 - a) eps_i      (F dims; a: how much a city is its country)
    encoder         u = W2 relu(W1 f) (n scores), code = the top-p |u| positions with their signs
    memory          section 3's: float counter cube, delta writes C += x (x) y (x) (z - r / p^2), 4 passes,
                    read r = C x1 x x2 y, the top-p |r| with signs; relation and value codes random, fixed

Task as structured.py / delta.py: 10 countries x 20 cities, 5 per country held out (no facts stored), 50 country-level
relations (one value per country) and 50 city-level ones (one value per city), 15,000 facts. Exact recall: held-out
city -> country fact (generalization), stored city -> country fact, stored city -> own fact (memorization).

Training objective, on the stored cities only (a plain-write memory as a differentiable proxy; relation codes fixed):
    country   for a stored city and a country relation, read the facts of the OTHER stored cities and pick the right
              value among the 10 countries' (cross-entropy on cosines): the held-out situation, so codes must share
              bits within a country
    own       for a stored city and a city relation, read every city's own facts and pick its value among the 150
              cities': codes must stay distinct
Both reads' gradients reach the codes through reverse reads of the memory (no weights), then the top-p by a
straight-through estimate, then the encoder MLP, whose hidden layer needs credit from W2: that is where the rules
differ (as triadic/sam_mqar.py): bp (W2^T), fa (fixed random), kp (Kolen-Pollack), sam (the Self-Assembling Motif).
Also: `linear` (u = W f: one layer, its drive is local, no transport needed at all), `random` (an untrained random
MLP), `hand` (structured.py's hand-built codes with s shared bits, the ceiling).

    uv run python -m triadic.sam_codes --rules random,linear,bp,fa,kp,sam,hand --share 0.3,0.5 [--seeds 0,1,2]
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent.parent / "runs" / "triadic"
n, p = 300, 10
NC, CPC, HOLD = 10, 20, 5
RC, RS = 50, 50
F, HID = 64, 128
RULES = ("random", "linear", "bp", "fa", "kp", "sam", "hand")


def code_dense(pos, sg):
    v = np.zeros(n)
    v[pos] = sg
    return v


class Task:
    def __init__(self, share, seed):
        rng = np.random.default_rng(seed)
        self.rng = rng
        mu = rng.normal(0, 1, (NC, F))
        self.country = np.repeat(np.arange(NC), CPC)
        self.f = np.sqrt(share) * mu[self.country] + np.sqrt(1 - share) * rng.normal(0, 1, (NC * CPC, F))
        rc = lambda: code_dense(rng.choice(n, p, replace=False), rng.choice([-1.0, 1.0], p))
        self.rel = np.stack([rc() for _ in range(RC + RS)])                 # relation codes
        self.cval = np.stack([[rc() for _ in range(RC)] for _ in range(NC)])  # (NC, RC, n)
        self.sval = np.stack([[rc() for _ in range(RS)] for _ in range(NC * CPC)])  # (cities, RS, n)
        idx = np.arange(NC * CPC)
        self.stored, self.held = idx[idx % CPC >= HOLD], idx[idx % CPC < HOLD]

    def hand_codes(self, s, seed):
        """structured.py's codes: s signed positions shared by a country's cities, p - s identity positions."""
        rng = np.random.default_rng(seed + 77)
        X = np.zeros((NC * CPC, n))
        for c in range(NC):
            bp = rng.choice(n, s, replace=False)
            bs = rng.choice([-1.0, 1.0], s)
            for i in range(c * CPC, (c + 1) * CPC):
                ip = rng.choice(np.setdiff1d(np.arange(n), bp), p - s, replace=False)
                X[i, bp], X[i, ip] = bs, rng.choice([-1.0, 1.0], p - s)
        return X


def topp(u):
    """the top-p |u| positions of every row, with their signs (a dense -1/0/+1 array)."""
    out = np.zeros_like(u)
    idx = np.argsort(-np.abs(u), axis=1)[:, :p]
    rows = np.arange(len(u))[:, None]
    out[rows, idx] = np.sign(u[rows, idx])
    return out


class Encoder:
    def __init__(self, rule, seed, lr=1e-3, xscale=1.0):
        rng = np.random.default_rng(seed)
        self.rule, self.lr, self.xscale, self.t = rule, lr, xscale, 0
        g = lambda *s: rng.normal(0.0, 1.0 / np.sqrt(s[-1]), s)
        if rule == "linear":
            self.P = {"W": g(n, F)}
        else:
            self.P = {"W1": g(HID, F), "W2": g(n, HID)}
        if rule in ("fa", "kp"):
            self.P["B"] = g(HID, n)                     # feedback in place of W2^T
        if rule == "sam":
            self.P.update(Wb=g(HID, n), V=g(HID, HID), Vb=g(HID, HID))
        self.m = {k: np.zeros_like(v) for k, v in self.P.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.P.items()}

    def forward(self, f):
        if self.rule == "linear":
            return None, None, f @ self.P["W"].T
        h = f @ self.P["W1"].T
        a = np.maximum(h, 0.0)
        return h, a, a @ self.P["W2"].T

    def codes(self, f):
        return topp(self.forward(f)[2])

    def drives(self, f, e_u):
        """the drive on every matrix from the error e_u = -dL/du at the scores (straight through the top-p)."""
        P = self.P
        if self.rule == "linear":
            return {"W": e_u.T @ f}
        h, a, _ = self.forward(f)
        d = {"W2": e_u.T @ a}
        gate = (h > 0).astype(float)
        if self.rule == "bp":
            e_a = gate * (e_u @ P["W2"])
        elif self.rule in ("fa", "kp"):
            e_a = gate * (e_u @ P["B"].T)
            if self.rule == "kp":
                d["B"] = d["W2"].T
        else:                                           # SAM: Ab = Wb e_u, delivered to the hidden layer by Vb
            ab = e_u @ P["Wb"].T
            e_a = gate * (ab @ P["Vb"].T)
            d["Wb"] = (a @ P["V"].T).T @ e_u
            d["V"] = ab.T @ a
            d["Vb"] = a.T @ ab
        d["W1"] = e_a.T @ f
        return d

    def step(self, f, e_u):
        self.t += 1
        for k, D in self.drives(f, e_u).items():
            lr = self.lr * (self.xscale if k in ("Wb", "V", "Vb") else 1.0)
            g = -D
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            mh, vh = self.m[k] / (1 - 0.9 ** self.t), self.v[k] / (1 - 0.999 ** self.t)
            self.P[k] = self.P[k] - lr * mh / (np.sqrt(vh) + 1e-8)


def objective(task, X, rng, Q=64, beta=10.0, own=1.0):
    """the two reads on the stored cities' codes X (cities x n, dense trits): loss and -dL/dX (straight through);
    own: the weight of the own-fact read (0: the country read alone)."""
    st = task.stored
    Xs = X[st]
    eX = np.zeros_like(X)
    loss = 0.0
    # country: other stored cities' country facts; candidates: the 10 countries' values of relation r
    qi = rng.choice(len(st), Q)
    qr = rng.integers(0, RC, Q)
    xq = Xs[qi]
    A = xq @ Xs.T                                       # Q x stored: code overlaps
    A[np.arange(Q), qi] = 0.0                           # leave the query city out
    cs = task.country[st]
    Ak = np.stack([A[:, cs == k].sum(1) for k in range(NC)], 1)       # Q x NC
    Bq = task.rel[qr] @ task.rel[:RC].T                 # Q x RC: relation overlaps (fixed codes)
    Mk = (Bq @ task.cval.transpose(1, 0, 2).reshape(RC, -1)).reshape(Q, NC, n) / (p ** 2)   # sum_r B[q,r] CV[k,r]
    R = np.einsum("qk,qkn->qn", Ak, Mk)
    cand = task.cval[:, qr].transpose(1, 0, 2)          # Q x NC x n
    gR, l = _ce_cos(R, cand, task.country[st][qi], beta)
    loss += l
    gAk = np.einsum("qkn,qn->qk", Mk, gR)               # dL/dAk
    gA = gAk[:, cs]
    gA[np.arange(Q), qi] = 0.0
    np.add.at(eX, st[qi], -(gA @ Xs))                   # reverse reads: the query codes ...
    eX[st] += -(gA.T @ xq)                              # ... and the stored codes
    if own == 0:
        return loss, eX / Q
    # own: every stored city's own facts (itself included); candidates: the 150 cities' values of relation r
    qi = rng.choice(len(st), Q)
    qr = rng.integers(0, RS, Q)
    xq = Xs[qi]
    A = xq @ Xs.T
    Bq = task.rel[RC + qr] @ task.rel[RC:].T            # Q x RS
    SV = task.sval[st]                                  # stored x RS x n
    Mc = (Bq @ SV.transpose(1, 0, 2).reshape(RS, -1)).reshape(Q, len(st), n) / (p ** 2)
    R = np.einsum("qc,qcn->qn", A, Mc)
    cand = SV[:, qr].transpose(1, 0, 2)                 # Q x stored x n
    gR, l = _ce_cos(R, cand, qi, beta)
    loss += own * l
    gR = own * gR
    gA = np.einsum("qcn,qn->qc", Mc, gR)
    np.add.at(eX, st[qi], -(gA @ Xs))
    eX[st] += -(gA.T @ xq)
    return loss, eX / Q


def _ce_cos(R, cand, target, beta):
    """cross-entropy over beta cos(R, cand_j); returns dL/dR (per query, summed later) and the mean loss."""
    Q = len(R)
    rn = np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
    cn = np.linalg.norm(cand, axis=2) + 1e-9
    cos = np.einsum("qn,qjn->qj", R, cand, optimize=True) / (rn * cn)
    z = beta * cos
    z -= z.max(1, keepdims=True)
    pr = np.exp(z)
    pr /= pr.sum(1, keepdims=True)
    loss = float(-np.log(pr[np.arange(Q), target] + 1e-12).mean())
    gz = pr.copy()
    gz[np.arange(Q), target] -= 1.0                     # dL/dz
    gcos = beta * gz
    u = R / rn
    gR = (np.einsum("qj,qjn->qn", gcos / cn, cand, optimize=True) - (gcos * cos).sum(1, keepdims=True) * u) / rn
    return gR, loss


def evaluate(task, X, seed, passes=4, nq=300):
    """section 3's memory: delta writes of all 15,000 facts, `passes` passes; exact recall of the three kinds."""
    rng = np.random.default_rng(seed + 5)
    C = np.zeros(n ** 3, np.float32)
    ar = np.arange(n)
    sp = [np.flatnonzero(x) for x in X]                 # code positions
    rp = [np.flatnonzero(r) for r in task.rel]

    def addr(i, r):
        rows = (sp[i][:, None] * n * n + rp[r][None, :] * n).ravel()
        w = (X[i, sp[i]][:, None] * task.rel[r, rp[r]][None, :]).ravel().astype(np.float32)
        return rows[:, None] + ar, w

    facts = [(i, r, task.cval[task.country[i], r]) for i in task.stored for r in range(RC)]
    facts += [(i, RC + r, task.sval[i, r]) for i in task.stored for r in range(RS)]
    for _ in range(passes):
        for t in rng.permutation(len(facts)):
            i, r, z = facts[t]
            idx, w = addr(i, r)
            est = (w[:, None] * C[idx]).sum(0) / p ** 2
            C[idx] += w[:, None] * (z - est).astype(np.float32)

    def score(qs):
        ex = 0
        for i, r, z in qs:
            idx, w = addr(i, r)
            rd = (w[:, None] * C[idx]).sum(0)
            ex += np.array_equal(topp(rd[None])[0], z)
        return ex / len(qs)

    pick = lambda L: rng.choice(L, nq)
    G = [(i, r, task.cval[task.country[i], r]) for i, r in zip(pick(task.held), rng.integers(0, RC, nq))]
    K = [(i, r, task.cval[task.country[i], r]) for i, r in zip(pick(task.stored), rng.integers(0, RC, nq))]
    S = [(i, RC + r, task.sval[i, r]) for i, r in zip(pick(task.stored), rng.integers(0, RS, nq))]
    return dict(heldout_country=score(G), stored_country=score(K), stored_own=score(S))


def overlap_stats(task, X):
    """mean number of shared (position, sign) code entries: same country vs different country."""
    O = (X[:, None, :] * X[None, :, :] > 0).sum(-1)
    same = task.country[:, None] == task.country[None, :]
    off = ~np.eye(len(X), dtype=bool)
    return float(O[same & off].mean()), float(O[~same].mean())


def run(job):
    rule, share, seed, steps, kw = job
    t0 = time.perf_counter()
    task = Task(share, seed)
    curve = []
    if rule == "hand":
        X = task.hand_codes(kw.get("s", 4), seed)
    else:
        enc = Encoder(rule, seed + 1, lr=kw.get("lr", 1e-3), xscale=kw.get("xscale", 1.0))
        rng = np.random.default_rng(seed + 2)
        if rule != "random":
            for s in range(steps):
                X = enc.codes(task.f)
                loss, eX = objective(task, X, rng, own=kw.get("own", 1.0))
                enc.step(task.f, eX)                    # straight through the top-p: e_u = e_X
                if s % 100 == 99:
                    curve.append((s + 1, loss))
        X = enc.codes(task.f)
    same, diff = overlap_stats(task, X)
    out = dict(rule=rule, share=share, seed=seed, kw=kw, curve=curve, overlap_same=same, overlap_diff=diff,
               **evaluate(task, X, seed))
    out["secs"] = time.perf_counter() - t0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rules", default=",".join(RULES))
    ap.add_argument("--share", default="0.3,0.5")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--xscale", type=float, default=1.0)
    ap.add_argument("--own", type=float, default=1.0, help="weight of the own-fact read in the objective")
    ap.add_argument("--s", type=int, default=4, help="hand: shared bits of the hand-built codes")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="sam_codes")
    a = ap.parse_args()
    kw = dict(lr=a.lr, xscale=a.xscale, s=a.s, own=a.own)
    jobs = [(r, float(sh), int(sd), a.steps, kw) for r in a.rules.split(",") for sh in a.share.split(",")
            for sd in a.seeds.split(",")]
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(run, jobs):
            print(f"{r['rule']:6s} share {r['share']:.1f} seed {r['seed']}: held-out -> country {r['heldout_country']:.2f}"
                  f"  stored -> country {r['stored_country']:.2f}  own {r['stored_own']:.2f}  overlap same/diff "
                  f"{r['overlap_same']:.1f}/{r['overlap_diff']:.1f} ({r['secs']:.0f} s)", flush=True)
            rows.append(r)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{a.tag}.json").write_text(json.dumps(rows, indent=1))
    print("\n| rule | share | held-out -> country | stored -> country | stored -> own | shared entries same / other country |")
    print("|---|---|---|---|---|---|")
    for rule in dict.fromkeys(r["rule"] for r in rows):
        for sh in dict.fromkeys(r["share"] for r in rows):
            sel = [r for r in rows if r["rule"] == rule and r["share"] == sh]
            m = lambda k: f"{np.mean([r[k] for r in sel]):.2f} ± {np.std([r[k] for r in sel], ddof=1) if len(sel) > 1 else 0:.2f}"
            print(f"| {rule} | {sh} | {m('heldout_country')} | {m('stored_country')} | {m('stored_own')} | "
                  f"{np.mean([r['overlap_same'] for r in sel]):.1f} / {np.mean([r['overlap_diff'] for r in sel]):.1f} |")


if __name__ == "__main__":
    main()
