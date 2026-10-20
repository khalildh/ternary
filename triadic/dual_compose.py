"""Compositional generalization with two memories (README section 62): can the frame answer a city whose combination
of attributes was never stored?

Section 58's city task has one attribute (country): its held-out generalization is classifying a new city's country,
which a nearest-centroid classifier on the raw features already does (0.99 at share 0.3). Here cities have two
independent attributes, country (10) and climate (4):

    features   f = sqrt(a) mu_country + sqrt(a) nu_climate + sqrt(1 - 2a) eps        (F = 64 dims)
    facts      30 country-level relations (one value per country), 30 climate-level ones (one per climate), 30
               city-level ones (one per city): random sparse ternary codes, written to section 3's delta-rule cube
    cities     5 per (country, climate); one combination per country never stored (climate = country mod 4: 10
               unseen combinations, 50 cities), one city of every other combination held out (30 cities), the rest
               (120 cities, 10,800 facts) stored

Queries: an unseen-combination city's country and climate facts (compositional), a held-out city of a seen
combination (in-distribution), a stored city's own facts (exact recall). Systems, all decoded against the lexicon:

    E alone           random codes per city: exact, no generalization
    G alone           one cube over flyhash codes of the features (shared codes: a read blends similar cities)
    nearest city      the nearest stored city's facts (raw features, cosine): copy a neighbour
    flat frame        Overmann frames over the stored combinations: a group per (country, climate) signature
                      recovered from the stored facts, one default memory of (group, relation) -> value, the query's
                      group by nearest centroid
    factored frame    two frames, one per attribute: groups recovered from each relation kind's shared values, two
                      default memories, two classifiers (nearest centroid on the raw features, or a vote of flyhash
                      overlaps); own facts in E either way
    explain away      the factored frame, the country classified after removing the climate: the query's climate
                      by nearest centroid, its mean subtracted, then the nearest country centroid of the stored
                      cities' features with their own climate means subtracted

    uv run python -m triadic.dual_compose [--share 0.25] [--seeds 0,1,2,3,4]
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from triadic import sam_codes as M
from triadic.dual_memory import cube, flyhash

n, p = M.n, M.p
NC, NK, PER = 10, 4, 5
RC, RK, RS = 30, 30, 30
F = 64


class Task:
    def __init__(self, share, seed):
        rng = np.random.default_rng(seed)
        self.country = np.repeat(np.arange(NC), NK * PER)
        self.climate = np.tile(np.repeat(np.arange(NK), PER), NC)
        mu, nu = rng.normal(0, 1, (NC, F)), rng.normal(0, 1, (NK, F))
        self.f = (np.sqrt(share) * mu[self.country] + np.sqrt(share) * nu[self.climate]
                  + np.sqrt(1 - 2 * share) * rng.normal(0, 1, (len(self.country), F)))
        rc = lambda: M.code_dense(rng.choice(n, p, replace=False), rng.choice([-1.0, 1.0], p))
        self.rel = np.stack([rc() for _ in range(RC + RK + RS)])
        self.cval = np.stack([[rc() for _ in range(RC)] for _ in range(NC)])
        self.kval = np.stack([[rc() for _ in range(RK)] for _ in range(NK)])
        self.sval = np.stack([[rc() for _ in range(RS)] for _ in range(len(self.country))])
        within = np.tile(np.arange(PER), NC * NK)
        unseen = self.climate == self.country % NK
        self.novel = np.flatnonzero(unseen)
        self.held = np.flatnonzero(~unseen & (within == 0))
        self.stored = np.flatnonzero(~unseen & (within > 0))

    def target(self, i, r):
        if r < RC:
            return self.cval[self.country[i], r]
        if r < RC + RK:
            return self.kval[self.climate[i], r - RC]
        return self.sval[i, r - RC - RK]

    def lexicon(self, r):
        if r < RC:
            return self.cval[:, r]
        if r < RC + RK:
            return self.kval[:, r - RC]
        return self.sval[self.stored, r - RC - RK]

    def decode(self, rd, r):
        lex = self.lexicon(r)
        cs = lex @ rd / (np.linalg.norm(rd) * np.sqrt(p) + 1e-9)
        j = int(np.argmax(cs))
        return lex[j], float(cs[j])


def groups(task, lo, hi):
    """stored cities grouped by their values on relations lo..hi (the first 3): an attribute recovered from facts"""
    sig, g = {}, np.full(len(task.country), -1)
    for i in task.stored:
        key = tuple(int(np.flatnonzero(task.target(i, r))[0]) for r in range(lo, lo + 3))
        g[i] = sig.setdefault(key, len(sig))
    return g, len(sig)


def run(job):
    share, seed = job
    t0 = time.perf_counter()
    task = Task(share, seed)
    st = task.stored
    allf = [(i, r, task.target(i, r)) for i in st for r in range(RC + RK + RS)]
    own = [f for f in allf if f[1] >= RC + RK]
    rng = np.random.default_rng(seed + 123)
    XE = M.topp(rng.normal(0, 1, (len(task.country), n)))
    E = cube(XE, task.rel, allf, seed=seed)
    E_own = cube(XE, task.rel, own, seed=seed)
    fly = flyhash(task.f, seed)
    G = cube(fly, task.rel, allf, seed=seed)
    fn = task.f / np.linalg.norm(task.f, axis=1, keepdims=True)

    def centroid(g, K):
        cent = np.stack([fn[st][g[st] == k].mean(0) for k in range(K)])
        return lambda i: g[i] if g[i] >= 0 else int(np.argmax(cent @ fn[i]))

    def vote(g, K):
        return lambda i: g[i] if g[i] >= 0 else int(np.argmax(np.bincount(g[st], weights=np.maximum(fly[st] @ fly[i], 0),
                                                                          minlength=K)))

    def frame_memory(g, K, lo, hi, seed_off):
        XK = M.topp(np.random.default_rng(seed + seed_off).normal(0, 1, (K, n)))
        rep = {g[i]: i for i in st}
        return cube(XK, task.rel, [(k, r, task.target(rep[k], r)) for k in range(K) for r in range(lo, hi)], seed=seed)

    gc, Kc = groups(task, 0, RC)
    gk, Kk = groups(task, RC, RC + RK)
    gf = np.where(gc >= 0, gc * Kk + gk, -1)                    # flat: one group per stored combination
    flat_ids = {v: j for j, v in enumerate(sorted(set(gf[st])))}
    gf = np.array([flat_ids.get(v, -1) for v in gf])
    Kf = len(flat_ids)
    Dc = frame_memory(gc, Kc, 0, RC, 456)
    Dk = frame_memory(gk, Kk, RC, RC + RK, 789)
    Df = frame_memory(gf, Kf, 0, RC + RK, 321)
    near = lambda i: st[int(np.argmax(fn[st] @ fn[i]))]
    ck = centroid(gk, Kk)
    km = np.stack([task.f[st][gk[st] == k].mean(0) for k in range(Kk)])           # climate means (raw features)
    res = task.f[st] - km[gk[st]]
    cres = np.stack([res[gc[st] == c].mean(0) for c in range(Kc)])
    cres /= np.linalg.norm(cres, axis=1, keepdims=True)

    def country_explained(i):
        if gc[i] >= 0:
            return gc[i]
        v = task.f[i] - km[ck(i)]
        return int(np.argmax(cres @ (v / np.linalg.norm(v))))

    def own_or(i, r, default):
        if r >= RC + RK:
            return task.decode(E_own(i, r), r)[0]
        return default(i, r)

    systems = {
        "E alone": lambda i, r: task.decode(E(i, r), r)[0],
        "G alone (flyhash codes)": lambda i, r: task.decode(G(i, r), r)[0],
        "nearest city": None,
        "flat frame (centroid)": None,
        "factored frame (centroid)": None,
        "factored frame (flyhash vote)": None,
        "factored frame, explain away": None,
    }
    cf = centroid(gf, Kf)
    systems["flat frame (centroid)"] = lambda i, r: own_or(i, r, lambda i, r: task.decode(Df(cf(i), r), r)[0])
    for name, cls_c, cls_k in (("factored frame (centroid)", centroid(gc, Kc), centroid(gk, Kk)),
                               ("factored frame (flyhash vote)", vote(gc, Kc), vote(gk, Kk)),
                               ("factored frame, explain away", country_explained, ck)):
        def ans(i, r, cls_c=cls_c, cls_k=cls_k):
            if r < RC:
                return task.decode(Dc(cls_c(i), r), r)[0]
            return task.decode(Dk(cls_k(i), r), r)[0]
        systems[name] = lambda i, r, ans=ans: own_or(i, r, ans)
    # nearest city: a stored city answers from E; any other copies its nearest stored city's attribute facts
    stored_set = set(st.tolist())
    systems["nearest city"] = lambda i, r: (task.decode(E(i, r), r)[0] if i in stored_set
                                            else (task.target(near(i), r) if r < RC + RK else task.decode(E_own(i, r), r)[0]))

    q = np.random.default_rng(seed + 9)
    nq = 200
    Q = {"novel -> country": [(i, r) for i, r in zip(q.choice(task.novel, nq), q.integers(0, RC, nq))],
         "novel -> climate": [(i, RC + r) for i, r in zip(q.choice(task.novel, nq), q.integers(0, RK, nq))],
         "held -> country": [(i, r) for i, r in zip(q.choice(task.held, nq), q.integers(0, RC, nq))],
         "held -> climate": [(i, RC + r) for i, r in zip(q.choice(task.held, nq), q.integers(0, RK, nq))],
         "stored -> own": [(i, RC + RK + r) for i, r in zip(q.choice(st, nq), q.integers(0, RS, nq))]}
    rows = []
    for name, fnc in systems.items():
        row = {"system": name, "share": share, "seed": seed}
        for k, qs in Q.items():
            row[k] = float(np.mean([np.array_equal(fnc(i, r), task.target(i, r)) for i, r in qs]))
        rows.append(row)
    return rows, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--share", default="0.25")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    jobs = [(float(s), int(sd)) for s in a.share.split(",") for sd in a.seeds.split(",")]
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for out, secs in pool.map(run, jobs):
            print(f"share {out[0]['share']} seed {out[0]['seed']}: {secs:.0f} s", flush=True)
            rows += out
    keys = ["novel -> country", "novel -> climate", "held -> country", "held -> climate", "stored -> own"]
    print("\nlexicon-decoded recall, mean ± sd over seeds (novel: a never-stored (country, climate) combination)\n")
    print("| system | share | " + " | ".join(keys) + " |")
    print("|---|---|" + "---|" * len(keys))
    for system in dict.fromkeys(r["system"] for r in rows):
        for sh in dict.fromkeys(r["share"] for r in rows):
            sel = [r for r in rows if r["system"] == system and r["share"] == sh]
            print(f"| {system} | {sh} | " + " | ".join(
                f"{np.mean([r[k] for r in sel]):.2f} ± {np.std([r[k] for r in sel], ddof=1) if len(sel) > 1 else 0:.2f}"
                for k in keys) + " |")


if __name__ == "__main__":
    main()
