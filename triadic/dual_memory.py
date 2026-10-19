"""Two memories side by side for generalization and exact recall (README section 58), on sam_codes.py's city task.

One delta-rule counter cube cannot both generalize and memorize when its codes overlap a lot: codes shared within a
country answer a held-out city's country facts but drown each city's own facts; distinct codes do the opposite
(sections 2, 57). Here two memories split the work, in the complementary-learning-systems arrangement (McClelland,
McNaughton and O'Reilly 1995; Overmann's SHR / SDR split, "Creating Intelligence"):

    G   generalizer: shared codes (SDR-like: overlap = similarity). Hand-built (s shared bits) or learned
        (sam_codes' encoder trained by SAM on the leave-one-out country read only: it over-shares, by design)
    E   exact: a random code per city (SHR-like: pattern-separated, no overlap)

    arbitrate   both store every fact; a query takes the answer of the memory whose read is closer to its best
                lexicon entry (cosine)
    residual    G stores every fact, E only the facts G decodes wrongly; a query takes E's answer when E is
                confident (cosine > 0.5), else G's: E is an exception store on top of G's rules
    frame       Overmann-style defaults (his frames: "a column where the middle cell is empty binds a slot to a
                generic default value"): the countries are recovered from the stored facts (cities with the same
                country-level values), each gets a random code, and one exact memory D stores (country, relation) ->
                value; E stores the own facts. A query takes E's answer when confident, else the city's country's
                default; a held-out city's country is its nearest stored cities' (k = 5 by code overlap) on an SDR
                of its features: flyhash (Overmann's encoder: a sparse random projection, top-p) or G's learned codes.
                Variants (section 62): `vote`, the country whose stored cities' summed code overlap is largest (a
                read of a membership memory: every stored city votes, weighted by overlap, not only the 5 nearest);
                `raw centroid`, the nearest country mean of the raw features (a plain classifier, no memory: the
                ceiling the SDRs are measured against)

Every memory is section 3's cube (delta writes, 4 passes). Scores: held-out city -> country fact, stored city ->
country fact, stored city -> own fact, decoded against the lexicon (the relation's candidate values) and exactly
(the top-p read equals the value code).

    uv run python -m triadic.dual_memory [--share 0.3,0.5] [--seeds 0,1,2] [--steps 3000]
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from triadic import sam_codes as M

RUNS = Path(__file__).resolve().parent.parent / "runs" / "triadic"
n, p = M.n, M.p
ar = np.arange(n)
TH = 0.5


def cube(X, rel, facts, passes=4, seed=0):
    """section 3's memory over facts (key index i into X, relation index r into rel, value code z); returns read(i, r)."""
    rng = np.random.default_rng(seed + 5)
    C = np.zeros(n ** 3, np.float32)
    sp = [np.flatnonzero(x) for x in X]
    rp = [np.flatnonzero(v) for v in rel]

    def addr(i, r):
        rows = (sp[i][:, None] * n * n + rp[r][None, :] * n).ravel()
        w = (X[i, sp[i]][:, None] * rel[r, rp[r]][None, :]).ravel().astype(np.float32)
        return rows[:, None] + ar, w

    for _ in range(passes):
        for t in rng.permutation(len(facts)):
            i, r, z = facts[t]
            idx, w = addr(i, r)
            est = (w[:, None] * C[idx]).sum(0) / p ** 2
            C[idx] += w[:, None] * (z - est).astype(np.float32)

    def read(i, r):
        idx, w = addr(i, r)
        return (w[:, None] * C[idx]).sum(0)
    return read


def candidates(task, r):
    return task.cval[:, r] if r < M.RC else task.sval[task.stored, r - M.RC]


def decode(task, rd, r):
    """(lexicon answer, its cosine, the exact top-p read)."""
    lex = candidates(task, r)
    cs = lex @ rd / (np.linalg.norm(rd) * np.sqrt(p) + 1e-9)
    j = int(np.argmax(cs))
    return lex[j], float(cs[j]), M.topp(rd[None])[0]


def target(task, i, r):
    return task.cval[task.country[i], r] if r < M.RC else task.sval[i, r - M.RC]


def flyhash(f, seed, sparsity=0.1):
    """Overmann's flyhash encoder: centred input, a sparse binary random projection (round(F sparsity) inputs per unit),
    the top-p units: a binary SDR."""
    rng = np.random.default_rng(seed + 31)
    Wf = np.zeros((n, f.shape[1]))
    k = max(1, round(f.shape[1] * sparsity))
    for u in range(n):
        Wf[u, rng.choice(f.shape[1], k, replace=False)] = 1.0
    h = (f - f.mean(0)) @ Wf.T
    out = np.zeros_like(h)
    idx = np.argsort(-h, axis=1)[:, :p]
    out[np.arange(len(h))[:, None], idx] = 1.0
    return out


def run(job):
    share, seed, steps = job
    t0 = time.perf_counter()
    task = M.Task(share, seed)
    rng = np.random.default_rng(seed + 2)
    enc = M.Encoder("sam", seed + 1)
    for _ in range(steps):
        X = enc.codes(task.f)
        _, eX = M.objective(task, X, rng, own=0.0)
        enc.step(task.f, eX)
    G_codes = {"hand s=8": task.hand_codes(8, seed), "sam-learned": enc.codes(task.f)}
    XE = M.topp(np.random.default_rng(seed + 123).normal(0, 1, (M.NC * M.CPC, n)))   # pattern-separated codes
    allf = [(i, r, task.cval[task.country[i], r]) for i in task.stored for r in range(M.RC)]
    allf += [(i, M.RC + r, task.sval[i, r]) for i in task.stored for r in range(M.RS)]
    own = [f for f in allf if f[1] >= M.RC]
    E = cube(XE, task.rel, allf, seed=seed)
    E_own = cube(XE, task.rel, own, seed=seed)

    # the queries
    q_rng = np.random.default_rng(seed + 9)
    nq = 300
    Q = {"heldout_country": list(zip(q_rng.choice(task.held, nq), q_rng.integers(0, M.RC, nq))),
         "stored_country": list(zip(q_rng.choice(task.stored, nq), q_rng.integers(0, M.RC, nq))),
         "stored_own": [(i, M.RC + r) for i, r in zip(q_rng.choice(task.stored, nq), q_rng.integers(0, M.RS, nq))]}

    def score(answer):
        out = {}
        for k, qs in Q.items():
            lex = ex = 0
            for i, r in qs:
                z, raw = answer(i, r)
                t = target(task, i, r)
                lex += np.array_equal(z, t)
                ex += np.array_equal(raw, t)
            out[k] = lex / nq
            out[k + "_exact"] = ex / nq
        return out

    pick = lambda d: (d[0], d[2])
    rows = []
    rows.append(dict(system="E alone", **score(lambda i, r: pick(decode(task, E(i, r), r)))))
    for gname, XG in G_codes.items():
        G = cube(XG, task.rel, allf, seed=seed)
        dg = lambda i, r: decode(task, G(i, r), r)
        de = lambda i, r: decode(task, E(i, r), r)
        rows.append(dict(system=f"G alone ({gname})", **score(lambda i, r: pick(dg(i, r)))))
        rows.append(dict(system=f"arbitrate ({gname})",
                         **score(lambda i, r: pick(max(dg(i, r), de(i, r), key=lambda d: d[1])))))
        wrong = [f for f in allf if not np.array_equal(dg(f[0], f[1])[0], f[2])]
        if wrong:
            E2 = cube(XE, task.rel, wrong, seed=seed)
            de2 = lambda i, r: decode(task, E2(i, r), r)
        else:
            de2 = lambda i, r: (np.zeros(n), 0.0, np.zeros(n))
        rows.append(dict(system=f"residual ({gname})", e_facts=len(wrong),
                         **score(lambda i, r: pick(de2(i, r) if de2(i, r)[1] > TH else dg(i, r)))))

    # frame: countries recovered from the stored facts, a default memory D over country codes, own facts in E_own
    sig = {}
    group = np.full(M.NC * M.CPC, -1)
    for i in task.stored:
        key = tuple(int(np.flatnonzero(task.cval[task.country[i], r])[0]) for r in range(3))   # its country values
        group[i] = sig.setdefault(key, len(sig))
    K = len(sig)
    XK = M.topp(np.random.default_rng(seed + 456).normal(0, 1, (K, n)))                 # a random code per country
    gval = {group[i]: task.country[i] for i in task.stored}
    D = cube(XK, task.rel, [(k, r, task.cval[gval[k], r]) for k in range(K) for r in range(M.RC)], seed=seed)
    st = task.stored
    fn = task.f / np.linalg.norm(task.f, axis=1, keepdims=True)
    cent = np.stack([fn[st][group[st] == k].mean(0) for k in range(K)])

    def knn5(S):
        return lambda i: int(np.bincount(group[st[np.argsort(-(S[st] @ S[i]), kind="stable")[:5]]], minlength=K).argmax())

    def vote(S):
        return lambda i: int(np.argmax(np.bincount(group[st], weights=np.maximum(S[st] @ S[i], 0), minlength=K)))

    fly = flyhash(task.f, seed)
    sdrs = {"flyhash SDR": knn5(fly), "sam-learned SDR": knn5(G_codes["sam-learned"]),
            "flyhash SDR, vote": vote(fly), "sam-learned SDR, vote": vote(G_codes["sam-learned"]),
            "raw centroid": lambda i: int(np.argmax(cent @ fn[i]))}
    for sname, cls in sdrs.items():
        def country_of(i, cls=cls):
            return group[i] if group[i] >= 0 else cls(i)
        acc = float(np.mean([gval[country_of(i)] == task.country[i] for i in task.held]))

        def frame(i, r, country_of=country_of):
            if r >= M.RC:
                d = decode(task, E_own(i, r), r)
                if d[1] > TH:
                    return pick(d)
            if r < M.RC:
                return pick(decode(task, D(country_of(i), r), r))
            return pick(decode(task, E_own(i, r), r))
        rows.append(dict(system=f"frame ({sname})", heldout_country_classified=acc, **score(frame)))
    for r in rows:
        r.update(share=share, seed=seed)
    return rows, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--share", default="0.3,0.5")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--tag", default="dual_memory")
    a = ap.parse_args()
    jobs = [(float(s), int(sd), a.steps) for s in a.share.split(",") for sd in a.seeds.split(",")]
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for out, secs in pool.map(run, jobs):
            print(f"share {out[0]['share']} seed {out[0]['seed']}: {secs:.0f} s", flush=True)
            rows += out
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{a.tag}.json").write_text(json.dumps(rows, indent=1, default=float))
    keys = ["heldout_country", "stored_country", "stored_own"]
    print("\nlexicon-decoded (exact) recall, mean ± sd over seeds\n")
    print("| system | share | held-out -> country | stored -> country | stored -> own |")
    print("|---|---|---|---|---|")
    for system in dict.fromkeys(r["system"] for r in rows):
        for sh in dict.fromkeys(r["share"] for r in rows):
            sel = [r for r in rows if r["system"] == system and r["share"] == sh]
            cell = lambda k: (f"{np.mean([r[k] for r in sel]):.2f} ± {np.std([r[k] for r in sel], ddof=1):.2f} "
                              f"({np.mean([r[k + '_exact'] for r in sel]):.2f})")
            extra = ""
            if "e_facts" in sel[0]:
                extra = f" E holds {np.mean([r['e_facts'] for r in sel]):.0f} facts"
            if "heldout_country_classified" in sel[0]:
                extra = f" countries classified {np.mean([r['heldout_country_classified'] for r in sel]):.2f}"
            print(f"| {system}{extra} | {sh} | " + " | ".join(cell(k) for k in keys) + " |")


if __name__ == "__main__":
    main()
