"""Q6 experiments: base -> forks A, A' (same task, other seed), B -> merges and diagnostics.

    OPENBLAS_NUM_THREADS=1 uv run --with scikit-learn --with mlxtend python -m mergelab.run \
        --pair shift --seed 0 --out mergelab/results

Writes <out>/<pair>_s<seed>.json.  `python -m mergelab.report` turns the json files into tables.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from mergelab.lib import (Head, Task, evaluate_eff, hyst, init_body, load_mnist, merged_eff,
                          permute_arrays, probe, requant, space_arrays, to_trits, train,
                          weight_match)

PAIRS = {
    # A and B need different input features (rotated vs inverted digits)
    "shift": (("rot90", "digit"), ("inv", "digit")),
    # A and B share the input distribution (rotated digits), different labels
    "shared": (("rot90", "mod3"), ("rot90", "ge5")),
    # rotated vs pixel-permuted digits: both need new first-layer features
    "rp": (("rot90", "digit"), ("perm", "digit")),
}

KINDS = {
    "trit-f0": ("trit", dict(frac=0, eta=0.12)),
    "trit-f0-slow": ("trit", dict(frac=0, eta=0.03)),
    "trit-f5": ("trit", dict(frac=5, eta=0.12)),
    "latent": ("latent", dict(lr=1e-3)),
    "float": ("float", dict(lr=1e-3)),
}


def spaces_for(kind):
    return ["trit-space", "lam"] if kind.startswith("trit") else ["latent" if kind == "latent" else "float"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="shift", choices=list(PAIRS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--base-steps", type=int, default=2000)
    ap.add_argument("--fork-steps", type=int, default=1500)
    ap.add_argument("--out", default="mergelab/results")
    args = ap.parse_args()
    data = load_mnist()
    base_task = Task("up", "up", "digit", data)
    (xa, la), (xb, lb) = PAIRS[args.pair]
    tA = Task("A", xa, la, data)
    tB = Task("B", xb, lb, data)
    out = {"pair": args.pair, "seed": args.seed, "kinds": {}}
    S = args.seed

    for kname in args.kinds.split(","):
        kind, kw = KINDS[kname]
        t0 = time.time()
        R = {}
        log = lambda *a: print(f"[{kname} {time.time() - t0:5.0f}s]", *a, flush=True)

        def make_base(seed):
            rng = np.random.default_rng(seed)
            body = init_body(kind, rng, seed=seed, **kw)
            head = Head(10, rng)
            train(body, [head], [base_task], args.base_steps, seed=seed)
            return body

        def fork(base, task, seed):
            body = [t.copy(seed=seed * 7 + i) for i, t in enumerate(base)]  # fresh optimizer state
            head = Head(task.k, np.random.default_rng(seed))
            train(body, [head], [task], args.fork_steps, seed=seed)
            return body, head

        base = make_base(100 + S)
        base0 = [t.copy() for t in base]            # the forks' starting state (A = 0)
        A, hA = fork(base, tA, 1000 + S)
        A2, hA2 = fork(base, tA, 2000 + S)
        B, hB = fork(base, tB, 3000 + S)
        log("forks trained")
        # joint: multi-task from the base, same samples per task as each fork
        J = [t.copy(seed=4000 + S + i) for i, t in enumerate(base)]
        hJA, hJB = Head(tA.k, np.random.default_rng(1)), Head(tB.k, np.random.default_rng(2))
        train(J, [hJA, hJB], [tA, tB], args.fork_steps, seed=4000 + S)
        eff = lambda body: [t.eff() for t in body]
        R["fork_A"] = evaluate_eff(eff(A), hA, tA)
        R["fork_A2"] = evaluate_eff(eff(A2), hA2, tA)
        R["fork_B"] = evaluate_eff(eff(B), hB, tB)
        R["fork_A_on_B"] = evaluate_eff(eff(A), probe(eff(A), tB, 5), tB)
        R["fork_B_on_A"] = evaluate_eff(eff(B), probe(eff(B), tA, 5), tA)
        R["joint"] = [evaluate_eff(eff(J), hJA, tA), evaluate_eff(eff(J), hJB, tB)]
        R["probe_base"] = [evaluate_eff(eff(base0), probe(eff(base0), tA, 5), tA),
                           evaluate_eff(eff(base0), probe(eff(base0), tB, 6), tB)]
        log("refs", R["fork_A"], R["fork_B"], R["joint"], R["probe_base"])

        def score(Ws, heads=(hA, hB), do_probe=False):
            r = {"A": evaluate_eff(Ws, heads[0], tA), "B": evaluate_eff(Ws, heads[1], tB)}
            if do_probe:
                r["probeA"] = evaluate_eff(Ws, probe(Ws, tA, 7), tA)
                r["probeB"] = evaluate_eff(Ws, probe(Ws, tB, 8), tB)
            return r

        # ---- (4) task-vector statistics
        st = {}
        for sp in spaces_for(kname):
            b0 = space_arrays(base0, sp)
            dA = np.concatenate([(a - b).ravel() for a, b in zip(space_arrays(A, sp), b0)])
            dA2 = np.concatenate([(a - b).ravel() for a, b in zip(space_arrays(A2, sp), b0)])
            dB = np.concatenate([(a - b).ravel() for a, b in zip(space_arrays(B, sp), b0)])
            cos = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30))
            s = {"cos_AA2": cos(dA, dA2), "cos_AB": cos(dA, dB),
                 "norm_rel_A": float(np.linalg.norm(dA) / np.linalg.norm(np.concatenate([x.ravel() for x in b0]))),
                 "moved_A": float((dA != 0).mean()), "moved_B": float((dB != 0).mean())}
            if sp == "trit-space":
                mA, mA2, mB = dA != 0, dA2 != 0, dB != 0
                s["both_AB"] = float((mA & mB).mean())
                s["conflict_AB"] = float((mA & mB & (np.sign(dA) != np.sign(dB))).mean())
                s["both_AA2"] = float((mA & mA2).mean())
                s["agree_AA2"] = float((mA & mA2 & (dA == dA2)).mean())
                s["agree_AA2_given_A"] = float((mA & mA2 & (dA == dA2)).sum() / max(mA.sum(), 1))
                s["agree_AB_given_A"] = float((mA & mB & (dA == dB)).sum() / max(mA.sum(), 1))
                # chance level for agreement given A moved: P(A2 moved the same way) if independent
                s["agree_chance"] = float(sum(((dA == v) & mA).mean() * ((dA2 == v) & mA2).mean()
                                              for v in (-2, -1, 1, 2)) / max(mA.mean(), 1e-12))
                s["flips_A"] = int(sum(t.flips for t in A))
            else:
                # conflicts among the top 20% of |delta| (TIES' trimmed vectors)
                k = int(0.2 * dA.size)
                tA_ = np.abs(dA) >= np.partition(np.abs(dA), dA.size - k)[dA.size - k]
                tB_ = np.abs(dB) >= np.partition(np.abs(dB), dB.size - k)[dB.size - k]
                s["top20_both_AB"] = float((tA_ & tB_).mean())
                s["top20_conflict_AB"] = float((tA_ & tB_ & (np.sign(dA) != np.sign(dB))).mean())
                if sp == "lam":
                    s["lam_trit_mismatch_A"] = float(np.mean(np.concatenate(
                        [(to_trits(t.lam()) != t.w).ravel() for t in A])))
            st[sp] = s
        R["stats"] = st
        log("stats", st)

        # ---- merges
        M = {}
        msp = spaces_for(kname) + (["lamh"] if kname.startswith("trit") else [])
        for sp in msp:
            methods = [("avg", {}), ("task", dict(w=1.0)), ("task", dict(w=0.7)), ("ties", {})]
            if sp != "trit-space":
                methods += [("ties", dict(density=0.2)), ("ties", dict(density=0.2, w=1.5))]
            for m, mkw in methods:
                key = f"{sp}/{m}" + "".join(f",{k}={v}" for k, v in mkw.items())
                Ws = merged_eff(base0, [A, B], sp, m, **mkw)
                M[key] = score(Ws, do_probe=(m in ("avg", "ties") and not mkw))
                # same-task merge: A with A2 (evaluated on A with A's head)
                Ws2 = merged_eff(base0, [A, A2], sp, m, **mkw)
                M[key]["AA2"] = evaluate_eff(Ws2, hA, tA)
            if sp != "lamh":
                # re-encoding a single fork through this space (fidelity check)
                Ws = [requant(sp, a) for a in space_arrays(A, sp)]
                M[f"{sp}/reencode_A"] = {"A": evaluate_eff(Ws, hA, tA)}
        R["merges"] = M
        log("merges done")

        # ---- (3) linear interpolation paths (fixed heads at 11 points, fresh probes at 5)
        P = {}
        ts = np.linspace(0, 1, 11)
        for sp in spaces_for(kname):
            if sp == "trit-space":
                continue
            a_, a2_, b_ = (space_arrays(x, sp) for x in (A, A2, B))
            for name, X, Y, hx, hy, tx, ty in (("AB", a_, b_, hA, hB, tA, tB), ("AA2", a_, a2_, hA, hA2, tA, tA)):
                rows = []
                for i, t in enumerate(ts):
                    L = [(1 - t) * x + t * y for x, y in zip(X, Y)]
                    Wq = [requant(sp, l) for l in L]
                    row = {"t": float(t), "q_x": evaluate_eff(Wq, hx, tx), "q_y": evaluate_eff(Wq, hy, ty)}
                    if i in (0, 2, 5, 8, 10):
                        row["p_x"] = evaluate_eff(Wq, probe(Wq, tx, 11), tx)
                        if name == "AB":
                            row["p_y"] = evaluate_eff(Wq, probe(Wq, ty, 12), ty)
                    if sp == "lam":   # the continuous coordinate itself as float weights
                        row["c_x"] = evaluate_eff(L, hx, tx)
                        row["c_y"] = evaluate_eff(L, hy, ty)
                        if "p_x" in row:
                            row["cp_x"] = evaluate_eff(L, probe(L, tx, 13), tx)
                    rows.append(row)
                P[f"{sp}/{name}"] = rows
        R["paths"] = P
        log("paths done")

        # ---- partial deltas: apply a random fraction p of fork A's change
        rng = np.random.default_rng(9)
        if kname.startswith("trit"):
            part = []
            for p in (0.25, 0.5, 0.75, 0.9, 1.0):
                Ws = [np.where(rng.random(b.w.shape) < p, a.w, b.w).astype(np.float64) for b, a in zip(base0, A)]
                Wl = [hyst(b.w, b.lam() + p * (a.lam() - b.lam())) for b, a in zip(base0, A)]
                part.append({"p": p, "mask": evaluate_eff(Ws, hA, tA), "scale": evaluate_eff(Wl, hA, tA)})
            R["partial_A"] = part
            # consensus task vectors: keep only A's trit moves that A2 also made (same target)
            cons = [np.where(a.w == a2.w, a.w, b.w).astype(np.float64) for a, a2, b in zip(A, A2, base0)]
            R["consensus_A"] = evaluate_eff(cons, hA, tA)
        else:
            sp = spaces_for(kname)[0]
            b0, aa = space_arrays(base0, sp), space_arrays(A, sp)
            part = []
            for p in (0.25, 0.5, 0.75, 0.9, 1.0):
                Ws = [requant(sp, np.where(rng.random(b.shape) < p, a, b)) for b, a in zip(b0, aa)]
                part.append({"p": p, "mask": evaluate_eff(Ws, hA, tA),
                             "scale": evaluate_eff([requant(sp, b + p * (a - b)) for b, a in zip(b0, aa)], hA, tA)})
            R["partial_A"] = part
        log("partial done")

        # ---- (2) permutations: shared base vs a separately initialised base
        Pm = {}
        effA, effB = eff(A), eff(B)
        P1, P2 = weight_match(effA, effB)
        Pm["shared_base_identity_frac"] = [float((P1 == np.arange(len(P1))).mean()),
                                           float((P2 == np.arange(len(P2))).mean())]
        base2 = make_base(500 + S)
        base2_0 = [t.copy() for t in base2]
        B2, hB2 = fork(base2, tB, 3000 + S)
        R["fork_B2"] = evaluate_eff(eff(B2), hB2, tB)
        sp = spaces_for(kname)[0]   # trit-space for trits
        a_, b2_, bb_, bb2_ = (space_arrays(x, sp) for x in (A, B2, base0, base2_0))
        P1, P2 = weight_match(eff(base0), eff(base2_0))
        Pm["sep_base_identity_frac"] = [float((P1 == np.arange(len(P1))).mean()),
                                        float((P2 == np.arange(len(P2))).mean())]
        hB2p = hB2.copy()
        hB2p.W = hB2.W[:, P2]
        b2p, bb2p = permute_arrays(b2_, P1, P2), permute_arrays(bb2_, P1, P2)
        for name, Bx, Bbase, head in (("unaligned", b2_, bb2_, hB2), ("aligned", b2p, bb2p, hB2p)):
            avgW = [requant(sp, (x + y) / 2) for x, y in zip(a_, Bx)]
            taskW = [requant(sp, b + (x - b) + (y - yb)) for b, x, y, yb in zip(bb_, a_, Bx, Bbase)]
            Pm[name] = {"avg": score(avgW, (hA, head), do_probe=True), "task": score(taskW, (hA, head))}
        R["perm"] = Pm
        log("perm done", Pm)
        out["kinds"][kname] = R

    Path(args.out).mkdir(parents=True, exist_ok=True)
    f = Path(args.out) / f"{args.pair}_s{args.seed}.json"
    if f.exists():
        old = json.loads(f.read_text())
        old["kinds"].update(out["kinds"])
        out = old
    f.write_text(json.dumps(out, indent=1))
    print("wrote", f)


if __name__ == "__main__":
    main()
