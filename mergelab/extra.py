"""Q6 follow-ups: (e) delta size (fork length) vs mergeability; (f) null forks (flip noise).

    OPENBLAS_NUM_THREADS=1 uv run --with scikit-learn --with mlxtend --with scipy \
        python -m mergelab.extra --seed 0 --out mergelab/results
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from mergelab.lib import Head, Task, evaluate_eff, init_body, load_mnist, merged_eff, probe, train
from mergelab.run import KINDS, PAIRS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pair", default="shift")
    ap.add_argument("--kinds", default="trit-f0,trit-f5,latent,float")
    ap.add_argument("--steps", default="150,500,1500")
    ap.add_argument("--out", default="mergelab/results")
    ap.add_argument("--frozen-heads", action="store_true")
    args = ap.parse_args()
    data = load_mnist()
    up = Task("up", "up", "digit", data)
    (xa, la), (xb, lb) = PAIRS[args.pair]
    tA, tB = Task("A", xa, la, data), Task("B", xb, lb, data)
    S = args.seed
    res = {"seed": S, "pair": args.pair, "kinds": {}}
    for kname in args.kinds.split(","):
        kind, kw = KINDS[kname]
        t0 = time.time()
        rng = np.random.default_rng(100 + S)
        base = init_body(kind, rng, seed=100 + S, **kw)
        hU = Head(10, rng)
        train(base, [hU], [up], 2000, seed=100 + S)
        base0 = [t.copy() for t in base]
        Wb = [t.eff() for t in base0]
        h0 = {"A": probe(Wb, tA, 5), "B": probe(Wb, tB, 6), "up": hU}
        pA = evaluate_eff(Wb, h0["A"], tA)[0]
        pB = evaluate_eff(Wb, h0["B"], tB)[0]
        out = {"probe": [pA, pB], "frozen_heads": args.frozen_heads, "steps": {}}

        def fork(task, steps, seed):
            body = [t.copy(seed=seed * 7 + i) for i, t in enumerate(base)]
            if args.frozen_heads:   # the skill must live in the body: heads = base probes, frozen
                head = h0[task.name].copy()
                head.frozen = True
            else:
                head = Head(task.k, np.random.default_rng(seed))
            train(body, [head], [task], steps, seed=seed)
            return body, head

        for steps in map(int, args.steps.split(",")):
            A, hA = fork(tA, steps, 1000 + S)
            B, hB = fork(tB, steps, 3000 + S)
            N, _ = fork(up, steps, 5000 + S)          # null fork: more of the base task
            e = lambda b: [t.eff() for t in b]
            fA = evaluate_eff(e(A), hA, tA)[0]
            fB = evaluate_eff(e(B), hB, tB)[0]
            dW = lambda b: np.concatenate([(x - y).ravel() for x, y in zip(e(b), Wb)])
            nb = np.linalg.norm(np.concatenate([x.ravel() for x in Wb]))
            r = {"fork": [fA, fB],
                 "code_moved": [float((dW(x) != 0).mean()) for x in (A, B, N)],
                 "eff_rel_norm": [float(np.linalg.norm(dW(x)) / nb) for x in (A, B, N)],
                 "code_overlap_AN": float(((dW(A) != 0) & (dW(N) != 0)).mean()),
                 "merges": {}}
            spaces = ["trit-space", "lamh"] if kind == "trit" else ([kind])
            for sp in spaces:
                for m in ("avg", "ties"):
                    Ws = merged_eff(base0, [A, B], sp, m)
                    WN = merged_eff(base0, [A, N], sp, m)
                    r["merges"][f"{sp}/{m}"] = {
                        "A": evaluate_eff(Ws, hA, tA)[0], "B": evaluate_eff(Ws, hB, tB)[0],
                        "probeA": evaluate_eff(Ws, probe(Ws, tA, 7), tA)[0],
                        "probeB": evaluate_eff(Ws, probe(Ws, tB, 8), tB)[0],
                        "A_with_null": evaluate_eff(WN, hA, tA)[0]}
            out["steps"][steps] = r
            print(f"[{kname} {time.time() - t0:.0f}s] steps {steps}", json.dumps(r), flush=True)
        res["kinds"][kname] = out
    Path(args.out).mkdir(parents=True, exist_ok=True)
    f = Path(args.out) / f"extra_{args.pair}{'_fh' if args.frozen_heads else ''}_s{S}.json"
    f.write_text(json.dumps(res, indent=1))
    print("wrote", f)


if __name__ == "__main__":
    main()
