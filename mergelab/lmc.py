"""Q6: linear mode connectivity with frozen shared heads (no head mismatch).

Forks A, A' (same task, other seed) and B of one base, heads = base probes, frozen.  Along
the straight line between two forks, in each kind's merge space:
  trit kinds  trit-space: round_half_away((1-t) w_X + t w_Y); and lam = w - A/2 as float weights
  latent      the float latents, absmean codes;   float  the weights.

    OPENBLAS_NUM_THREADS=1 uv run --with scikit-learn --with mlxtend --with scipy \
        python -m mergelab.lmc --seed 0 --pair rp
"""

import argparse
import json
from pathlib import Path

import numpy as np

from mergelab.lib import (Head, Task, evaluate_eff, init_body, load_mnist, probe, requant,
                          space_arrays, train)
from mergelab.run import KINDS, PAIRS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pair", default="rp")
    ap.add_argument("--kinds", default="trit-f0,trit-f5,latent,float")
    ap.add_argument("--fork-steps", type=int, default=1500)
    ap.add_argument("--out", default="mergelab/results")
    args = ap.parse_args()
    data = load_mnist()
    up = Task("up", "up", "digit", data)
    (xa, la), (xb, lb) = PAIRS[args.pair]
    tA, tB = Task("A", xa, la, data), Task("B", xb, lb, data)
    S = args.seed
    res = {"seed": S, "pair": args.pair, "kinds": {}}
    ts = np.linspace(0, 1, 11)
    for kname in args.kinds.split(","):
        kind, kw = KINDS[kname]
        rng = np.random.default_rng(100 + S)
        base = init_body(kind, rng, seed=100 + S, **kw)
        train(base, [Head(10, rng)], [up], 2000, seed=100 + S)
        Wb = [t.eff() for t in base]
        h0 = {"A": probe(Wb, tA, 5), "B": probe(Wb, tB, 6)}
        for h in h0.values():
            h.frozen = True

        def fork(task, seed):
            body = [t.copy(seed=seed * 7 + i) for i, t in enumerate(base)]
            train(body, [h0[task.name]], [task], args.fork_steps, seed=seed)
            return body

        A, A2, B = fork(tA, 1000 + S), fork(tA, 2000 + S), fork(tB, 3000 + S)
        spaces = ["trit-space", "lam-cont"] if kind == "trit" else [kind]
        out = {"probe": [evaluate_eff(Wb, h0["A"], tA)[0], evaluate_eff(Wb, h0["B"], tB)[0]]}
        for sp in spaces:
            src = "lam" if sp == "lam-cont" else sp
            X = {n: space_arrays(m, src) for n, m in (("A", A), ("A2", A2), ("B", B))}
            for pname, (x, y) in (("AA2", ("A", "A2")), ("AB", ("A", "B"))):
                rows = []
                for t in ts:
                    L = [(1 - t) * a + t * b for a, b in zip(X[x], X[y])]
                    Ws = L if sp == "lam-cont" else [requant(src, l) for l in L]
                    rows.append([float(t), evaluate_eff(Ws, h0["A"], tA)[0], evaluate_eff(Ws, h0["B"], tB)[0]])
                out[f"{sp}/{pname}"] = rows
        res["kinds"][kname] = out
        print(kname, json.dumps({k: v for k, v in out.items()}), flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"lmc_{args.pair}_s{S}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
