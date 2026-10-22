"""Experiment 1: when to trust trimem's in-context memory (docs/overmann_experiments.md).

trimem (docs/trimem.md) mixes its exact n-gram memory into the logits. `fixed0.5` (lam 0.5 wherever the memory
answers at order >= 3) recalls every passkey but costs +0.017 nats per token on books; a gate fitted to book text
(`bookfit`) barely opens. Overmann's read answers only with a *unique* best match and returns nothing on a tie
("Creating Intelligence" p. 35): `unique0.5` trusts the memory (lam 0.5) only where its read has exactly one
candidate. Run on the small book LM of overmann/lm.py with trimem's tasks, gates and mixing unchanged (trimem/evalctx.py).

    uv run --with torch python -m overmann.gate runs/overmann/lm --out runs/overmann/gate.json
"""

import argparse
import json
import math
import time

import numpy as np

from overmann import books, lm
from trimem import evalctx as EC
from trimem.context import TriadicContext


class Tok:
    """The trimem tasks' tokenizer interface (encode -> ids) over the books' BPE."""

    def __init__(self):
        self.t = books.tokenizer()

    def encode(self, s):
        return self.t.encode(s).ids


class Forward:
    """trimem's LongForward interface over the torch LM: every position's logits (sliding window past T) in the
    integer model's Q16 units, which trimem's log_softmax divides out (log-probs times 2^16: their softmax is the
    model's distribution)."""

    def __init__(self, model, window=None, stride=None):
        self.m, self.window, self.stride = model, window, stride

    def forward(self, ids, rows=None):
        lp = lm.logprobs(self.m, ids, self.window, self.stride).astype(np.float64) * 65536.0
        return lp if rows is None else lp[rows]


class Unique:
    """lam where the memory's read is unique (one candidate) at order >= min_order, else 0 (Overmann's read: no
    answer on a tie)."""

    def __init__(self, lam=0.5, min_order=3):
        self.lam, self.min_order = lam, min_order

    def of(self, b):
        return self.lam if b is not None and b[1] and b[0] >= self.min_order else 0.0

    def __call__(self, pred, lp_row):
        return self.of(EC.bucket(pred, math.exp(float(lp_row.max()))))

    def to_json(self):
        return {"unique": self.lam, "min_order": self.min_order}


def book_stats(lf, mem_kw, windows):
    """On book windows, per (order, unique): how often the memory answers, and how often its top-1 / the model's
    top-1 is the next token there."""
    st = {}
    n = 0
    for w in windows:
        lp = lf.forward(w[:-1])
        tg = w[1:]
        n += len(tg)
        for t, pr in enumerate(TriadicContext(**mem_kw).run(w[:-1])):
            if pr.order == 0:
                continue
            s = st.setdefault((pr.order, len(pr.ids) == 1), [0, 0, 0])
            s[0] += 1
            s[1] += pr.top()[0] == tg[t]
            s[2] += int(np.argmax(lp[t])) == tg[t]
    return {f"o{o}_{'unique' if u else 'many'}": {"share": round(c / n, 4), "memory_top1": round(m / c, 3),
                                                  "model_top1": round(md / c, 3)}
            for (o, u), (c, m, md) in sorted(st.items())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--lengths", default="384,1024,2048")
    ap.add_argument("--depths", default="0.1,0.5,0.9")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--mqar", default="16:8")
    ap.add_argument("--fit-windows", type=int, default=12)
    ap.add_argument("--fit-tasks", type=int, default=2)
    ap.add_argument("--nll-windows", type=int, default=12)
    ap.add_argument("--T0", type=int, default=1024, help="length of the fit / held-out book windows")
    ap.add_argument("--out", default="runs/overmann/gate.json")
    a = ap.parse_args(argv)
    model = lm.load(a.model)
    tok = Tok()
    text = (books.OUT / "valid.txt").read_text()
    half = len(text) // 2
    fit_ids = np.array(tok.encode(text[:half]), np.int64)
    filler = np.array(tok.encode(text[half:]), np.int64)
    mem_kw = dict(n=300, p=6, orders=(2, 3, 4))
    depths = [float(d) for d in a.depths.split(",")]
    K, Q = (int(v) for v in a.mqar.split(":"))
    lf = Forward(model)
    res = {"model": a.model, "model_cfg": model.cfg, "memory": mem_kw, "args": vars(a)}
    t0 = time.time()
    rng = np.random.default_rng(0)
    T0 = a.T0
    book = [fit_ids[s:s + T0 + 1] for s in rng.integers(0, len(fit_ids) - T0 - 1, a.fit_windows)]
    rec_b, _, _ = EC.records(lf, mem_kw, book)
    fit_docs = [d for task in ("passkey", "mqar")
                for d, _ in EC.task_docs(tok, fit_ids, T0, task, a.fit_tasks, depths, K, Q, base=7)]
    rec_t, _, _ = EC.records(lf, mem_kw, fit_docs)
    gates = {"bookfit": EC.Gate.fit(rec_b), "mixfit": EC.Gate.fit(rec_b + rec_t), "fixed0.5": EC.Gate(fixed=0.5),
             "unique0.5": Unique(0.5, 3), "unique0.5_o2": Unique(0.5, 2), "unique0.9": Unique(0.9, 3)}
    res["gates"] = {k: g.to_json() for k, g in gates.items()}
    print("gates", res["gates"], f"({time.time() - t0:.0f}s)", flush=True)
    hold = [filler[s:s + T0 + 1] for s in rng.integers(0, len(filler) - T0 - 1, a.nll_windows)]
    rec2, nll2, n2 = EC.records(lf, mem_kw, hold)
    res["book_nll"] = {"model": nll2 / n2, **{k: EC.mixed_nll(rec2, nll2, n2, g) for k, g in gates.items()},
                       "memory_positions": len(rec2) / n2}
    print("book NLL (held out)", res["book_nll"], flush=True)
    res["book_stats"] = book_stats(lf, mem_kw, hold)
    print("book stats", res["book_stats"], flush=True)
    names = ["model", "memory", *gates]
    rows = []
    for T in (int(v) for v in a.lengths.split(",")):
        for task in ("passkey", "mqar"):
            em, lp = {k: [] for k in names}, {k: [] for k in names if k != "memory"}
            t1 = time.time()
            for ids, spans in EC.task_docs(tok, filler, T, task, a.seeds, depths, K, Q, base=0):
                for s in EC.score(lf, mem_kw, ids, spans, gates):
                    for k in names:
                        em[k].append(s[k][0])
                        if k in lp:
                            lp[k].append(s[k][1])
            row = {"T": T, "task": task, "n": len(em["model"]),
                   "em": {k: round(float(np.mean(v)), 4) for k, v in em.items()},
                   "logprob": {k: round(float(np.mean(v)), 3) for k, v in lp.items()}}
            rows.append(row)
            print(row, f"({time.time() - t1:.0f}s)", flush=True)
    res["recall"] = rows
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
