"""Sparse patches: do sparse ROME writes keep the edit while moving neighbors less? (docs/fact_editing.md,
"Sparse patches")

    uv run python -m edit.run_sparse [CKPT] [--n-train K] [--log runs/fact-edit/sparse.jsonl]

The 10 counterfacts by rome / layer 8 / subject, plain and with K training prompts per fact (--augment), under the
sparsity specs of edit/core.py sparse_solve: magnitude pruning of the solved dC (mag:f), the write re-solved on the
N pair columns where the subject keys are largest (cols:N, by |k|; scols:N, by |S^-1 k|), output rows restricted
(rows:N). Per spec: master integers changed, the delta file's bytes (edit/delta.py), and the evaluation (exact,
paraphrase, bleed, neighbor same / preference / KL, unrelated KL, held-out loss).
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import __main__ as E, facts as FS
from .night import bracket

CKPT = "runs/mix-d768-l12-v3-decay100m/step_268556"
SPECS = ["", "mag:0.5", "mag:0.2", "mag:0.05", "mag:0.01", "mag:0.002", "cols:64", "cols:256", "cols:1024",
         "scols:64", "scols:256", "scols:1024", "rows:64", "rows:256", "cols:256,rows:256"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=CKPT)
    ap.add_argument("--n-train", type=int, default=20)
    ap.add_argument("--specs", nargs="*", default=SPECS)
    ap.add_argument("--log", default="runs/fact-edit/sparse.jsonl")
    ap.add_argument("--out", default="runs/fact-edit/sparse")
    ap.add_argument("--no-heldout", action="store_true")
    a = ap.parse_args()
    mx.set_memory_limit(5 << 30)
    done = set()
    if Path(a.log).exists():
        done = {(r["sparse"], r["k"]) for r in map(json.loads, open(a.log))}
    facts = FS.fact_set("counter", 10)
    ctx = None
    items = [(s, k) for k in (0, a.n_train) for s in a.specs if (s, k) not in done]
    for i in range(0, len(items), 4):
        with bracket(f"sparse patches {items[i][0] or 'dense'} k={items[i][1]} (+{len(items[i:i + 4]) - 1})"):
            if ctx is None:
                ctx = E.Context(a.ckpt, chat=False)
            for spec, k in items[i:i + 4]:
                name = f"{spec or 'dense'}_k{k}".replace(":", "").replace(",", "_")
                dpath = Path(a.out) / f"{name}.npz"
                c = dict(method="rome", layers=[8], pos="subject", augment=k > 0, n_train=k, sparse=spec)
                r, par = E.run(ctx, facts, c, out=Path(a.out) / "tmp", heldout=not a.no_heldout, log=lambda s: None,
                               delta=dpath)
                P0 = ctx.base.par
                row = dict(sparse=spec, k=k, config=c,
                           master_changed=int((par["8.C"] != P0["8.C"]).sum()),
                           cols_changed=int((par["8.C"] != P0["8.C"]).any(0).sum()),
                           rows_changed=int((par["8.C"] != P0["8.C"]).any(1).sum()),
                           delta_bytes=dpath.stat().st_size,
                           **{x: (float(v) if isinstance(v, (np.floating, float)) else v) for x, v in r.items()
                              if x not in ("config", "ckpt", "out", "delta", "name", "n")})
                print(json.dumps(row), flush=True)
                with open(a.log, "a") as f:
                    f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
