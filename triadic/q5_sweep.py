"""Q5: dense triadic FFN vs dense + sparse cube (hybrid) vs sparse-only, at matched forward FLOPs, at several token
budgets (docs/research_q5_hybrid_pretrain.md). Runs triadic.train_memory once per (arm, budget, seed) and appends
its JSON line to --log; `--report` prints the table and the gap's trend from that log.

usage: uv run python -m triadic.q5_sweep --log runs/q5/log.jsonl [--arms dense32,dense36,hybrid,sparse]
           [--tokens 1e6,3e6] [--seeds 0] [--dim 128 --layers 4 --ffn-dk 32 --corpus pysrc]
       uv run python -m triadic.q5_sweep --log runs/q5/log.jsonl --report
"""

import argparse
import json
import subprocess
import sys
from collections import defaultdict


def arms(F, dim):
    """name -> extra train_memory flags. F is the reference dense code size; the matched dense F' and the sparse
    shapes are the D = 128 choices of the doc (the FLOP counts are printed by train_memory)."""
    return {
        "dense": ["--ffn-dk", str(F)],                                                     # the reference
        "dense_m": ["--ffn-dk", str(F + 4)],                                              # + ~ the hybrid's FLOPs
        "hybrid": ["--ffn-dk", str(F), "--sparse", "256,8", "--sparse-layers", "1,2"],    # dense + 2 sparse cubes
        "hybrid_sh": ["--ffn-dk", str(F), "--sparse", "256,8", "--sparse-layers", "1,2", "--sparse-share"],
        "sparse": ["--ffn-dk", str(F), "--sparse", "512,16", "--sparse-mode", "replace"],  # sparse cubes only
    }


def run(a):
    A = arms(a.ffn_dk, a.dim)
    for tok in a.tokens.split(","):
        for arm in a.arms.split(","):
            for seed in a.seeds.split(","):
                cmd = [sys.executable, "-m", "triadic.train_memory", "--mixer", "attn", "--ffn", "tri",
                       "--dim", str(a.dim), "--layers", str(a.layers), "--heads", str(a.heads),
                       "--seq-len", str(a.seq_len), "--batch-size", str(a.batch_size), "--lr", str(a.lr),
                       "--tokens", tok, "--corpus", a.corpus, "--seed", seed, "--eval-tokens", str(a.eval_tokens),
                       "--val-points", str(a.val_points), "--log", a.log, *A[arm]]
                print(" ".join(cmd), flush=True)
                subprocess.run(cmd, check=True)


def arm_of(args):
    if not args.get("sparse"):
        return f"dense F{args['ffn_dk']}"
    sh = " shared" if args.get("sparse_share") else ""
    where = args.get("sparse_layers") or "all"
    return f"{'sparse-only' if args['sparse_mode'] == 'replace' else 'hybrid F' + str(args['ffn_dk'])} " \
           f"n,k {args['sparse']} L[{where}]{sh}"


def report(a):
    rows = [json.loads(l) for l in open(a.log)]
    by = defaultdict(list)
    for r in rows:
        by[(arm_of(r["args"]), r["tokens"])].append(r)
    toks = sorted({t for _, t in by})
    names = sorted({n for n, _ in by})
    print("| arm | params | fwd FLOPs/token | " + " | ".join(f"{t / 1e6:.1f}M" for t in toks) + " |")
    print("|---|---|---|" + "---|" * len(toks))
    for n in names:
        any_r = next(r for (m, _), rs in by.items() if m == n for r in rs)
        cells = []
        for t in toks:
            rs = by.get((n, t), [])
            cells.append(" / ".join(f"{r['val']:.3f}" for r in rs) if rs else "")
        print(f"| {n} | {any_r['params'] / 1e6:.2f}M | {any_r['flops']['total'] / 1e6:.2f}M | " + " | ".join(cells) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--arms", default="dense,dense_m,hybrid,sparse")
    ap.add_argument("--tokens", default="1e6,3e6")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ffn-dk", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-tokens", type=int, default=1 << 16)
    ap.add_argument("--val-points", type=int, default=4)
    ap.add_argument("--corpus", default="pysrc")
    a = ap.parse_args()
    report(a) if a.report else run(a)


if __name__ == "__main__":
    main()
