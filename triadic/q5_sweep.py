"""Q5: dense triadic FFN vs dense + sparse cube (hybrid) vs sparse-only, at matched forward FLOPs, at several token
budgets (docs/research_q5_hybrid_pretrain.md). Runs triadic.train_memory once per (arm, budget, seed) and appends
its JSON line to --log; `--report` prints the table and the gap's trend from that log.

Defaults: the Mac pilot of the doc (d384, 4 layers, F 56; dense F 61 at the hybrid's FLOPs; hybrid F 56 + n512 k16
in layers 1, 2; 10M / 30M / 100M tokens, each its own cosine run as train_memory.py schedules it).

usage: uv run python -m triadic.q5_sweep --log runs/q5/mac.jsonl [--arms dense,dense_m,hybrid] [--tokens 1e7,3e7,1e8]
           [--seeds 0] [--corpus tinystories]
       uv run python -m triadic.q5_sweep --log runs/q5/log.jsonl --report
"""

import argparse
import json
import subprocess
import sys
from collections import defaultdict


def arms(a):
    """name -> extra train_memory flags: the reference dense FFN (code size F), the dense FFN widened to the hybrid's
    forward FLOPs (F_m), the hybrid (F plus a sparse n,k cube in --sparse-layers), and its shared-cube variant."""
    hyb = ["--ffn-dk", str(a.ffn_dk), "--sparse", a.sparse, "--sparse-layers", a.sparse_layers]
    return {
        "dense": ["--ffn-dk", str(a.ffn_dk)],
        "dense_m": ["--ffn-dk", str(a.ffn_dk_m)],
        "hybrid": hyb,
        "hybrid_sh": hyb + ["--sparse-share"],
        "sparse": ["--ffn-dk", str(a.ffn_dk), "--sparse", a.sparse, "--sparse-mode", "replace"],
    }


def run(a):
    A = arms(a)
    for tok in a.tokens.split(","):
        for arm in a.arms.split(","):
            for seed in a.seeds.split(","):
                cmd = [sys.executable, "-m", "triadic.train_memory", "--mixer", "attn", "--ffn", "tri",
                       "--dim", str(a.dim), "--layers", str(a.layers), "--heads", str(a.heads),
                       "--seq-len", str(a.seq_len), "--batch-size", str(a.batch_size), "--lr", str(a.lr),
                       "--tokens", tok, "--corpus", a.corpus, "--seed", seed, "--eval-tokens", str(a.eval_tokens),
                       "--val-points", str(a.val_points), "--log", a.log, "--mem-gb", str(a.mem_gb),
                       *a.extra.split(), *A[arm]]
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
    ap.add_argument("--arms", default="dense,dense_m,hybrid")
    ap.add_argument("--tokens", default="1e7,3e7,1e8")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ffn-dk", type=int, default=56)
    ap.add_argument("--ffn-dk-m", type=int, default=61, help="the dense arm at the hybrid's forward FLOPs")
    ap.add_argument("--sparse", default="512,16")
    ap.add_argument("--sparse-layers", default="1,2")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-tokens", type=int, default=1 << 16)
    ap.add_argument("--val-points", type=int, default=10)
    ap.add_argument("--mem-gb", type=float, default=24.0)
    ap.add_argument("--extra", default="--kv-levels 4 --kv-scale max", help="more train_memory flags, for every arm")
    ap.add_argument("--corpus", default="tinystories")
    a = ap.parse_args()
    report(a) if a.report else run(a)


if __name__ == "__main__":
    main()
