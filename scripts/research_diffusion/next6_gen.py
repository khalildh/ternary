"""Generation on next6 (docs/diffusion.md "Generation on next6"): AR, block diffusion, self-speculative decoding and
remasking of examples/hybrid_int_gen.tern on 16 fixed prompts (prose, facts, code, chat in the template of
ternary/tokens.py, math), each continuation judged by the model's own AR NLL (judge=1) and its 4-gram repetition.

Python because it spawns the decoder (one process per prompt and method: tern has no process builtin) and tokenizes
the chat template with ternary/tokens.py; the decoding, judging and counting are the tern program's.

    uv run python -m tern.compiler examples/hybrid_int_gen.tern -o $SCRATCH/hybrid_int_gen
    uv run python scripts/research_diffusion/next6_gen.py --bin $SCRATCH/hybrid_int_gen \\
        --ckpt runs/next6/step_NNNNN --out $SCRATCH/gen.jsonl [--methods ar,spec4] [--n 96]

Every run: TERN_THREADS=2 nice, one process at a time (the machine trains), a pause between methods; it stops on
swap over 14 GB or a thermal warning. --table FILE prints the tables of a results file."""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PROSE = [
    "The old lighthouse keeper climbed the stairs every evening, and on the night of the storm",
    "When I moved to the city, the first thing I noticed was",
    "She opened the letter slowly, afraid of what it might say. Inside, there was",
    "The history of the bicycle begins in the early nineteenth century, when",
]
FACTS = [
    "Paris is the capital and most populous city of France. It is located",
    "Photosynthesis is the process by which plants",
    "The Second World War began in 1939 when",
]
CODE = [
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "import numpy as np\n\ndef normalize(x):\n",
    "#include <stdio.h>\n\nint main(void) {\n",
]
CHAT = [
    "What are three tips for staying focused while studying?",
    "Can you explain what a black hole is in simple terms?",
    "Write a short poem about the sea.",
]
MATH = [
    "Question: A shop sells apples for 3 dollars each. Tom buys 4 apples and pays with a 20 dollar bill. How much "
    "change does he get?\nAnswer:",
    "Solve for x: 2x + 6 = 14.\nSolution:",
    "The sum of the first 10 positive integers is",
]

# method name -> hybrid_int_gen options
METHODS = {
    "ar": ["temp=0"],
    "ar_t07": ["temp=0.7", "topk=40"],
    **{f"diff{s}": ["temp=0", "diffusion=1", "dblock=16", f"dsteps={s}"] for s in (1, 2, 4, 8, 16)},
    **{f"spec{d}": ["temp=0", "spec=1", "dblock=16", f"dsteps={d}"] for d in (1, 2, 4)},
    **{f"spec{d}_k8": ["temp=0", "spec=1", "dblock=8", f"dsteps={d}"] for d in (1, 2, 4)},
    "spec2_t07": ["temp=0.7", "topk=40", "spec=1", "dblock=16", "dsteps=2"],
    **{f"remask{d}_r{r}_t{t}": ["temp=0", "remask=" + str(r), "dblock=16", f"dsteps={d}", f"rthr={t}", f"rsteps={d}"]
       for d, r, t in ((2, 1, 4), (2, 2, 4), (2, 2, 2), (4, 1, 4), (4, 2, 2), (2, 4, 2))},
}


def prompts(tok_path):
    from ternary.tokens import BOS, Tokenizer, render_template
    tok = Tokenizer(tok_path)
    out = []
    for kind, texts in (("prose", PROSE), ("facts", FACTS), ("code", CODE), ("math", MATH)):
        out += [(kind, t, [BOS] + tok.encode(t)) for t in texts]
    out += [("chat", t, render_template(tok, [{"role": "user", "content": t}])[0]) for t in CHAT]
    return tok, out


def swap_gb():
    s = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", s)
    return float(m.group(1)) / 1024 if m else 0.0


def thermal():
    s = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout
    return "No thermal warning" not in s or "No performance warning" not in s


def run_one(binary, ckpt, ids, opts, n, seed, mask_id, judge=True):
    cmd = ["nice", str(binary), ckpt, "ids=" + ",".join(map(str, ids)), f"n={n}", "out=ids", "stop=-1", f"seed={seed}",
           f"mask_id={mask_id}", f"judge={int(judge)}", *opts]
    r = subprocess.run(["perl", "-e", "alarm 600; exec @ARGV", *cmd], capture_output=True, text=True,
                       env=dict(os.environ, TERN_THREADS="2"))
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}: {r.stderr[-2000:]}")
    row = [ln for ln in r.stdout.splitlines() if ln.startswith("[0] ")][0]
    met = [ln for ln in r.stdout.splitlines() if ln.startswith("metrics ")][0]
    m = dict(f.split("=", 1) for f in met.split()[1:])
    return [int(x) for x in row[4:].split(",") if x], m


def bench_table(path):
    """--bench's records: per method the min and median ms per token over the rounds and prompts"""
    rows = [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]
    by = {}
    for r in rows:
        by.setdefault(r["method"], []).append(float(r["ms"]) / int(r["tokens"]))
    ar = sorted(by["ar"])
    print("| method | runs | ms / token: min | median | AR's min / this min | AR's median / this median |")
    print("|---|---|---|---|---|---|")
    for name, v in by.items():
        v = sorted(v)
        print(f"| {name} | {len(v)} | {v[0]:.2f} | {v[len(v) // 2]:.2f} | {ar[0] / v[0]:.2f}x | "
              f"{ar[len(ar) // 2] / v[len(v) // 2]:.2f}x |")


def table(path):
    rows = [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]
    by = {}
    for r in rows:
        by.setdefault(r["method"], []).append(r)
    ar = {r["prompt"]: r for r in by.get("ar", [])}
    ar7 = {r["prompt"]: r for r in by.get("ar_t07", [])}
    def med(xs):
        xs = sorted(xs)
        return (xs[(len(xs) - 1) // 2] + xs[len(xs) // 2]) / 2

    ar_ms = med([float(r["ms"]) / int(r["tokens"]) for r in ar.values()])
    print("| method | judge NLL | 4-gram rep | passes / token | ms / token (median, min) | AR's / this (median) "
          "| tokens = AR's (same temp) |")
    print("|---|---|---|---|---|---|---|")
    for name in METHODS:
        rs = by.get(name)
        if not rs:
            continue
        toks = sum(int(r["tokens"]) for r in rs)
        nll = sum(float(r["nll"]) for r in rs) / len(rs)
        rep = sum(float(r["rep4"]) for r in rs) / len(rs)
        ps = sum(int(r["passes"]) for r in rs) / toks
        per = [float(r["ms"]) / int(r["tokens"]) for r in rs]
        ms = med(per)
        ref = ar7 if name.endswith("_t07") else ar
        same = sum(r["ids"] == ref[r["prompt"]]["ids"] for r in rs if r["prompt"] in ref)
        print(f"| {name} | {nll:.3f} | {rep:.3f} | {ps:.3f} | {ms:.1f}, {min(per):.1f} | {ar_ms / ms:.2f}x | "
              f"{same}/{len(rs)} |")
    print()
    print("| method | rounds | tokens / round | accepted drafts per round: mean | distribution (0..k-1 accepted) |")
    print("|---|---|---|---|---|")
    for name in METHODS:
        rs = by.get(name)
        if not rs or "acc" not in rs[0] or not name.startswith("spec"):
            continue
        acc = [0] * len(rs[0]["acc"].split(","))
        for r in rs:
            for i, a in enumerate(map(int, r["acc"].split(","))):
                acc[i] += a
        rounds = sum(acc)
        mean = sum(i * a for i, a in enumerate(acc)) / rounds
        toks = sum(int(r["tokens"]) for r in rs)
        print(f"| {name} | {rounds} | {toks / rounds:.2f} | {mean:.2f} | {' '.join(map(str, acc))} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin")
    ap.add_argument("--ckpt")
    ap.add_argument("--out")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--mask_id", type=int, default=8)          # runs/next6 predates RUN/diffusion.npy
    ap.add_argument("--pause", type=float, default=20.0)
    ap.add_argument("--prompts", default="")                   # e.g. 0,4,7: a subset
    ap.add_argument("--table")
    ap.add_argument("--bench", type=int, default=0)            # R rounds of the methods interleaved, no judge
    ap.add_argument("--bench-table")
    a = ap.parse_args()
    if a.table:
        table(a.table)
        return
    if a.bench_table:
        bench_table(a.bench_table)
        return
    run_dir = Path(a.ckpt).parent
    tok, ps = prompts(run_dir / "tokenizer.json")
    sel = [int(i) for i in a.prompts.split(",")] if a.prompts else range(len(ps))
    done = set()
    out = Path(a.out)
    if out.exists():
        done = {(r["method"], r["prompt"]) for r in map(json.loads, out.read_text().splitlines()) if r}
    if a.bench:
        for b in range(a.bench):
            for name in a.methods.split(","):
                for i in sel:
                    if swap_gb() > 14 or thermal():
                        print(f"stopping: swap {swap_gb():.1f} GB, thermal warning {thermal()}")
                        return
                    gen, m = run_one(a.bin, a.ckpt, ps[i][2], METHODS[name], a.n, a.seed, a.mask_id, judge=False)
                    with out.open("a") as f:
                        f.write(json.dumps(dict(method=name, prompt=i, round=b, ids=gen, **m)) + "\n")
                    print(f"bench {b} {name} {i}: ms {m['ms']} gpu_ms {m['gpu_ms']}", flush=True)
            time.sleep(a.pause)
        return
    for name in a.methods.split(","):
        for i in sel:
            if (name, i) in done:
                continue
            if swap_gb() > 14 or thermal():
                print(f"stopping: swap {swap_gb():.1f} GB, thermal warning {thermal()}")
                return
            kind, text, ids = ps[i]
            gen, m = run_one(a.bin, a.ckpt, ids, METHODS[name], a.n, a.seed, a.mask_id)
            rec = dict(method=name, prompt=i, kind=kind, ids=gen, text=tok.decode(gen), **m)
            with out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"{name} {i} {kind}: tokens {m['tokens']} passes {m['passes']} ms {m['ms']} nll {m['nll']} "
                  f"rep4 {float(m['rep4']):.3f} {m.get('acc', '')}", flush=True)
        time.sleep(a.pause)


if __name__ == "__main__":
    main()
