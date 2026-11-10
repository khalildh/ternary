"""The toy for operand binding (docs/tools_unified.md, M2): a word-level tokenizer, a base checkpoint, the merge with
calc, sort, echo and bind, SFT data in two formats (literal operands / references), two fine-tunes from the same
merged step with the same budget, the unified scorer on held-out cases with the training keys excluded.

    uv run python scripts/research_tools/toy_bind.py DIR [--tokens 600000] [--dim 128 --layers 4] [--sessions 12000] [--n 300]
Python: it spawns the compiled trainer and the scorer.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WT))
EXE = WT / "examples/hybrid_int_train"           # uv run python -m tern.compiler examples/hybrid_int_train.tern


def sh(cmd, log, env=None, cap=3600):
    t0 = time.time()
    e = {**os.environ, "TERN_DEVICE": "cpu", "TERN_THREADS": "2", **(env or {})}
    with open(log, "a") as f:
        f.write(f"$ {' '.join(map(str, cmd))}\n")
        f.flush()
        r = subprocess.run(["perl", "-e", f"alarm {cap}; exec @ARGV", "nice", "-n", "10", *map(str, cmd)],
                           stdout=f, stderr=subprocess.STDOUT, cwd=WT, env=e)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd} failed ({r.returncode}); see {log}")
    return time.time() - t0


def last_step(run):
    return sorted(p for p in Path(run).glob("step_*") if p.is_dir())[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--tokens", type=int, default=600_000)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--sessions", type=int, default=12000)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--arms", default="literal,bind")
    a = ap.parse_args()
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    log = d / "log.txt"
    from tfs import tooleval as TE
    from tfs import toy as TOY
    from tfs import tools as TL
    from tfs import merge as M
    tj = d / "tokenizer.json"
    if not tj.exists():
        v0 = TE.toy_tokenizer(tj)
        print("tokenizer:", v0, "tokens", flush=True)
    base = d / "base"
    if not base.exists():
        n = TOY.base_corpus(tj, d / "base_data", 2000)
        print("base corpus", n, "tokens", flush=True)
        dt = sh([EXE, "train", base, f"data={d / 'base_data'}", "vocab=256", f"dim={a.dim}", f"layers={a.layers}",
                 "heads=4", "ffn_dk=8", "batch=16", "seq=256", "tokens=200000", "eval_tokens=8192"], log)
        print(f"base: {dt:.0f} s", flush=True)
    src = last_step(base)
    import shutil
    shutil.copyfile(tj, base / "tokenizer.json")
    merged = d / "merged" / src.name
    if not merged.exists():
        M.merge(src, merged, log=print, tools=["calc", "sort", "echo", "bind"])
        print("merge check:", M.check(src, merged, 3), flush=True)
    ts = TL.Toolset.load(merged)
    mtj = merged.parent / "tokenizer.json"
    for arm in a.arms.split(","):
        data = d / f"data_{arm}"
        if not (data / "train.bin").exists():
            st = TE.write_data(ts, mtj, data, a.sessions, 300, seed=0, bind=(arm == "bind"))
            print(arm, "data:", json.dumps(st), flush=True)
        run = d / f"tuned_{arm}"
        if not run.exists():
            dt = sh([EXE, "train", run, f"data={data}", f"from={merged}", f"tokens={a.tokens}", "eval_tokens=8192"], log)
            print(f"{arm}: trained {a.tokens} tokens in {dt:.0f} s", flush=True)
        step = last_step(run)
        TL.copy_tools(merged, step)
        shutil.copyfile(mtj, run / "tokenizer.json")
        res = d / f"score_{arm}.json"
        if not res.exists():
            dt = sh([sys.executable, "-m", "tfs.tooleval", "score", step, "--n", a.n, "--seed", 7, "--exclude",
                     data / "keys.json", "--json", res], log, env={"PYTHONPATH": str(WT)})
            print(f"{arm}: scored in {dt:.0f} s", flush=True)
        r = json.loads(res.read_text())
        print(TE.table(r, arm), flush=True)


if __name__ == "__main__":
    main()
