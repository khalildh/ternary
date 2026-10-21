"""Benchmark checkpoints of the integer hybrid in one command: the model benchmarks (examples/modelbench_hybrid.tern:
held-out loss and bits per byte, in-context tasks, every task file of data/tasks/, memory, consistency, speed), then the
chat checks (bench/chat_checks.py) merged into the same record; one JSON line per checkpoint appended to
runs/bench_hybrid.jsonl, then the table of every run in the file (docs/modelbench.md "The integer hybrid").

    uv run python -m bench.run runs/RUN/step_NNNNN [more checkpoints]     # the standard configuration (~30-40 min each)
    uv run python -m bench.run CKPT --quick                               # 200 items per task, 16 LM windows (~3 min)
    uv run python -m bench.run CKPT --sparse THR.npy                      # sparse pairs (docs/integer_hybrid.md)
    uv run python -m bench.run CKPT --longctx                             # + longctx (plain / YaRN at 2k-8k, ~4 min/window)
    uv run python -m bench.run --bigram                                   # the bigram floor (500 items per task)
    uv run python -m bench.run --table                                    # only print the table
    uv run python -m tern examples/modelbench_compare.tern runs/bench_hybrid.jsonl --base 0   # paired differences

--device gpu (default: the forward on the GPU in batches of at most 8 sequences, which shares the GPU with training
runs) or cpu (the tensor code: the same integers, ~3x slower). Runs are niced. Build data/tasks/ first:
`uv run --with pyarrow python -m bench.tasks`.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from ternary.paths import ROOT, RUNS

from .tasks import EVAL_TASKS

EX = ROOT / "examples"
STD = ROOT / "tern" / "std"
OUT = RUNS / "bench_hybrid.jsonl"
TASK_DIR = ROOT / "data" / "tasks"
ADAPTER = EX / "modelbench_hybrid.tern"
ADAPTER_SOURCES = [ADAPTER, STD / "modelbench.tern", STD / "bpe.tern", STD / "json.tern",
                   *(EX / f for f in ("hybrid_int_model.tern", "hybrid_int_decode.tern", "hybrid_int_kernels.tern",
                                      "int_params.tern"))]
BIGRAM = EX / "modelbench_bigram.tern"
STANDARD = ["--only", "lm,induction,recall,needle,tasks,memory,consistency,speed", "--reps", "1"]

# the table: (column, metric); HellaSwag acc_norm (as usually reported), the other tasks acc
TASK_COLS = [("HellaSwag", "tasks.hellaswag.acc_norm"), ("ARC-E", "tasks.arc_easy.acc"),
             ("ARC-C", "tasks.arc_challenge.acc"), ("PIQA", "tasks.piqa.acc"), ("WinoGr", "tasks.winogrande.acc"),
             ("LAMBADA", "tasks.lambada_openai.acc"), ("LAMB ppl", "tasks.lambada_openai.ppl"),
             ("BLiMP", "tasks.blimp.acc"), ("capitals", "tasks.capitals.acc"), ("facts", "tasks.facts.acc"),
             ("a+b", "tasks.arith_add.acc"), ("a*b", "tasks.arith_mul.acc")]
COLS = [("loss", "lm.nll"), ("bpb", "lm.bpb"), ("top1", "lm.top1"), *TASK_COLS, ("chat", "chat.acc"),
        ("stop", "chat.stop_rate"), ("rep4", "chat.rep4"), ("len", "chat.mean_len")]


def build(out, program, sources):
    """Compile program into out unless out is newer than every source."""
    from tern.compiler import build as tern_build
    out = Path(out)
    if not out.exists() or out.stat().st_mtime < max(p.stat().st_mtime for p in sources):
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"build {out.relative_to(ROOT)}", file=sys.stderr)
        tern_build(program.read_text(), str(out), str(program))
    return out


def commit():
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT)
    return r.stdout.strip()


def task_files(names=EVAL_TASKS):
    files = [TASK_DIR / f"{n}.jsonl" for n in names]
    missing = [f for f in files if not f.exists()]
    if missing:
        print(f"missing task files (uv run --with pyarrow python -m bench.tasks): {[str(m) for m in missing]}",
              file=sys.stderr)
    return [str(f) for f in files if f.exists()]


def label(ckpt):
    p = Path(ckpt).resolve()
    return f"{p.parent.name}/{p.name}"


def run_bench(cmd, device, tmp):
    env = {**os.environ, "TERN_DEVICE": device, "TERN_LINE_BUFFERED": "1"}  # results as each task finishes
    if tmp.exists():
        tmp.unlink()
    r = subprocess.run(["nice", "-n", "10", *cmd, "--out", str(tmp)], cwd=ROOT, env=env, text=True)
    if r.returncode != 0:
        raise SystemExit(f"benchmark failed ({r.returncode}): {' '.join(cmd)}")
    (rec,) = [json.loads(x) for x in tmp.read_text().splitlines() if x.strip()]
    tmp.unlink()
    return rec


def quick_args(a):
    return ["--seqs", "16", "--task-limit", "200"] if a.quick else []


def bench_ckpt(ckpt, a):
    exe = build(ROOT / "build" / "modelbench_hybrid", ADAPTER, ADAPTER_SOURCES)
    name = label(ckpt) + (f" sparse={Path(a.sparse).stem}" if a.sparse else "") + (" (quick)" if a.quick else "")
    std = list(STANDARD)
    if a.longctx:
        std[1] += ",longctx"
        std += ["--longctx-seqs", str(a.longctx_seqs)]
    cmd = [str(exe), str(ckpt), *std, "--tasks", ",".join(task_files()), "--name", name, "--commit", commit(),
           *quick_args(a), *(["--sparse", str(a.sparse)] if a.sparse else [])]
    rec = run_bench(cmd, a.device, ROOT / "build" / "bench_run.tmp.jsonl")
    if not a.no_chat:
        from .chat_checks import run_checks
        ch = run_checks(ckpt, device="cpu" if a.device == "cpu" else "gpu", max_new=a.max_new, sparse=a.sparse)
        rec["metrics"].update(ch["metrics"])
        rec["series"].update(ch["series"])
        rec["chat_replies"] = ch["replies"]
    return rec


def bench_bigram(a):
    exe = build(ROOT / "build" / "modelbench_bigram", BIGRAM, [BIGRAM, STD / "modelbench.tern", STD / "bpe.tern"])
    n = a.bigram_tokens
    cmd = [str(exe), "data/mix/train.bin", "--train-tokens", str(n), "--vocab", "32768", "--data", "data/mix/valid.bin",
           "--tokenizer", "data/mix/tokenizer.json", *STANDARD, "--tasks", ",".join(task_files()),
           "--name", f"bigram {n // 1000000}M tokens" + (" (quick)" if a.quick else ""), "--commit", commit(),
           *(quick_args(a) or ["--task-limit", str(a.bigram_task_limit)])]
    return run_bench(cmd, "cpu", ROOT / "build" / "bench_bigram.tmp.jsonl")


def fmt(v, metric):
    if v is None:
        return "-"
    if metric.endswith(".ppl") or metric == "chat.mean_len":
        return f"{v:.1f}"
    if metric.startswith("tasks.") or metric.startswith("chat.") or metric == "lm.top1":
        return f"{100 * v:.1f}"
    return f"{v:.3f}"


def table(path):
    """A markdown table of every run in path: loss, bits per byte, top-1, task accuracies (%) with the standard error
    of the first task, chat checks."""
    recs = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []
    lines = ["| model | " + " | ".join(c for c, _ in COLS) + " |", "|---|" + "---:|" * len(COLS)]
    for r in recs:
        m = r["metrics"]
        cells = [fmt(m.get(k), k) for _, k in COLS]
        lines.append(f"| {r['model']} | " + " | ".join(cells) + " |")
    if recs:
        m = recs[0]["metrics"]
        chance = [fmt(m.get(k.rsplit(".", 1)[0] + ".chance"), k) if k.startswith("tasks.") and "lambada" not in k
                  else "-" for _, k in COLS]
        lines.append("| chance | " + " | ".join(chance) + " |")
        ses = [f"±{100 * m[k.rsplit('.', 1)[0] + '.acc_se']:.1f}" if k.startswith("tasks.") and
               k.rsplit(".", 1)[0] + ".acc_se" in m and not k.endswith(".ppl") else "" for _, k in COLS]
        lines.append(f"| (s.e., {recs[0]['model']}) | " + " | ".join(ses) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ckpts", nargs="*", help="checkpoints RUN/step_NNNNN")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--quick", action="store_true", help="200 items per task and 16 LM windows (not comparable)")
    ap.add_argument("--no-chat", action="store_true", help="skip the chat checks")
    ap.add_argument("--sparse", help="sparse pairs: the cube's pair thresholds (NL, F^2) int64 .npy, in the scores, "
                                     "the decoder and the chat checks (docs/integer_hybrid.md \"Sparse pairs\")")
    ap.add_argument("--longctx", action="store_true",
                    help="also longctx: loss by position on book text at 2048 / 4096 / 8192 tokens, plain RoPE and "
                         "YaRN (GPU: ~4 min per window; docs/modelbench.md)")
    ap.add_argument("--longctx-seqs", type=int, default=4, help="longctx: windows per length")
    ap.add_argument("--max-new", type=int, default=96, help="chat checks: tokens per reply")
    ap.add_argument("--bigram", action="store_true", help="also the bigram floor (data/mix/train.bin)")
    ap.add_argument("--bigram-tokens", type=int, default=10_000_000)
    ap.add_argument("--bigram-task-limit", type=int, default=500,
                    help="items per task for the bigram (its decoder rebuilds a 32768-logit row per token: slow)")
    ap.add_argument("--table", action="store_true", help="only print the table")
    a = ap.parse_args(argv)
    if not a.table:
        jobs = list(a.ckpts) + ([None] if a.bigram else [])
        for ck in jobs:
            rec = bench_bigram(a) if ck is None else bench_ckpt(ck, a)
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
    print(table(a.out))


if __name__ == "__main__":
    main()
