"""Evaluation results per model, for the chat client's Benchmarks panel.

Evaluations append one JSON object per run to RUN/evals.jsonl (`record`): {"suite", "time", "commit", "n",
"metrics": {name: value}, "headline": [metric names to show first]}. `phase0.stepwise eval` and `phase0.babi eval`
record theirs. modelbench results (`--out runs/bench.jsonl`, docs/modelbench.md) count for a model when their
`model` label is the run's name or their `model_path` is inside the run. `latest` gives the newest of each suite.
"""

import json
import subprocess
import time
from pathlib import Path

FILE = "evals.jsonl"
BENCH_HEADLINE = ["lm.nll", "lm.ppl", "lm.bpb", "lm.top1", "recall.16.acc", "needle.64.d10.acc"]


def commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def record(run, suite, metrics, n=None, headline=("mean",), **extra):
    """Append an evaluation of the model in directory `run` to RUN/evals.jsonl; returns the entry."""
    entry = {"suite": suite, "time": int(time.time()), "commit": commit(), "n": n,
             "metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()},
             "headline": [h for h in headline if h in metrics], **extra}
    with open(Path(run) / FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def _read(path):
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def _bench_entries(run, bench_files):
    run = Path(run).resolve()
    for f in bench_files:
        for b in _read(f):
            mp = Path(b.get("model_path") or "")
            mp = mp if mp.is_absolute() else Path(f).resolve().parent.parent / mp
            if b.get("model") == run.name or run in mp.resolve().parents or mp.resolve() == run:
                m = b.get("metrics", {})
                yield {"suite": "modelbench", "time": b.get("unix_time"), "commit": b.get("commit"),
                       "n": (b.get("data") or {}).get("seqs"), "metrics": m,
                       "headline": [h for h in BENCH_HEADLINE if h in m]}


def latest(model_path, bench_files=()):
    """The newest entry of each suite for the model at model_path (a run directory, or a file in one), newest
    first."""
    p = Path(model_path)
    run = p if p.is_dir() else p.parent
    best = {}
    for e in [*_read(run / FILE), *_bench_entries(run, bench_files)]:
        s = e.get("suite")
        if s and (s not in best or (e.get("time") or 0) >= (best[s].get("time") or 0)):
            best[s] = e
    return sorted(best.values(), key=lambda e: -(e.get("time") or 0))
