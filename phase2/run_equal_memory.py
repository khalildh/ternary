"""Run the Phase 3 equal-memory experiment: every (budget, seed, method) as one
phase2/equal_memory.py run, one after another. Design and pre-registered verdict:
docs/equal_memory.md.

- Sizes: the largest d per method and budget at batch 1 x 512 from phase2/max_model.py
  (SIZES below), checked with --verify.
- Order: budgets in the order given; inside a budget, seed by seed, and the method order is
  rotated per seed (seed 0: F B L, seed 1: B L F, seed 2: L F B), so a slow drift in machine
  load does not always hit the same method.
- Gate: before each run the load average and the GPU utilization are sampled. If the 1-minute
  load is above --max-load or the GPU is busier than --max-gpu %, the runner waits (up to
  --wait minutes, polling), then refuses to start: it stops (exit code 2) unless --force, in
  which case it starts the run with a loud warning. Both are recorded in runner.jsonl, and the
  analysis excludes runs that started busy.
- Resumable: a run whose summary.json exists is not repeated (delete the directory to redo it).
- Every run is capped at --minutes plus a generous allowance for evaluation and start-up.

    uv run python -m phase2.run_equal_memory                         # 2 GB, 3 seeds, 5 min: ~55 min
    uv run python -m phase2.run_equal_memory --budgets 2 1 0.5       # all three budgets
    uv run python -m phase2.run_equal_memory --list                  # print the plan, run nothing
    uv run python -m phase2.analyze_equal_memory                     # the tables and the verdict
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from phase2.equal_memory import METHODS, OUT_DIR, machine_state

# Largest d (multiple of 64) per method and budget at batch 1 x seq 512. Candidates came from
# phase2/max_model.py (3-step probes; runs/maxmodel/budgets_0.5_1_2.json, budgets_0.5_1_d256.json),
# then the sizing rule was applied with `--verify 30` (30 real steps under the limit, peak <= budget,
# no tolerance), which moved three of them down 64: lf-fused 896 -> 832 at 2 GB (peak 2.009 GB),
# bitnet 320 -> 256 and lf-fused 384 -> 320 at 0.5 GB (0.5008 and 0.5012 GB). docs/equal_memory.md.
SIZES = {
    2.0: {"float-adamw": 640, "bitnet": 640, "lf-fused": 832},
    1.0: {"float-adamw": 448, "bitnet": 448, "lf-fused": 512},
    0.5: {"float-adamw": 256, "bitnet": 256, "lf-fused": 320},
}


def plan(args):
    runs = []
    for budget in args.budgets:
        for i, seed in enumerate(args.seeds):
            order = args.methods[i % len(args.methods):] + args.methods[:i % len(args.methods)]
            for m in order:
                name = f"{args.prefix}b{budget:g}-{m}-s{seed}"
                runs.append(dict(name=name, method=m, dim=SIZES[budget][m], budget=budget, seed=seed))
    return runs


def gate(args, log):
    """Wait for a quiet machine. Returns (ok, last machine state)."""
    deadline = time.time() + args.wait * 60
    if args.wait_total is not None:
        deadline = min(deadline, args.session_start + args.wait_total * 60)
    while True:
        state = machine_state(3)
        load, gpu = state["load_avg"][0], state["gpu_util_pct"]
        busy = load > args.max_load or (gpu is not None and gpu > args.max_gpu)
        if not busy:
            return True, state
        if time.time() >= deadline:
            return False, state
        msg = f"machine busy (load {load:.1f} > {args.max_load} or GPU {gpu}% > {args.max_gpu}%), waiting ..."
        print(msg, flush=True)
        log(dict(event="wait", **state))
        time.sleep(30)


def verify(args):
    """The sizing rule: a model fits if its training peak over STEPS real steps under
    mx.set_memory_limit(budget) is <= budget (no tolerance)."""
    ok_all = True
    for budget in args.budgets:
        for m in args.methods:
            d = SIZES[budget][m]
            cmd = [sys.executable, "-m", "phase2.equal_memory", "--method", m, "--dim", str(d), "--budget",
                   str(budget), "--bench", str(args.verify)]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            lines = [l for l in r.stdout.splitlines() if l.startswith("{")]
            if r.returncode or not lines:
                print(f"{budget:g} GB {m:12s} d={d}: FAILED\n{r.stderr[-1000:]}", flush=True)
                ok_all = False
                continue
            b = json.loads(lines[-1])
            fits = b["peak_gb"] <= budget
            ok_all &= fits
            print(f"{budget:g} GB {m:12s} d={d:4d} {b['n_params'] / 1e6:6.1f}M  peak {b['peak_gb']:.4f} GB  "
                  f"{b['s_per_step'] * 1e3:6.1f} ms/step  {'fits' if fits else 'OVER BUDGET: use d - 64'}  "
                  f"(load {b['machine']['load_avg'][0]}, GPU {b['machine']['gpu_util_pct']}%)", flush=True)
    print("all sizes fit" if ok_all else "some sizes do NOT fit: fix SIZES before the real runs")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--budgets", type=float, nargs="+", default=[2.0], choices=sorted(SIZES))
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--minutes", type=float, default=5.0, help="training time per run (evaluation excluded)")
    p.add_argument("--eval-every-s", type=float, default=30.0)
    p.add_argument("--max-load", type=float, default=8.0, help="refuse to start a run above this 1-min load")
    p.add_argument("--max-gpu", type=float, default=50.0, help="refuse to start a run above this GPU utilization %%")
    p.add_argument("--wait", type=float, default=30.0, help="minutes to wait for a quiet machine before refusing")
    p.add_argument("--wait-total", type=float, help="cap on the minutes spent waiting over the whole session")
    p.add_argument("--force", action="store_true", help="start anyway when busy (with a loud warning)")
    p.add_argument("--prefix", default="", help="run-name prefix, e.g. 'dry-'")
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--list", action="store_true", help="print the plan and exit")
    p.add_argument("--verify", type=int, default=0, metavar="STEPS",
                   help="size check only: train each (budget, method) model STEPS steps under the limit and "
                        "report whether its peak stays within the budget (strict)")
    args = p.parse_args()

    args.session_start = time.time()
    runs = plan(args)
    out = Path(args.out_dir)
    if args.list:
        for r in runs:
            print(f"{r['name']:32s} {r['method']:12s} d={r['dim']:4d} budget {r['budget']:g} GB seed {r['seed']}")
        print(f"{len(runs)} runs x {args.minutes} min training (+ eval and start-up)")
        return
    if args.verify:
        verify(args)
        return
    out.mkdir(parents=True, exist_ok=True)
    runner_log = open(out / "runner.jsonl", "a")

    def log(row):
        runner_log.write(json.dumps(dict(row, t=time.time())) + "\n")
        runner_log.flush()

    log(dict(event="start", argv=sys.argv, runs=[r["name"] for r in runs]))
    t_start = time.time()
    for i, r in enumerate(runs, 1):
        if (out / r["name"] / "summary.json").exists():
            print(f"[{i}/{len(runs)}] {r['name']}: done already, skipping", flush=True)
            continue
        ok, state = gate(args, log)
        if not ok and not args.force:
            print(f"[{i}/{len(runs)}] {r['name']}: REFUSED, machine busy: load {state['load_avg']}, "
                  f"GPU {state['gpu_util_pct']}%. Stopping; rerun the same command later (finished runs "
                  f"are kept and skipped).", flush=True)
            log(dict(event="refused", run=r["name"], **state))
            sys.exit(2)
        if not ok:
            print("!" * 78 + f"\nWARNING: starting {r['name']} on a BUSY machine: load {state['load_avg']}, "
                  f"GPU {state['gpu_util_pct']}%. Its timings are not comparable.\n" + "!" * 78, flush=True)
        print(f"[{i}/{len(runs)}] {r['name']}: load {state['load_avg']}, GPU {state['gpu_util_pct']}% "
              f"(elapsed {(time.time() - t_start) / 60:.1f} min)", flush=True)
        log(dict(event="run", run=r["name"], busy=not ok, **state))
        cmd = [sys.executable, "-m", "phase2.equal_memory", "--method", r["method"], "--dim", str(r["dim"]),
               "--budget", str(r["budget"]), "--seed", str(r["seed"]), "--minutes", str(args.minutes),
               "--eval-every-s", str(args.eval_every_s), "--out-dir", str(out), "--name", r["name"]]
        cap = args.minutes * 60 * 3 + 600  # training + evaluation + start-up, generously
        t0 = time.time()
        try:
            rc = subprocess.run(cmd, timeout=cap).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
        log(dict(event="done", run=r["name"], returncode=rc, wall_s=time.time() - t0, busy_start=not ok))
        if rc != 0:
            print(f"[{i}/{len(runs)}] {r['name']}: FAILED ({rc})", flush=True)
    log(dict(event="end", wall_s=time.time() - t_start))
    print(f"all done in {(time.time() - t_start) / 60:.1f} min; now: uv run python -m phase2.analyze_equal_memory"
          f" --dir {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
