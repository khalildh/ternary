"""Crowd training dynamics on the real model (docs/crowd_training.md "Training the LLM"): K workers x S steps per round,
merged by crowd_llm_tool's integer average, against one continuous run on the same windows (batch 1, the windows in
the crowd's order) and synchronous data parallelism (batch K, step s of a round = the K jobs' s-th windows). The val
loss of each arm on a fixed valid slice after every round's worth of tokens.

    uv run python scripts/research_crowd/llm_dynamics.py --out runs/crowd_llm_dyn --rounds 4 --workers 4 --steps 16

Python because it spawns the trainer and the tool; the arms run one after another (a full-weight job at seq 256 peaks
at ~11 GB). Writes OUT/results.json and OUT/log.txt.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from crowd import llm_jobs as J  # noqa: E402
from ternary.paths import ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "runs/next6-l8/step_03973"))
    ap.add_argument("--data", default=str(ROOT / "data/next-pile2c"))
    ap.add_argument("--out", default=str(ROOT / "runs/crowd_llm_dyn"))
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--eval-tokens", type=int, default=8192)
    ap.add_argument("--opts", default=J.DEFAULT_OPTS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--arms", default="crowd,seq,sync")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    exe = J.build_native()
    tr, tool = exe["hybrid_int_train"], exe["crowd_llm_tool"]
    res_path = out / "results.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else {}
    res.setdefault("settings", vars(a))
    logf = open(out / "log.txt", "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    def save():
        res_path.write_text(json.dumps(res, indent=1))

    def guard():
        f = J.free_memory_percent()
        if f < 20:
            log(f"free memory {f}% < 20%: stopping")
            save()
            sys.exit(2)

    R, K, S, T = a.rounds, a.workers, a.steps, a.seq
    base = J.complete_state(a.base, out / "round_0")
    names = J.state_files(a.base)
    # the windows: job (r, k)'s data dir, and its windows' starts in train.bin
    starts = {}
    for r in range(R):
        for k in range(K):
            jd = out / "jobs" / f"{r}-{k}"
            jd.parent.mkdir(parents=True, exist_ok=True)
            if not (jd / "windows.txt").exists():
                J.run([tool, "jobdata", f"{a.data}/train.bin", jd, S, T, J.mix(a.seed, r, k), f"{a.data}/valid.bin", T])
            starts[r, k] = [int(x) for x in (jd / "windows.txt").read_text().split()[3:]]
    if "val0" not in res:
        guard()
        res["val0"] = J.evaluate(tr, base, a.data, a.eval_tokens, T, threads=a.threads)
        log(f"base: val {res['val0']}")
        save()

    if "crowd" in a.arms.split(","):
        cr = res.setdefault("crowd", [])
        state = out / f"round_{len(cr)}"
        for r in range(len(cr), R):
            t0 = time.time()
            results = []
            for k in range(K):
                guard()
                rd, o = J.run_job(tr, out / "work" / f"{r}-{k}", state, out / "jobs" / f"{r}-{k}", S, T,
                                  J.mix(a.seed + 7, r, k), a.opts, threads=a.threads)
                results.append(rd)
                log(f"round {r} job {k}: {[ln for ln in o.splitlines() if ln.startswith('val ')]}")
            nxt = out / f"round_{r + 1}"
            mo = J.merge(tool, nxt, names, state, results)
            log(mo.strip())
            for f in J.RUN_FILES:
                if not (nxt / f).exists() and (state / f).exists():
                    J.link_or_copy(state / f, nxt / f)
            guard()
            v = J.evaluate(tr, nxt, a.data, a.eval_tokens, T, threads=a.threads)
            cr.append(dict(round=r + 1, val=v, seconds=round(time.time() - t0, 1), merge=mo.strip()))
            log(f"crowd round {r + 1}: val {v}")
            save()
            shutil.rmtree(out / "work")
            if r > 0 and (out / f"round_{r}").exists():
                shutil.rmtree(out / f"round_{r}")     # (keep the base's links and the newest)
            state = nxt

    for arm, B in (("seq", 1), ("sync", K)):
        if arm not in a.arms.split(",") or arm in res:
            continue
        order = []
        for r in range(R):
            if B == 1:
                for k in range(K):
                    order += starts[r, k]
            else:
                for s in range(S):
                    order += [starts[r, k][s] for k in range(K)]
        np.save(out / f"{arm}_starts.npy", np.array(order, dtype=np.int64))
        steps = len(order) // B
        every = steps // R
        rd = out / f"run_{arm}"
        if rd.exists():
            shutil.rmtree(rd)
        guard()
        t0 = time.time()
        o = J.run([tr, "train", rd, f"from={base}", "from_opt=1", f"data={a.data}", f"starts={out}/{arm}_starts.npy",
                   f"batch={B}", f"seq={T}", f"tokens={steps * B * T}", "sched=wsd", "warmup_tokens=0",
                   f"ckpt_every={every}", f"eval_tokens={a.eval_tokens}", "resume_dir=0", f"seed={a.seed + 7}"]
                  + a.opts.split(), log=out / f"{arm}.out", threads=a.threads)
        vals = [dict(round=i + 1, val=float(ln.split()[6])) for i, ln in
                enumerate(x for x in o.splitlines() if x.startswith("val "))]
        res[arm] = dict(vals=vals, seconds=round(time.time() - t0, 1), batch=B, steps=steps)
        log(f"{arm}: {vals}")
        save()
        for p in rd.glob("step_*"):
            shutil.rmtree(p)
    log("done")


if __name__ == "__main__":
    main()
