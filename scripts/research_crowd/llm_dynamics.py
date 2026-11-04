"""Crowd training dynamics on the real model (docs/crowd_training.md "Training the LLM"): K workers x S steps per round,
merged by crowd_llm_tool's integer average, against one continuous run on the same windows (batch 1, the windows in
the crowd's order) and synchronous data parallelism (batch K, step s of a round = the K jobs' s-th windows). The val
loss of each arm on a fixed valid slice after every round's worth of tokens.

    uv run python scripts/research_crowd/llm_dynamics.py --out runs/crowd_llm_dyn --rounds 4 --workers 4 --steps 16
        [--device gpu] [--momentum zero --zero-base] [--outer nesterov --outer-lr 0.7 --outer-momentum 0.9]
        [--clip C] [--stale 1] [--delta-size] [--arms crowd,seq,sync]

The crowd arm's key in results.json names its settings (crowd_mzero_nesterov0.7_0.9, ...); each round records the
merge's output, the results' norms and (--delta-size) the gzip'd delta a returning worker would download.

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


def delta_stats(new, old):
    """The gzip'd delta bundle of state dir new from old (what a returning worker downloads), and the share of the
    int16 masters' entries (NAME.npy beside a NAME.e.npy; not trit E) that changed."""
    import gzip
    from crowd.llm import delta_bundle
    new, old = Path(new), Path(old)
    names = sorted(p.name for p in new.iterdir() if p.is_file())
    gz = len(gzip.compress(delta_bundle(new, old, names), 1))
    ch = tot = 0
    for n in names:
        stem = n[:-4]
        if not n.endswith(".npy") or not (new / f"{stem}.e.npy").exists() or (stem == "E" and (new / "E.tacc.npy").exists()):
            continue
        x, y = np.load(new / n), np.load(old / n)
        if x.shape == y.shape:
            ch += int((x != y).sum())
            tot += x.size
    return dict(delta_gz=gz, masters_changed=ch / max(tot, 1))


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
    ap.add_argument("--device", default="cpu", help="TERN_DEVICE of the jobs, merges' evals and the seq/sync runs "
                    "(gpu: the same integers, ~20x faster here)")
    ap.add_argument("--momentum", default="mean", choices=["mean", "zero", "zero-after", "first"],
                    help="the crowd's merged momentum: the mean, zero (every round, round 0 too: nothing to send), "
                    "zero-after (round 0 keeps the base's), the first job's")
    ap.add_argument("--zero-base", action="store_true", help="every arm (seq, sync too) from the base with its "
                    "momentum zeroed")
    ap.add_argument("--outer", default="none", choices=["none", "nesterov"],
                    help="the crowd's outer optimizer on the masters' averaged change (crowd_llm_tool merge outer=)")
    ap.add_argument("--outer-lr", default="0.7")
    ap.add_argument("--outer-momentum", default="0.9")
    ap.add_argument("--clip", default="0", help="the merge's clip= (each result's change at most CLIP x the median's)")
    ap.add_argument("--stale", type=int, default=0, choices=[0, 1],
                    help="1: the jobs of round r >= 1 train from round r - 1's state (handed out a round early, as "
                    "crowd/llm.py --overlap 1 does), each result merged as its change from there onto round r's")
    ap.add_argument("--delta-size", action="store_true", help="per crowd round, the gzip'd delta a returning worker "
                    "downloads (crowd/llm.py's delta_bundle, gzip -1) and the share of master entries it changes")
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
    base = J.complete_state(a.base, out / "base")
    names = J.state_files(a.base)
    if a.zero_base:                       # the base merged alone with momentum=zero, its run files beside
        z = out / "base0"
        if not z.exists():
            J.merge(tool, z, names, base, [base], momentum="zero")
            for p in base.iterdir():
                if p.is_file() and not (z / p.name).exists():
                    J.link_or_copy(p, z / p.name)
        base = z
    # the windows: job (r, k)'s data dir, and its windows' starts in train.bin
    starts = {}
    for r in range(R):
        for k in range(K):
            jd = out / "jobs" / f"{r}-{k}"
            jd.parent.mkdir(parents=True, exist_ok=True)
            if not (jd / "windows.txt").exists():
                J.run([tool, "jobdata", f"{a.data}/train.bin", jd, S, T, J.mix(a.seed, r, k), f"{a.data}/valid.bin", T])
            starts[r, k] = [int(x) for x in (jd / "windows.txt").read_text().split()[3:]]
    dev = a.device
    if "val0" not in res:
        guard()
        res["val0"] = J.evaluate(tr, base, a.data, a.eval_tokens, T, threads=a.threads, device=dev)
        log(f"base: val {res['val0']}")
        save()

    if "crowd" in a.arms.split(","):
        key = "crowd" if a.momentum == "mean" else f"crowd_m{a.momentum}"
        if a.outer != "none":
            key += f"_{a.outer}{a.outer_lr}_{a.outer_momentum}"
        if a.clip != "0":
            key += f"_clip{a.clip}"
        if a.stale:
            key += "_stale1"
        om = out / f"om_{key}"
        cr = res.setdefault(key, [])
        mom = "zero" if a.momentum == "zero-after" else a.momentum
        if not cr:
            z = out / "round_0"
            if z.exists():
                shutil.rmtree(z)
            if a.momentum == "zero":        # round 0 without momentum too: the base merged alone, momentum zeroed
                J.merge(tool, z, names, base, [base], momentum="zero")
                for f in J.RUN_FILES:
                    if not (z / f).exists() and (base / f).exists():
                        J.link_or_copy(base / f, z / f)
            else:
                J.complete_state(base, z)
        state = out / f"round_{len(cr)}"
        for r in range(len(cr), R):
            t0 = time.time()
            results = []
            # (--stale 1: the jobs' base is the round before's state, kept on disk until this round is merged)
            jb = out / f"round_{r - 1}" if a.stale and r > 0 else state
            for k in range(K):
                guard()
                rd, o = J.run_job(tr, out / "work" / f"{r}-{k}", jb, out / "jobs" / f"{r}-{k}", S, T,
                                  J.mix(a.seed + 7, r, k), a.opts, threads=a.threads, device=dev)
                results.append(rd)
                log(f"round {r} job {k}: {[ln for ln in o.splitlines() if ln.startswith('val ')]}")
            nxt = out / f"round_{r + 1}"
            outer = None
            if a.outer != "none":
                outer = dict(lr=a.outer_lr, beta=a.outer_momentum, om_in=om / f"r{r}" if r > 0 else None,
                             om_out=om / f"r{r + 1}")
            t_m = time.time()
            mo = J.merge(tool, nxt, names, state, results, momentum=mom, outer=outer, clip=a.clip, base=jb)
            t_m = round(time.time() - t_m, 1)
            log(mo.strip() + f" ({t_m} s)")
            for f in J.RUN_FILES:
                if not (nxt / f).exists() and (state / f).exists():
                    J.link_or_copy(state / f, nxt / f)
            guard()
            v = J.evaluate(tr, nxt, a.data, a.eval_tokens, T, threads=a.threads, device=dev)
            row = dict(round=r + 1, val=v, seconds=round(time.time() - t0, 1), merge=mo.strip(), norms=J.merge_norms(mo),
                       merge_s=t_m)
            if a.delta_size:
                row.update(delta_stats(nxt, state))
                log(f"crowd round {r + 1}: the delta {row['delta_gz'] / 1e6:.1f} MB gzip'd, "
                    f"{row['masters_changed']:.2%} of the masters' entries changed")
            cr.append(row)
            log(f"crowd round {r + 1}: val {v}")
            save()
            shutil.rmtree(out / "work")
            gone = r - 1 if a.stale else r                 # (keep the newest, with --stale the two newest)
            if gone >= 0 and (out / f"round_{gone}").exists():
                shutil.rmtree(out / f"round_{gone}")
            if (om / f"r{r}").exists():
                shutil.rmtree(om / f"r{r}")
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
                  + a.opts.split(), log=out / f"{arm}.out", threads=a.threads, device=dev)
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
