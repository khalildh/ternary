"""Fixed-checkpoint, reversed-order rollout reuse benchmark; no model updates.

python -m tfs.benchmark_graph_reuse --step STEP --data DATA/train.json \
    --decoder BIN --out RESULTS
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from .graph_rl import BatchedRunner, Circuits, dump


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("step", "data", "decoder", "out"):
        ap.add_argument(f"--{key}", type=Path, required=True)
    ap.add_argument("--graphs", type=int, default=4)
    ap.add_argument("--budget", type=int, default=384)
    a = ap.parse_args()
    cases = json.loads(a.data.read_text())[:a.graphs]
    a.out.mkdir(parents=True, exist_ok=True)
    modes = {"batched": (False, 0), "combined": (True, 0),
             "batched_skills": (False, 32), "combined_skills": (True, 32)}
    roots, runners, loads, rows, references = {}, {}, {}, [], {}

    def measure(mode, workload, repeat):
        runner, root = runners[mode], roots[mode]
        before = root.reuse.stats() if root.reuse else {}
        native = sum(c.execution_seconds for c in runner.circuits)
        shared, computed = runner.shared_positions, runner.computed_positions
        start = time.perf_counter()
        samples = [runner.sample_group(case["prompt"], a.budget,
                                       [31 + (i+1)*4+j for j in range(4)], greedy=workload == "repeated")
                   for i, case in enumerate(cases)]
        elapsed = time.perf_counter() - start
        # Includes prompt ingestion, Python/spec checks, native skills, IPC and GPU.
        if workload in references:
            assert samples == references[workload], (mode, workload, repeat)
        else:
            references[workload] = samples
        after = root.reuse.stats() if root.reuse else {}
        hits, misses = (after.get(k, 0)-before.get(k, 0) for k in ("hits", "misses"))
        rss = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(runner.policy.proc.pid)])) * 1024
        row = dict(mode=mode, workload=workload, repeat=repeat, seconds=elapsed,
                   attempts_per_second=4*len(cases)/elapsed,
                   circuit_seconds=sum(c.execution_seconds for c in runner.circuits)-native,
                   skill_hits=hits, skill_misses=misses, skill_hit_rate=hits/max(1, hits+misses),
                   skill_cache_peak_bytes=after.get("peak_bytes", 0),
                   skill_cache_stored_bytes=after.get("stored_bytes", 0), decoder_rss_bytes=rss,
                   shared_positions=runner.shared_positions-shared,
                   computed_positions=runner.computed_positions-computed, exact=True,
                   tape_sha256=hashlib.sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest())
        rows.append(row)
        dump(a.out / "results.json", dict(load_seconds=loads, rows=rows))
        print(json.dumps(row), flush=True)

    try:
        for mode, (shared, cache) in modes.items():
            start = time.perf_counter()
            roots[mode] = Circuits(a.step, a.out / mode, 2048, reuse_mb=cache)
            runners[mode] = BatchedRunner(a.step, a.decoder, roots[mode], 4, shared=shared)
            loads[mode] = time.perf_counter()-start
        # Report cold measurements too; allocations/compilation are not hidden.
        for mode in modes:
            measure(mode, "sampled", "cold")
        for workload in ("sampled", "repeated"):
            for repeat, order in enumerate((list(modes), list(reversed(modes)))):
                for mode in order:
                    measure(mode, workload, repeat)
        for workload, samples in references.items():
            dump(a.out / f"{workload}_tapes.json", samples)
    finally:
        for runner in runners.values():
            runner.close()
        for root in roots.values():
            root.close()


if __name__ == "__main__":
    main()
