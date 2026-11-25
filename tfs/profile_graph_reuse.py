"""Alternate reuse ablations graph by graph inside one full-model decoder.

All modes use the current attention kernel and retain the same model/workspace allocation. Training benchmarks must
separately measure process startup and memory residency. Native fused phase
counters measure enqueue/final synchronization, not independent GPU kernel time.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

from .graph_rl import BatchedRunner, Circuits, dump


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("step", "data", "decoder", "out"):
        ap.add_argument(f"--{key}", type=Path, required=True)
    ap.add_argument("--graphs", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--budget", type=int, default=384)
    a = ap.parse_args()
    if a.graphs < 1 or a.rounds < 1:
        ap.error("positive graphs and rounds required")
    cases = json.loads(a.data.read_text())[:a.graphs]
    a.out.mkdir(parents=True, exist_ok=True)
    root, runner, old_cache = None, None, None
    rows, references = [], {}
    start = time.perf_counter()
    try:
        root = Circuits(a.step, a.out / "circuits", 2048, reuse_mb=32, profile=True)
        mask = sum(1 << i for i, t in enumerate(root.spec_tools)
                   if t.kind in ("calc", "sort", "big", "vm"))
        old_cache = root.lib.tn_reuse_create(root.context, mask, 32*1048576)
        assert old_cache
        runner = BatchedRunner(a.step, a.decoder, root, 4, shared=True, profile=True)
        load_seconds = time.perf_counter()-start
        modes = {
            "batched_unfused": (False, False, None),
            "combined_unfused_legacy_cache": (True, False, old_cache),
            "combined_fused": (True, True, root.reuse.pointer),
            "batched_fused": (False, True, None),
        }
        totals, current = {}, None
        request = runner.policy.request

        def timed_request(command, *args, **kwargs):
            if command == "reset":
                shared, fused, _ = modes[current]
                command += f" share={int(shared)} fused={int(fused)}"
            tick = time.perf_counter()
            reply = request(command, *args, **kwargs)
            totals["decoder_seconds"] += time.perf_counter()-tick
            totals["decoder_requests"] += 1
            for line in reply:
                if line[0] == "batch_cost":
                    totals["feed_phase_seconds"] += int(line[1])/1e9
                    totals["sample_phase_seconds"] += int(line[2])/1e9
            return reply

        runner.policy.request = timed_request

        def native_times():
            return [[root.lib.tn_profile_stat(t, k) for k in range(6)]
                    for t in range(len(root.spec_tools))]

        for repeat in range(a.rounds):
            for graph, case in enumerate(cases):
                # Each mode occupies each order position over four rounds.
                names = list(modes)
                offset = (repeat+graph) % len(names)
                names = names[offset:] + names[:offset]
                for current in names:
                    _, _, cache = modes[current]
                    for lane in runner.circuits:
                        assert root.lib.tn_reuse_attach(lane.context, cache) == 0
                    totals = dict(decoder_seconds=0.0, decoder_requests=0,
                                  feed_phase_seconds=0.0, sample_phase_seconds=0.0)
                    native_start = sum(c.execution_seconds for c in runner.circuits)
                    before = native_times()
                    tick = time.perf_counter()
                    samples = runner.sample_group(case["prompt"], a.budget,
                                                  [31+(graph+1)*4+j for j in range(4)])
                    elapsed = time.perf_counter()-tick
                    if graph not in references:
                        references[graph] = samples
                    assert samples == references[graph], (repeat, graph, current)
                    after = native_times()
                    row = dict(round=repeat, graph=graph, mode=current, seconds=elapsed, **totals,
                               circuit_seconds=sum(c.execution_seconds for c in runner.circuits)-native_start,
                               tools={t.kind: dict(zip(("total", "execute", "compare", "copy", "attention_rows", "nonzero_rows"),
                                                       ((x-y)/1e9 if j < 4 else x-y
                                                        for j, (x, y) in enumerate(zip(after[i], before[i])))))
                                      for i, t in enumerate(root.spec_tools)},
                               exact=True,
                               tape_sha256=hashlib.sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest())
                    rows.append(row)
                    dump(a.out / "results.json", dict(config={k: str(v) if isinstance(v, Path) else v
                                                              for k, v in vars(a).items()},
                                                       load_seconds=load_seconds, rows=rows))
                    print(json.dumps(row), flush=True)
        dump(a.out / "reference_tapes.json", references)
    finally:
        if runner is not None:
            runner.close()
        if old_cache:
            root.lib.tn_reuse_destroy(old_cache)
        if root is not None:
            root.close()


if __name__ == "__main__":
    main()
