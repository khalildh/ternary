# Packed recurrent ReGLU: incremental execution

A faster exact CPU executor for the packed archives of [PR #383](https://github.com/khalildh/ternary/pull/383)
(`examples/weights/recurrent_reglu/`), stacked on the Metal port of
[PR #384](https://github.com/khalildh/ternary/pull/384). The archives, gates, state ABI and the `Run` shell are
unchanged; there is no training and no new weight file.

```python
from tfs.packed_reglu import PackedNetwork
from tfs.packed_reglu_fast import IncrementalPackedNetwork, run_parallel
net = IncrementalPackedNetwork.load('examples/weights/recurrent_reglu/inline.npz')   # a drop-in PackedNetwork
runs = run_parallel(PackedNetwork.load(path), prompts, limit, threads=4)            # many conversations at once
```

## The idea: most gates don't change between microticks

`PackedNetwork.step` (`tfs/packed_reglu_cpu.c`) evaluates all 5.9 million gates on every microtick. Measured on a full
conversation (`chain 2 3 0 4`, 313 microticks), only **28–30% of the gates have an input that changed** since the
previous microtick (35.9% median, 42.1% at most); 20% of the gate values change. The rest compute exactly what they
computed one microtick earlier.

`tfs/packed_reglu_fast.c` keeps the wires between calls. A call writes the inputs that changed, marks the gates that
read them in a bitmap, and scans the bitmap forward. A recomputed gate marks its readers only if its value changed.
The gates are in topological order (a gate reads only wires below its output, and outputs increase), so one forward
scan visits every gate after the gates it reads. A gate that isn't recomputed would have produced the same value
again, because none of its inputs changed.

The overflow semantics are `packed_reglu_cpu.c`'s:
- the same checked int64 arithmetic and the same error codes;
- the same first failing gate, since a gate that isn't recomputed didn't overflow on the same inputs before.

The first call, and the first after an error, evaluate every gate.

**Memory.** The executor builds a reader list per wire. For the inline archive it holds 136 MB: wires 49 MB, readers
62 MB, offsets 24 MB, bitmap 0.7 MB (`IncrementalPackedNetwork.state_bytes`). That is on top of the packed arrays,
which it shares. The packed weights are never expanded.

`run_parallel` runs many conversations on threads, one incremental executor each. The native step releases the GIL,
so the threads run in parallel. Each thread holds its own 136 MB.

This came from the decision diagrams of `sup` (docs/ic.md "Sharing by value"): computing a value once when its
inputs are the same. Here the reuse is across microticks rather than across superposed branches.

## Results

`python -m tfs.packed_reglu_fast_eval --out docs/results/packed_reglu_fast --repeats 2 --threads 4`. The setup:
- the GPU evaluator's seven held-out cases (the last of each family) in both modes, run to the capacity limit, twice;
- packed and incremental alternate order per case;
- each conversation is compared record for record and final state for state (`compare_runs`) against the packed
  executor.

Machine: x86-64 Linux cloud container, 4 CPUs, shared, load about 1.3. One run, so treat it as one measurement.

| Mode, 14 conversations | packed (PR #383) | incremental | speedup | 4 threads, incremental | throughput |
| --- | ---: | ---: | ---: | ---: | ---: |
| inline | 185.9 s | 78.5 s | **2.37×** | 26.9 s | **6.9×** |
| token | 194.5 s | 81.6 s | **2.38×** | 27.7 s | **7.0×** |

- **Exactness:** 28/28 conversations are equal on every backend. Both executors get 12 of 14 right: the six in-range
  cases per repeat, and not the out-of-range one, as on every backend (docs/tfs_packed_reglu_gpu_toy.md).
- **Work per microtick:** the incremental executor evaluates 28.4% (inline) and 28.5% (token) of the gates.
- **Threads:** 4 threads give 2.9× over one incremental thread, not 4×. The Python `Run` shell between microticks
  holds the GIL.
- **Machine:** the packed baseline here is about 2× slower than on the M4 Pro of PR #384 (93.5 s inline there). The
  ratios, not the seconds, are the result. They haven't been measured on the Mac.

Raw rows: `docs/results/packed_reglu_fast/pairs.jsonl`; summary: `report.json`.

## What didn't help on the CPU: lanes

Several conversations per pass (dense lanes, the other idea from `sup`) was tried and dropped. The kernel:
- stored the wires wire-major, 8 lanes per wire;
- read each edge's index and sign once for all lanes;
- used branchless checked sums, which vectorize.

Per conversation-tick, at 7 lanes:
- 48–51 ms against 47 ms for one conversation in `packed_reglu_cpu.c`, on states after 60 microticks;
- worse at 1–4 lanes.

The 8-lane wire array is 390 MB against 49 MB, so the gathers lose the cache locality one conversation has. With 2.6
edges per gate, per-gate work doesn't amortize. Lanes may still pay on the GPU: there the 12,414 dependency levels,
not memory, limit PR #384. Each level with B lanes has B times the work per barrier. That needs a Metal kernel and
the Mac to measure.

## Not done

- **The Metal executor isn't incremental.** Its cost is the synchronization of 12,414 levels per microtick, not the
  gate count. Skipping 70% of the gates would help it only if the levels with no dirty gate were skipped too. That
  would need a per-level dirty count on the GPU.
- **The incremental executor runs one thread per conversation.** One conversation's levels aren't split across
  threads.
