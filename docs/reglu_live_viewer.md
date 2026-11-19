# ReGLU live: the recurrent ReGLU toy, watched as it runs (2026-11-19)

A local page that runs the whole 5.9M-gate circuit of the recurrent ReGLU toy
([paper](paper/recurrent_reglu.md), [packed format](tfs_packed_reglu_toy.md)) in the browser, one microtick at a time,
and shows what each microtick did. It is a live run, not a replay: the WebAssembly executor of the
[Space](hf_space.md) steps on your command, and every panel is redrawn from the executor's memory after each microtick.

```sh
sh space/reglu_live/build_wasm.sh                         # only after host_live.c / tfs/packed_reglu_fast.c change (committed)
uv run python space/reglu_live/prepare.py --serve         # builds build/reglu_live/site, serves http://127.0.0.1:7862/
uv run python space/reglu_live/check_live.py              # the exactness check (below), ~2 min
```

`prepare.py` needs the provenance build products of [reglu_lens](reglu_lens.md) (the checkpoint and nets of PRs
#377–#381), because it rebuilds the lowering to label gates; the result is cached in `build/reglu_live/`. It serves on
127.0.0.1 only. URL parameters: `?task=siblings,2,3,1,5,6&mode=token&play=1&speed=20`.

## What it shows

- **The model as a diagram**: seven columns, the six microtick phases plus the skill: begin (phase clock,
  controller, clock decision, token memory, context latch, embedding), blocks 1–4 (weights select, norms, qkv, RoPE,
  K/V quant, cache write and read, scores, the region mask, the integer softmax, the 4 heads, mix, O, residual, FFN
  xy, codes, pairs, the triadic cube), the compiled skill (between blocks 2 and 3 in inline delivery, at finish in
  token delivery), finish (final norm, unembed, logits, commit). Every block runs on the *same* gates with its own
  weights selected, so a block column shows what those gates did on the tick that block ran. A box's fill is the
  fraction of its gates whose value changed that tick, colored learned / model / compiled. The current column is
  outlined; columns from an earlier position are dimmed.
- **Activations**, all read from wires: the residual stream after the embedding and after each block (128-cell heat
  strips), the skill's projection, the state `x`, and in the last block the norm codes, q, k, v, the heads' mix
  (4×32), the attention output, `x + attn`, the FFN xy (16), codes (16) and pairs (64), and the cube's output; the 4
  heads' attention over the positions (Q15 integers; exact 0 and exact 1 marked) with the region mask; the top logits
  (exact int64); the skill's valid / sum / delivered / token and its one-hot result; the 14 controller registers; the
  4 K/V cache banks (K and V scales per head and slot, the written slot marked); the token stream in actor regions.
  Hover any cell for its exact value (int64 printed from BigInt).
- **Code paths**: the decision of the current position (prompt token, controller copy, skill token, or the model's
  argmax) and skill firings, then the `tfs/recurrent_actor.py` lines whose gates changed this microtick, by gates
  changed, linked to the source. Click a box or a group to filter to it.
- **Provenance groups**: the 81 source-op groups (77 with gates) with this microtick's evaluated / changed / nonzero
  gates, and a timeline of gates changed per group per microtick for the whole run.
- Controls: load the task (tick 0), step one microtick (`.`), step to the next finish (`,`), play / pause (space)
  at 1–60 microticks/s, run to the end.

## How it is built

| file | role |
|---|---|
| `tfs/packed_reglu_fast.c` | `inc_counters`: optional per-group counters in the incremental executor. With a group id per gate, each step counts per group the gates evaluated, changed, and nonzero after the step (kept incrementally). Off by default, so the native wrapper and the Space are unchanged |
| `space/reglu_live/host_live.c` | the Space's `host.c` plus `h_counters`, `h_nev` / `h_nch` / `h_nnz`, `h_wires` (the wire bank, read-only for the page), `h_recount` (a check) |
| `space/reglu_live/prepare.py` | the provenance pack per mode: the node of every gate as 454 monotone runs (the page expands them into the executor's uint16 group array), the 878 node labels (component, kind, var, op, line), the source lines, and the probe wire ids taken from `lower_reglu.lower(provenance=...)`. The value of each probed op is the one node of its lowering that later ops read. The rebuilt program must hash to the manifest's `program_sha256`. Then the site and the server |
| `space/reglu_live/static/live.js` | `Live`: `Run.run`'s setup and loop body (toy.js, unchanged) one microtick at a time; `frame()` copies state ports, observers, probe wires and counters (int64 as BigInt64Array) |
| `static/worker.js`, `index.html`, `app.js` | the worker (load, SHA-256 check, stepping, frames transferred) and the page. The page only scales values for color, sorts the logits and sums node counts into groups |
| `space/reglu_live/check_live.mjs`, `check_live.py`, `tests/test_reglu_live.py` | the exactness check |

Counting per node costs nothing per gate beyond two increments; the page receives ~2.6k counts per microtick, not 5.9M
values. The values shown come from the observers the program already has (`probabilities`, `mask`, `block_residual`,
`skill`, ...), the state, and 17 probe wire sets. In token mode the skill's projection is dead code and pruned, so it
has no probe.

## Exactness

`check_live.py` runs each conversation on the packed CPU reference (`PackedNetwork`: every gate every microtick)
through `Run`, hashing the whole state and the observers after every microtick. It also runs the page's own `live.js`
on `reglu_live.wasm` under node, once with the counters on and once with them off, both starting from a full
evaluation. In the counted run, `check_live.mjs` asserts at every microtick that the per-node evaluated counts sum to
the executor's count, that the nonzero counts equal a recount over the wire bank, and that the probe wires equal the
observers reading the same tensors (probabilities, block residual, logits at finish).

Result (2026-11-19, M4 Pro, node 26, under load):

| mode | case | microticks | state + observer hashes, every microtick | counters on = off | answer |
|---|---|---|---|---|---|
| inline | delegate 4 + 9, book A | 181 | equal | yes | L11 (expected) |
| inline | siblings 2 + 3, 5 + 6, book B | 331 | equal | yes | L23 L0 (expected) |
| token | delegate 4 + 9, book A | 187 | equal | yes | L11 (expected) |
| token | siblings 2 + 3, 5 + 6, book B | 343 | equal | yes | L23 L0 (expected) |

In headless Chrome the page ran delegate (inline) and siblings (token) to the expected answers. The in-page check
(node counts sum to the evaluated count) held on all 181 and 343 microticks. `tests/test_reglu_live.py` runs the
delegate case in both modes, and `tests/test_packed_reglu*.py` / `test_reglu_space.py` pass with the counters added.

## Limits

- Speed: ~22 ms per microtick unloaded (44 ms on the shared Mac under load), so 60/s is a ceiling, not a promise.
- The code paths link `tfs/recurrent_actor.py` lines (compile_graph). The compiled clock and controller nets' own
  `.tern` lines are in [reglu_gates](reglu_gates.md) and not shown here.
- One conversation at a time; no rewind (step mode plus the timeline instead). Needs the provenance build products to
  prepare, so it is a local tool, not part of the public Space.
