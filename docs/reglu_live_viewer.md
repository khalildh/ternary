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

## The 3D view (`/3d.html`)

The same run as a 3D model of the architecture, driven by the same worker and frames, with the same controls. Each page
has a link to the other that keeps the URL's task. Built with three.js r171, vendored in `static/vendor/` (MIT,
`three.LICENSE`; `three.module.min.js`, `three.core.min.js`, `OrbitControls.js`).

- **Layout**: x is the token stream (160 positions, colored by actor region and depth, with the region mask above it,
  the current position yellow); the architecture tower is to the left of it. y goes up through the phases: begin (the
  embedding, the 14 controller registers), blocks 1–4, the skill between blocks 2 and 3, finish with the logits
  register as 85 bars (argmax yellow). Each block layer has the residual after the block as a 16×8 grid (the spine),
  the 4 heads' mixed outputs (4 × 32), the FFN xy (16), codes (16) and pairs (64), and a row of its gate groups. To the
  right, at the same height, is that block's K/V bank (8 rows: the 4 heads' K and V scales × 160 slots).
- **Live**:
  - cell colors come from the frame's wire values (diverging, scaled for color per vector);
  - gate-group cubes brighten with the fraction of their gates that changed when that phase last ran
    (learned / model / compiled hues);
  - attention is drawn as arcs from the query position to every key in the actor's region in that block's bank:
    exact 1 yellow, exact 0 faint grey, others blue by weight;
  - the written cache slot flashes yellow;
  - the active phase's layer is outlined yellow;
  - a skill firing lights a beam between blocks 2 and 3, and the one-hot result lights up.
- **Interaction**: orbit, pan and zoom (OrbitControls). Hover a cell for its exact int64 value (printed from BigInt)
  and its provenance: the state port, observer or probe, the source op and its `recurrent_actor.py` line. For a
  gate-group cube, hover shows its counts and source lines. Click to focus on a segment; the buttons focus on a layer.
- **Performance**: one InstancedMesh holds all 7,330 cells. A frame repaints only the segments whose source frame
  changed (`addUpdateRange`): a block layer only on its block's tick, a bank only on its write. One `LineSegments`
  per block holds the arcs. In headless Chrome with software WebGL (SwiftShader), a frame's update took ~1 ms on
  average, and at 20 microticks/s the page kept up (169 ticks in 9 s including the load). The executor (~22–44 ms per
  microtick) is the limit, not the drawing.
- The 3D page changes nothing in the worker, `live.js` or the executor, and it reads the same frames.
  `session.js` (the worker, builder, controls and frame bookkeeping) is shared by both pages. The exactness checks
  below cover both.

## Kept and discarded: every gate runs, selectors decide

The circuit has one transformer block. Its gates run on every microtick, and the phase only selects which layer's
weights (`weights.select`) and which K/V bank (`cache.address`, `cache.write`) the block acts as. The same goes for
the clock, the controller and the skill: everything is computed every tick, and multiplexers decide which results
reach the next state. Both views show this split per provenance group:

- **ran, result kept** (full hue: learned / model / compiled): gates whose value can reach the next state this tick.
  The shade is how many of them changed.
- **ran, discarded by a selector** (hatched in 2D, a translucent outlined ghost on top of the kept part in 3D): the rest.

"show only kept" hides the discarded part. The groups table and hovers give the counts per group: kept, changed and
kept, discarded, changed and discarded, kept including the observers. The 2D boxes and the 3D bars show each phase as
it last ran. The groups table shows this microtick, so on a begin tick most block gates are discarded.

**Definition** (exact, per microtick, from that tick's values; `inc_keep` in `tfs/packed_reglu_fast.c`). A gate
computes v = L · relu(G), with L and G sums of ±1 times its inputs.

- When **L = 0**, the G side is blocked and the L side stays live.
- Otherwise, when **G ≤ 0**, the L side is blocked and the G side stays live.
- Otherwise both sides are live.

A wire is kept for the next state if it is a next-state output, or an input of a kept gate on a live side. "Kept for
the observers" uses the observer outputs too; the main number is state-only. The executor records each gate's two zero
factors when it evaluates the gate (a gate it does not recompute keeps its inputs, so its factors stand). One reverse
sweep over the gates per microtick then marks the kept wires (a gate's readers come after it).

When both factors are zero, blocking either side is sound, and the L side is the one kept live. The lowering puts a
product's first factor on the L side (`flat_reglu.mul`: `gate(a, b) − gate(a, −b)`), and a mux is `enable · (new −
old)`, so L is the enable. Keeping G live instead would mark the data behind every closed mux as kept. Measured: 82 %
of the gates kept on a begin tick with that choice, 12 % with this one.

**Why it is sound** (for perturbations of discarded gates, any size, one or many). Perturb some gates outside the kept
set and take the first kept gate (in gate order) whose value changes. Its changed inputs reach it only through blocked
sides: a changed input on a live side would be a kept wire that changed earlier. A side is blocked only when the other
side's factor is zero, and that other side is live. Its inputs are kept and unchanged, so the factor is still zero and
the gate's value is still 0. So no kept gate changes, and the next state does not either.

This is a local notion: "blocked under this tick's values" by a zero factor. It is not a full counterfactual. Kept may
over-approximate: a kept gate's change can still be cancelled further on.

**Soundness check** (`space/reglu_live/check_kept.py`). Per conversation it samples 24 microticks: the six phases of 4
positions (a prompt token, a copy into the child, the skill's position, a late model token). On each it perturbs 40
discarded and 40 kept gates by +1 and by +2^20 on the patching executor (`tfs/reglu_lens.py`). That executor evaluates
every gate, and the unpatched replay must equal the run's output.

| mode | case | discarded gates perturbed | changed the next state | kept gates perturbed | changed the next state | overflow faults (discarded / kept) |
|---|---|---|---|---|---|---|
| inline | delegate 4 + 9 | 960 | **0** | 960 | 792 | 146 / 108 |
| inline | siblings 2 + 3, 5 + 6 | 960 | **0** | 960 | 783 | 129 / 100 |
| token | delegate 4 + 9 | 960 | **0** | 960 | 792 | 152 / 106 |
| token | siblings 2 + 3, 5 + 6 | 960 | **0** | 960 | 807 | 145 / 102 |

- **Discarded gates:** 3,480 of the 3,840 were kept for neither the state nor the observers, and their perturbations
  left the observers unchanged too.
- **Kept gates:** 3,174 of 3,840 (83 %) changed the next state; the rest are the over-approximation.
- **Overflow faults:** the +2^20 perturbation sometimes overflows the checked int64 arithmetic somewhere downstream,
  kept or not, and the executor faults instead of producing a state. Those are counted apart; the analysis is about
  values reaching the state.
- **Kept fraction:** 12 % of the gates on begin ticks, 44–52 % on block ticks.

`tests/test_reglu_live.py` runs a 72-gate sample. `check_live.py` also checks, at every microtick of the 4
conversations, that the wasm kept counts equal the native executor's (they did).

**Cost.** The sweep touches the inputs of every kept gate: about 10 ms per microtick natively and about as much as a
step in wasm (30 → 60 ms per microtick, under load). The "kept analysis" checkbox turns it off, and the pages then
count every gate as kept (no split). In headless Chrome with it on, under load: about 11 microticks/s (2D) and 14/s
(3D) at the 20/s setting.

**In the 3D view, where to look** (the default camera frames all of these):

- **The gate-group panel on the left:** one row per layer (begin, blocks 1–4, the skill, finish), one column per group of
  gates. The rows form a staircase: each is 2.6 above and 1.6 behind the one before, so they stay apart from the front,
  the side and the top. Columns are at most 1.6 tall (0.62 of the row gap) and 0.7 wide at a 0.92 pitch. A column's height stands for all its gates, since they all ran. The solid lower part (full hue) is the kept
  fraction; the ghost on top (translucent, outlined) is the fraction discarded by a selector.
- **Each row's live label:** "block 3 ▶ this tick: 46 % kept · 54 % ran, discarded" for the layer the shared block
  acts as on this tick, "… · ghost (the gates run as block 3)" for the others.
- **The yellow summary column, the first column of each row:** the share of all gates kept this tick on the active
  layer; a full ghost on the others. The active layer's row is outlined in yellow, like its layer in the tower.
- **The tower:** the layers the shared block is not acting as are drawn as ghosts (translucent cells); the active
  layer is solid and outlined in yellow. State (the token stream, the K/V banks, the registers, the logits) is always
  solid.

"show only kept" removes the ghosts on the columns, and hovers give the counts. Rendering: three instanced meshes (solid,
translucent ghost, wireframe outline) over the same instances and colors; each instance is drawn by one of them.

## How it is built

| file | role |
|---|---|
| `tfs/packed_reglu_fast.c` | `inc_counters`: optional per-group counters in the incremental executor. With a group id per gate, each step counts per group the gates evaluated, changed, and nonzero after the step (kept incrementally). `inc_keep`: the kept analysis (above). Both are off by default, so the native wrapper and the Space are unchanged; `IncrementalPackedNetwork.counters()` / `live()` turn them on natively |
| `space/reglu_live/host_live.c` | the Space's `host.c` plus `h_counters`, `h_nev` / `h_nch` / `h_nnz`, `h_wires` (the wire bank, read-only for the page), `h_recount` (a check) |
| `space/reglu_live/prepare.py` | the provenance pack per mode: the node of every gate as 454 monotone runs (the page expands them into the executor's uint16 group array), the 878 node labels (component, kind, var, op, line), the source lines, and the probe wire ids taken from `lower_reglu.lower(provenance=...)`. The value of each probed op is the one node of its lowering that later ops read. The rebuilt program must hash to the manifest's `program_sha256`. Then the site and the server |
| `space/reglu_live/static/live.js` | `Live`: `Run.run`'s setup and loop body (toy.js, unchanged) one microtick at a time; `frame()` copies state ports, observers, probe wires and counters (int64 as BigInt64Array) |
| `static/worker.js`, `session.js`, `index.html` + `app.js`, `3d.html` + `app3d.js` | the worker (load, SHA-256 check, stepping, frames transferred); the session shared by both pages (builder, controls, per-group sums, the last frame of each phase); the 2D panels and the 3D model. The pages only scale values for color, sort the logits and sum node counts into groups |
| `space/reglu_live/check_live.mjs`, `check_live.py`, `check_kept.py`, `tests/test_reglu_live.py` | the exactness checks, and the kept analysis' soundness check |
| `space/reglu_live/check_page.mjs` | the pages in headless Chrome keep updating: steps microticks with the kept analysis on and off and asserts that the watched 3D segments (stream, residuals, heads, FFN, a cache bank, logits, gate groups; `window.__segments()`) change and that the 2D clock follows, with no page errors. puppeteer-core from `NODE_PATH`; `tests/test_reglu_live.py` runs it when available |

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

Errors while taking in or drawing a frame are not silent: `session.js` `reportError` shows them in the status line (and
the 3D page in a red box), and the 3D page draws each segment under its own guard, so one failing segment leaves the
others updating. (A frame without the kept counts, with the kept analysis off, used to throw in the per-group sums
and freeze both pages; fixed in the PR that added these guards.)

## Limits

- Speed: ~22 ms per microtick unloaded (44 ms on the shared Mac under load), so 60/s is a ceiling, not a promise.
- The code paths link `tfs/recurrent_actor.py` lines (compile_graph). The compiled clock and controller nets' own
  `.tern` lines are in [reglu_gates](reglu_gates.md) and not shown here.
- One conversation at a time; no rewind (step mode plus the timeline instead). Needs the provenance build products to
  prepare, so it is a local tool, not part of the public Space.
