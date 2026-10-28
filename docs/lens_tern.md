# The lens's forward in tern

`lens/tern/hybrid_forward.tern` is the integer hybrid's hookable whole-sequence forward written in tern: what
`lens/patching.py` `HybridRef.forward` computes (tern/intref_hybrid.py `Trainer.forward` without the loss, on a batch
of rows), bit for bit, with the same hook sites, edits and recording. It is the analysis engine the interpretability
tools move onto (ablation, patching, steering experiments, unit audits): the numpy reference stays the oracle, and the
tern program runs the same integers 6-10 times faster on a real model.

The reference path is a plain CPU forward: every activation int64, no KV cache, the whole sequence at once. A GPU
path (`device=gpu`, below) runs the trainer's Metal kernels with the same hooks and the same integers. The model code
it reuses is `examples/hybrid_int_model.tern`'s (the config, RoPE / YaRN tables, local windows, the two-level head's
groups, `iln`, the int8 quantization of the attention output); the ops on the residual stream are written again on
int64 rows, because an edit may put any int64 there (the trainer's own ops take int32). The reusable part, with no
model code, is `lens/tern/hooks.tern`: the edits' JSON, applying them to a site, recording sites as `.npy` files. A
forward of another model (the integer transformer) can import it as it is.

## Command line

```sh
TERN_PATH=examples uv run python -m tern lens/tern/hybrid_forward.tern CKPT ids=IDS.npy [edits=EDITS.json] \
    [record=SITE,SITE,...|all] [want=P,P,...] [head=full|none] [start=L x0=X0.npy] out=DIR [times=1] \
    [device=gpu|cpu|auto] [gpu_attn=auto|stored|recompute]
TERN_PATH=examples uv run python -m tern lens/tern/hybrid_forward.tern CKPT serve=FIFO [device=...] [gpu_attn=...]
```

`CKPT` is a checkpoint directory (`RUN/step_NNNNN`, `cfg.npy` in `RUN`). Its imports live in `examples/`, hence
`TERN_PATH` (`lens/tern_forward.py` sets it, and builds the compiled program).

| option | meaning |
|---|---|
| `ids=IDS.npy` | int64 (B, T): B rows of T tokens |
| `out=DIR` | where the outputs go (the directory must exist) |
| `edits=EDITS.json` | edits applied at their hook sites (below) |
| `record=...` | sites written as `DIR/<site>.npy`, int64 (B, T, width); `all`: every site but `L.hidden` (HybridRef's `record=True`), plus any named after it |
| `want=P,...` | the positions whose logits are computed (negative: from the end); default all |
| `head=none` | skip the head (no `logits.npy`) |
| `start=L x0=X0.npy` | begin at layer L from the residual entering it, int64 (B, T, D) (`HybridRef.forward(start=, x0=)`): `embed` is not computed |
| `times=1` | each phase's milliseconds on stdout |
| `serve=FIFO` | stay loaded and serve requests (below) |
| `device=` | `cpu`: the tensor code (the reference); `gpu`: the trainer's GPU kernels (below); `auto` (default): `TERN_DEVICE` when it says `gpu` or `cpu`, else the GPU where Metal is (macOS) |
| `gpu_attn=` | the GPU's attention: `stored` (the B H T T probabilities), `recompute` (by chunks of queries, nothing stored), `auto` (default: stored up to T = 1024) |

Outputs: `DIR/logits.npy`, int64 (B, len(want) or T, V), Q16: the flat head's logits, or a two-level head's log p(v)
(`lens/inspector.py hybrid_head`), the integers `HybridRef.forward` returns; and `DIR/<site>.npy` for each recorded
site, after its edits.

**Serving.** With `serve=FIFO` (a named pipe) the program loads the model once, prints `ready`, then reads requests
from the FIFO: each is the whole text one writer puts there, the options above one per line (`ids=`, `out=`, ...);
it answers `done` on stdout when the request's files are written. `quit` ends it. An error in a request ends the
program with the message on stderr (`TernHybridRef` starts another on the next forward). Loading the 114M model takes
a few seconds, so the lens keeps one server per model.

## The GPU path

With `device=gpu` each request runs the trainer's forward kernels (`examples/hybrid_int_model.tern` `gpu_run`,
`examples/hybrid_int_kernels.tern`: `embed`, `norm_fwd`, the matrix-unit GEMM `immh` through `glin`, `rope_tern_sg`,
`attn_s` / `softmax` / `attn_v`, `quant`, `codes`, the pair code and the cube) layer by layer on a forward-only context
(`HM.forward_only`, one per (B, T), all sharing one set of half copies of the matrices), then the head's two products
on the GPU and a two-level head's log-softmaxes on the host (the CPU path's code). Nothing new runs on the GPU: the
lens's forward is the trainer's, which its own tests hold to `tern/intref_hybrid.py`.

**Hooks.** Between GPU batches, on the host: a site that has edits or is recorded is read back after
`gpu_batch_end` (its int32 buffer; the codes' int8), goes through `hooks.tern` in int64 as on the CPU, and is written
back before the next batch begins. A site with neither costs nothing. The trainer fuses two sites into residual adds
(`L.attn` into `L.mid`, `L.ffn` into `L.resid`); when one of them is hooked, `o`'s product (the cube's) runs without
its residual and the add happens on the host.

**Formats.** With no edits every site fits the GPU's buffers (the residual sites are clamped to ±(2^31 - 1), the
codes to ±CQ). An edit can leave them: a residual site past ±(2^31 - 1), or a code past ±127, or past ±45 for a model
whose cube reads the pair code in one pass (CQ ≤ 45: exact for |c8x c8y| ≤ 2048). Such a request runs on the CPU path
instead, from the start: the program prints a `note:` line and `TernHybridRef.ran_on` is `"cpu"`. The results are the
CPU path's integers either way.

**Verified where.** In the interpreter, gpu kernels run in its simulation, which checks races, divergent barriers and
inexact matrix sums, on any machine. `tests/test_lens_tern_forward.py` runs the GPU path there, on every small
checkpoint (both cube paths: one pass at CQ 45, int8 limbs at CQ 127; local windows, YaRN, quantized queries, D0 < D,
the two-level head; stored and recomputed attention). Each test compares it bit for bit with `HybridRef` and the CPU
path: every site, each op at every kind of site (`L.heads`, `L.attn`, `L.hidden`, `L.ffn`, `L.resid`, ...), `want=`,
`start` / `x0`, and the fallback for edits past the formats. The same tests compiled on Metal (`test_gpu_metal*`)
skip without Metal: they run on the Mac.

**Speed, expected.** Not measured yet: the container this was written in has no GPU. The CPU path's time on the 114M
model is two products at the runtime's x86 int8 speed: the cube's (T x F^2 x D) and the head's (T x V x D, V = 3^11).
On the GPU these are the trainer's matrix-unit GEMMs, the kernels that run its training step, and every layer's work is
a handful of launches in one batch. Each hooked site adds a batch boundary and a host round trip over its (B T, D)
buffer. The head's logits come back as (B T, V) int32 and the two-level head's log-softmax runs on the host. Expect
the GPU path to win most where T or B is large and few sites are hooked.

## Sites

The names, shapes and integer formats of `HybridRef` (all int64 in the residual's Q16 but the codes):

| site | what | width |
|---|---|---|
| `embed` | the embedding (the residual entering layer 0) | D |
| `L.heads` | layer L's attention output O, heads side by side (head h: columns h DH .. (h + 1) DH), before its int8 quantization | D |
| `L.attn` | what the attention adds (`o`'s output) | D |
| `L.mid` | the residual after that add | D |
| `L.hidden` | the codes c8 (x then y, F each; integers in -CQ..CQ) before the pair products | 2F |
| `L.ffn` | what the cube adds | D |
| `L.resid` | the residual after layer L | D |

An edit at a site changes what flows on from it: the next op reads the edited integers as they are (`L.mid` and
`L.resid` feed the next norm and the residual adds; `L.heads` is quantized to int8 for `o`; `L.hidden` makes the pair
code, an int16 product while it fits, else exact in int64).

## Edits

A JSON list, applied in list order at the hook of their site (where `apply_edits` runs in `lens/patching.py`):

```json
[{"site": "3.hidden", "rows": null, "pos": null, "cols": [5, 17], "op": "scale", "alpha": 2.0, "clip": 127},
 {"site": "2.heads", "rows": [0], "pos": [10, 11], "cols": [96, 97, 98], "op": "set", "values": 0},
 {"site": "6.resid", "pos": [40, 41], "op": "add", "values": [[1, 2, 3], [4, 5, 6]], "cols": [0, 1, 2]},
 {"site": "8.resid", "op": "set", "values_file": "/tmp/v.npy"}]
```

- `rows`, `pos`, `cols`: a list of indices (negative ones count from the end; none may repeat) or `null` / absent
  (all). Each list selects along its own axis: the edit is the block `arr[np.ix_(rows, pos, cols)]` of the site's
  (B, T, width) integers.
- `op` `set` (the default): the block := `values`. `add`: the block := clip(block + values, ±(2^31 - 1)) (the
  hybrid's saturation, `clampc`). `scale`: the block := clip(rint(block × alpha), ±clip), `np.rint`'s rounding (half
  to even; the float product in float64 as numpy computes it); `clip` defaults to 2^31 - 1.
- `values`: an integer or nested lists of integers (rank ≤ 3), or `values_file`: an int64 `.npy` of rank 3. Either
  broadcasts to the block's shape (len(rows), len(pos), len(cols)) by numpy's rules.

Bit-exactness with `HybridRef` holds for every edit whose results stay in int64 (as numpy, tern's int64 wraps; an
extreme edit, e.g. a residual set near 2^63, can overflow differently in a shift).

## Python: `TernHybridRef`

`lens/tern_forward.py`: `TernHybridRef(ckpt, compiled=None, persistent=True, device="auto", gpu_attn="auto")` has
`HybridRef`'s interface (`device="auto"`: the GPU when the program runs compiled and Metal is there, else the CPU;
`"gpu"` in the interpreter runs the kernels' simulation, for tiny models; `ran_on` says where the last forward ran):

```python
from lens.tern_forward import TernHybridRef
ref = TernHybridRef("runs/next6-l8-final-full/step_03973")
logits, rec = ref.forward(toks, edits=[...], start=0, x0=None, want=None, record=False, keep=("3.hidden",))
```

It returns `(logits, rec)` as `HybridRef.forward` does (`head=False`: logits `None`). The program runs compiled (built
once per version of its sources into `build/lens_tern/hybrid_forward-<hash>`, shared by worktrees), or in the
interpreter where compiling fails (`compiled=False` asks for it). `persistent=True` keeps one serving process with the
model loaded (`serve=`, a FIFO in a temporary directory; `close()` stops it), `False` runs the command line per
forward. Arrays go through `.npy` files in a temporary directory; values with more than 64 elements go to the program
as `values_file`.

**Edits.** Declarative dicts as above (`values` may be numpy arrays). A dict in `lens/patching.py`'s tuple form,
`{key: [(row, pos, cols, values)]}`, is converted by `from_patching`:

| patching | declarative |
|---|---|
| `key` | `"site": key` |
| row `b` (an int) | `"rows": [b]` |
| `slice(None)` | `null` |
| `slice(a, b)` | the indices it selects |
| an index array | its list |
| `values` (an array) | `"op": "set", "values": values` |
| a callable `f(block)` | none: write it as `add` / `scale` (`lambda v: np.clip(v + w, ...)` is `add`; units.py's `np.clip(np.rint(v * a), -127, 127)` is `scale` with `clip` 127) |

One difference: numpy indexes two index arrays pointwise (`arr[0, [1, 2], [3, 4]]` is two cells), the declarative form
as a block (four cells). patching's own edits use one index array at most (a position list with a column slice, or a
head's columns with all positions), where the two agree. `to_patching(edits, B, T, D, 2F)` goes the other way: the
tuple form of declarative edits (block indices, callables for `add` / `scale`), so `HybridRef` runs the same edits;
the tests use it as the oracle.

## Engines in the tools

The lens's tools get their forward from `lens/patching.py` `reference(backend, engine=None)`, kept on the backend
(one per engine, so a model has one tern server: started on the first forward, reused by every later one, stopped by
`patching.close_references(backend)` or at exit). The engines:

| engine | the integer hybrid | the integer transformer |
|---|---|---|
| `tern` | `TernHybridRef` (compiled; the interpreter where compiling fails) | `TernIntRef` (below, The integer transformer) |
| `numpy` | `HybridRef` | `IntRef` |
| `auto` (the default) | `tern` | `tern` |

The choice, first that is set: the `engine` argument, the backend's `lens_engine` attribute, `LENS_ENGINE=numpy|tern|auto`.
`ref.engine` says which one runs (a model with no tern forward runs numpy's under `tern`: `ref.engine` is `numpy`). `HybridRef` / `IntRef` are unchanged: they are the oracle the tern forwards are tested
against.

Which tool runs where:

| tool | engine | |
|---|---|---|
| patching: `ablate`, `patch_sweep`, `patchscope` (`/api/patch/ablate`, `sweep`, `scope`; the MCP tools) | the default | patching's tuple edits with values arrays: `TernHybridRef` converts them (`from_patching`) |
| steering extraction (`lens/steer.py` `extract`, `extract_last`, `dict_vector`'s calibration norm) | the default | records `L.resid` |
| explanations (`lens/explain.py`: scores, ablations of units, scans, contexts) | the default | the ablations are `set 0` on `L.hidden` columns; `unit_edges` reads the int model's weights off the numpy reference |
| `scripts/research_agentic/units.py` (`--engine`) | the default | its edits are declarative: units turned up are `scale` on `L.hidden` (clip 127), the steering vector an `add` on `L.resid`; numpy gets them through `to_patching`. With a two-level head, the tern forward runs without its head and the script scores the candidates from the final norm of the recorded last residual |
| weak ablation (`lens/weak.py`, `/api/patch/weak`) | numpy | below |
| unit development across checkpoints (`lens/develop.py`) | numpy | below |
| the inspector's trace (`/api/inspect`), and what reads it: DLA, attribution and neuron graphs, neuron dashboards, the tuned lens's data, sinks, the head survey | the default | `lens/inspector.py` `trace`: one forward recording the record-only sites (below, The trace) |

What stays on numpy, and why:

- **Weak ablation** (`lens/weak.py`): its hook decides what to zero from the activations a layer receives after the
  ablations upstream, ranked by the codes' strengths `rshr(c8 * ac, 16)`, and `ac` (the codes' scales) is not a site.
  One declarative forward can't express it; staging it layer by layer would need an `L.act` site and a forward per
  layer. `weak.reference` asks for `reference(backend, "numpy")`.
- **`lens/develop.py`**: the same hook (`L.act` with `stop=`), on checkpoints it loads itself.
- A caller passing a callable edit value: `TernHybridRef` refuses it; give the edit declaratively (`add` / `scale`),
  or ask for `reference(backend, "numpy")`.

- The parts of the trace's tools that are not the trace (numerics, the neuron graph's ablations, DLA's heads, ...):
  The trace, below.

`tests/test_lens_engine.py` runs each tool under `LENS_ENGINE=numpy` and `=tern` on the small checkpoints (the three of
`tests/test_hybrid_decode.py`, the featured and two-level ones of `tests/test_lens_tern_forward.py`, a random integer
transformer on `TernIntRef`) and checks the results are equal: ablations (zero, a head's mean, a residual), a sweep of every kind,
Patchscopes, steering vectors (`contrast` at the mean and the last position, `extract`, `extract_last`), explanation
scores with ablations and the scans, weak ablation (numpy under both), and `units.py`'s margins and losses with every
kind of edit, a start mid-way, both heads. It also checks the selection and that one server serves every forward.

On `runs/next6-l8-final-full/step_03973` (x86-64 Linux container, 4 cores shared with another agent, the CPU), the
same calls under both engines, one after the other in one process (the tern server's start, 2.5 s, and numpy's
`HybridRef` load not counted): the results equal, to the last float of the JSON.

| call | numpy | tern | |
|---|---|---|---|
| `ablate(b, ids, "6.ffn")`, 15 tokens (2 forwards) | 11.9 s | 1.1 s | 10.5x |
| `patch_sweep(..., kinds=("resid", "head"))`, 15 tokens (293 patched rows, 25 batched forwards) | 141 s | 27 s | 5.2x |
| steering `contrast` at layer 8, three texts a side (6 forwards) | 38.7 s | 1.0 s | 40x |

## The trace

The inspector's trace (`lens/inspector.py` `trace(backend, ids, engine=None)`: the views of `/api/inspect`, and what
DLA, the attribution and neuron graphs, the neuron dashboards, the tuned lens's data, sinks and the head survey read)
runs on the same engine as `reference` (`trace_engine`: the argument, the backend's `lens_engine`, `LENS_ENGINE`; auto
is tern). Under tern it is one forward of the model's tern server (`trace_ref`), recording the residuals, the codes /
hidden units and three **record-only sites** made for it:

| site | what | shape |
|---|---|---|
| `L.probs` | layer L's attention probabilities, Q15 (`IH.probs` / `R.isoftmax`; 0 off the mask: causal, a local head's window and its sinks) | (B, H, T, T) |
| `L.lens` | the logit lens: the head (`logits.npy`'s integers: the flat logits, a two-level head's log p(v)) on `L.resid` at every position | (B, T, V) |
| `scores` | the head's linear scores (a flat head's logits, a two-level head's s_v = gl_g(v) + l_v: `hybrid_head`'s `scores`), at the `want=` positions (hybrid) | (B, len(want) or T, V) |

They are named in `record=` / `keep=` like the others (`record=all` leaves them out); an edit at one is refused. The
integer transformer's forward has `L.probs` and `L.lens` (its head is flat). From the recordings `trace_ref` builds the
`Trace` as `trace_hybrid` / `trace_int` do, every float by the same expression on the same integers (`x / Q16`, `p /
2^15`, `c8 / CQ`, ...): the two traces are equal in every field, bit for bit, and so is everything computed from them.

The hybrid records these on both paths. On the GPU (`device=gpu`) `L.probs` is read back from the softmax's uint16
buffer between batches: the stored attention's (B H T, T) at once, the recomputed attention's chunk by chunk (each
chunk of query rows after its softmax); the softmax writes only the kept keys, so the rest of the buffer (another
layer's: the forward-only contexts share it) is set to 0 by the layer's mask. `L.lens` runs the GPU head's products on
each layer's residual buffer, with a two-level head's log-softmaxes on the host as for the logits. `gpu_chunk=N`
(`TernHybridRef(gpu_chunk=)`) sets the recomputed attention's chunk of query rows (a multiple of 32; 0: auto).

`TernHybridRef.forward(..., mmap=True)` maps the recordings read-only instead of copying them (the logit lens of a 3^11
vocabulary is 85 MB per layer at 60 tokens); the trace uses it.

Which tools read the trace on the engine, and what is still numpy:

| tool | the trace | still numpy (the tool's own computations, not the trace) |
|---|---|---|
| the inspector (`/api/inspect`, `/api/inspect/pos`, the MCP tools) | the engine's | |
| DLA (`lens/dla.py`) | the engine's (the caller's trace) | the heads' parts (`components`: q, k, v and attention up to the position again, per layer, then `o` split by heads' columns) |
| attribution graphs (`lens/attribution.py` `graph` / `linearize`) | the engine's | the linearization (the attention output again for the integer transformer, the quantized V for the hybrid, the frozen norms) |
| neuron graphs (`lens/neuron_graph.py`) | the engine's (through `linearize`) | the FFN's frozen units (`ffn_int` / `ffn_hybrid`), and `ablate` (its own forward with codes zeroed) |
| neuron dashboards (`lens/neurons.py` `build_site`, `build`) | the engine's (`neurons.trace`) | the units' directions and the codes' scales |
| tuned lens (`lens/tuned_lens.py` `collect`, `annotate`) | the engine's | training the lens (float) |
| sinks (`lens/sinks.py`) | the engine's (the caller's trace) | |
| head survey (`lens/head_survey.py`, `--engine`) | `L.probs` of the engine's forward (`HybridModel` / `IntModel`) | |
| numerics (`lens/numerics.py`) | (none) | all: its forward counts every saturation and quantization of every op, which no site records |

Still on numpy beyond these: `lens/dictionaries.py` `trace` (its own cache of the parameters; the dictionaries, NLA
and transcoder tools trace through it: one line, `inspector.trace`, would move them), and `inspector.trace_hybrid` /
`trace_int` themselves, kept as the oracle.

`tests/test_lens_trace_engine.py`: the Trace under both engines, equal in every field (dtypes and shapes too) and in
every view (`summary`, `attention`, `position`), on the small checkpoints (ternary K / V, KVQ 4, CQ 45 with V 9000;
one token, the whole context), the featured one (KVQ 4, CQ 45, quantized queries, local heads with a sink, YaRN, D0 <
D), the two-level head, output gates with `rope_glob`, and the integer transformer; the GPU path in the interpreter's
simulation on five checkpoints, stored and recomputed attention (by chunks of 32 rows on a context of 70 with local
heads and YaRN); the sites against numpy's integers on a batch of 2 with `want=`, refused edits, unknown sites; the
engine's selection; and each tool above under `LENS_ENGINE=numpy` and `=tern` with numpy's traces made unreachable
under tern: the results equal, to the last float of the JSON.

On `runs/next6-l8-final-full/step_03973` (d768, 12 layers, KVQ 4, CQ 45, quantized queries, local heads, YaRN, a
two-level head over 3^11 tokens; the x86-64 Linux container, 4 cores shared with another agent's compiles and
benchmarks, the CPU), a context of 60 tokens: the two traces are equal in every field, and the DLA of the last
position and its attribution graph (no transcoders) are equal to the last float of the JSON. Wall times in one process
(the tern server's start, 2.3-4.2 s, and `HybridRefBackend`'s load not counted), several runs each, the machine's
load varying between them:

| call | numpy | tern | |
|---|---|---|---|
| `trace(b, ids)` | 49-84 s | 8-14 s (the first after the server starts: 12-23 s) | 4-8x |
| `dla(b, trace(b, ids), 59)` | 49-67 s | 22-28 s | 2-3x |
| `attribution.graph(b, ids, None)` | 42-62 s | 14-32 s | 2-3x |

Where the tern trace's time goes: the forward without the lens 0.5-1 s; the logit lens, a two-level head over 177147
tokens on each of the 11 residuals before the last, 0.45 s each (the product of 60 rows by E and the log-softmaxes),
5-6 s; the 0.9 GB of lens integers read back (mapped, then divided by 2^16 into the Trace's floats) 1-2 s. DLA and the
graph then spend 10-15 s in their own numpy (the heads' parts; the linearization), unchanged.

## Tests and the real model

`tests/test_lens_tern_forward.py` checks `TernHybridRef` against `HybridRef`, bit for bit, on the small checkpoints
of `tests/test_hybrid_decode.py` (`ckpt`: ternary K / V, KVQ 4, CQ 45 with V 9000) and two of its own: one with every
feature at once (KVQ 4, CQ 45, quantized queries, local heads with a sink, YaRN, a base width D0 < D) and a two-level
head (16 groups): the logits and every site with no edits, `want=` subsets, `start` / `x0`, each op at several sites
(a scale on `L.hidden`, an add on `L.resid` that saturates), batches of 2, the command line against the server, bad
requests (an index out of range, an unknown site), a server whose starting thread ended, compiled and interpreted.

Measured on `runs/next6-l8-final-full/step_03973` (d768, 12 layers, KVQ 4, CQ 45, quantized queries, local heads,
YaRN, a two-level head over 3^11 tokens) on an x86-64 Linux container with 4 cores, one row of 60 tokens with four
edits (a scale on `3.hidden`, a head zeroed at `2.heads`, adds on `6.resid` and, saturating, `8.resid`): the logits
(1, 60, 177147) and the recorded sites equal `HybridRef`'s, bit for bit.

Times per forward, after both loaded the model (`TernHybridRef`'s server: 2.5 s to load; `HybridRef`: 15-18 s),
alternating, five rounds; the machine was shared (a load average of 6-7 on its 4 cores), so single runs vary by ±30%:

| | numpy `HybridRef` | tern `TernHybridRef` (compiled) | |
|---|---|---|---|
| logits of all 60 positions (1, 60, 177147) | 11.9 s | 2.0 s | 5.9x |
| logits of the last position (`want=[-1]`) | 11.1 s | 1.2 s | 9x |

Where the time goes (`times=1`): the layers 0.6-0.8 s, of which the cube's product (int16 pair codes by C, 60 x 6400 x 768)
is ~45%; the head 0.6-0.7 s, almost all of it the product of the 60 final-norm rows by E (177147 x 768 int8); writing the
85 MB of logits 30 ms. Those two products run at the runtime's int8 speed on x86-64 (the NEON kernels through SIMDe,
built for SSE4.1); on Apple Silicon they are SDOT. What made the rest small: the head transposed (`E` read once per
forward, not once per row), the attention on the levels (`q . k^` of quantized queries as an int8 product), the levels
counted by comparisons rather than a division per element, and threads only for kernels of at least 1 ms
(`TERN_PAR_MIN`, which `TernHybridRef` sets: most tensors here are (T, D), and waking threads for them cost a quarter
of the time on the loaded machine).

## The integer transformer

`lens/tern/int_forward.tern` is the same hookable forward for the integer transformer: what `lens/patching.py`
`IntRef.forward` computes (tern/intref.py `forward_seq` on a batch of rows), bit for bit, with `IntRef`'s sites, the
edits and recording of `lens/tern/hooks.tern`, and the command line, server and options above (`ids=`, `out=`,
`edits=`, `record=`, `want=`, `head=none`, `start=` / `x0=`, `times=1`, `serve=`):

```sh
TERN_PATH=examples uv run python -m tern lens/tern/int_forward.tern MODEL.npz ids=IDS.npy [edits=...] ... out=DIR
TERN_PATH=examples uv run python -m tern lens/tern/int_forward.tern MODEL.npz serve=FIFO
```

`MODEL.npz` is the uncompressed `.npz` of tern/intref.py `quantize_model` (what `load_imodel` and the chat's
`RefBackend` read). The forward runs on the CPU (no GPU path); a context may be as long as the RoPE table (1024
positions).

| site | what | width |
|---|---|---|
| `embed` | the embedding (the residual entering layer 0), Q16 | D |
| `L.heads` | the attention output, heads side by side, Q16, before the sub-layer norm and `o_proj` | D |
| `L.attn` | `o_proj`'s output | D |
| `L.mid` | the residual after that add | D |
| `L.hidden` | SiLU(gate) · up, Q16, before the sub-layer norm and `down_proj` (recorded only when named) | F |
| `L.ffn` | `down_proj`'s output | D |
| `L.resid` | the residual after layer L | D |

The one difference in the edits: `op` `add` saturates as the model's own residual add (`R.iadd`) does, to
-2^31 .. 2^31 - 1 (the hybrid's is symmetric). hooks.tern takes the bounds from the forward (`HK.add_range`; the
hybrid keeps its default), and `to_patching(edits, B, T, D, F, add_lo=I32MIN)` gives `IntRef` the same edits.

The ops whose inputs are in the model's own formats are `examples/int_tensor.tern`'s (the trainer's): RoPE on the int16
q / k and the causal attention (`IT.rope`, `IT.attend`, the RoPE rows and mask of `IT.ctx_of`). The ones that read a
hook site are written on int64 rows in the program (the norm with its int8 quantization, the BitLinear rescale, the
saturating adds), since an edit may put any int64 there: a residual set past int32 reaches the next norm as it is,
as in `IntRef`.

**Python.** `lens/tern_forward.py` `TernIntRef(model, max_len=None, compiled=None, persistent=True)` has `IntRef`'s
interface (`forward(toks, edits, start, x0, want, record, keep)` → `(logits, rec)`; `kind = "int"`, `n_layers`,
`n_heads`, `dim`, `head_dim`, `vocab`, `max_len`; also `ffn`, and `head=False` as `TernHybridRef`). `model` is a
backend (its `model_path` and `info["max_len"]`, as `patching.reference` builds `IntRef`), a model path, or the model
in memory (an `IntModel` or its dict, written to a temporary `.npz`). It shares `TernHybridRef`'s server, edits and
build (`build/lens_tern/int_forward-<hash>`).

**Tests.** `tests/test_lens_tern_int.py`: `TernIntRef` against `IntRef`, bit for bit, on a 3-layer random model
(`random_float_model` + `quantize_model`), compiled and interpreted: every site with no edits, B = 1 and 2, `want=`
subsets (negative, repeated), `start` / `x0` at each layer, `head=none`, each op at several sites (a head zeroed,
scales of hidden units with a clip and with half-to-even rounding, adds past both int32 bounds, a residual set past
int32, a `values_file`), the constructors (a path, a backend, a model in memory), the command line, a bad request.

**Measured** on a random d256 model (4 layers, 4 heads, F 768, V 32768) on the shared x86-64 Linux container (4 cores,
SSE4.1 through SIMDe), one row of 60 tokens with four edits (a scale on `2.hidden`, a head zeroed at `1.heads`, adds on
`2.resid` and, saturating, `3.resid`): the logits (1, 60, 32768) and all 22 recorded sites equal `IntRef`'s, bit for
bit. `IntRef` is plain vectorized numpy whose products run on float64 BLAS with every core, so the wall-clock gain
depends on how loaded the machine is; the CPU time does not:

| per forward | numpy `IntRef` | tern `TernIntRef` (compiled, one thread) | |
|---|---|---|---|
| wall, all 60 positions' logits, quiet machine (load ~1) | 100-110 ms | 80-145 ms | 0.8-1.4x |
| wall, all 60 positions' logits, loaded (load 3-5) | 270-740 ms | 130-190 ms | 2-4x |
| wall, the last position's (`want=[-1]`), loaded | 270-640 ms | 40-140 ms | 3-14x |
| CPU time, all 60 positions | 1.6 s | 0.16 s | 10x |
| CPU time, the last position | 1.45 s | 0.06 s | 23x |

Where tern's time goes (`times=1`, quiet): the four layers 35-40 ms (per layer: the attention's int16 products ~3 ms,
SwiGLU's two BitLinears ~2.5 ms), the head of 60 rows 35-40 ms (60 x 256 by 32768 x 256 int8), writing 15 MB of logits
~10 ms; loading the model 0.1 s.
