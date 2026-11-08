# Native integer execution of compiled skill weights

Status: the generic graph engine and compiled skill arbitration run on Metal,
coupled to the native grouped-head model decoder. Virtual paging, eviction, all
registered component certification, actor composition and policy training remain.

Grouped-head/trit-embedding vocabulary preparation now supports the real checkpoint
shape. New groups keep the old member count, old E/group rows stay exact, and unused
tail IDs are explicit padding. This prepares training/export artifacts; the current
reference merged decoder refuses grouped heads until group-aware composition exists.
Applying a flat E-logit bump to the hierarchical sampler would be incorrect.

`tfs/native.py` serializes existing exported skill graphs into one versioned int64
tensor. Python is offline export glue: it materializes the existing feature callbacks
into tables. `examples/skill_runtime.tern` executes the resulting artifact using Tern
GPU kernels. No Python skill function or MLX operation participates in execution.

The artifact contains constants, token and position feature weights, sparse trit
left/gate forms, head forms, value/output wire maps, and explicit controller input
and output maps. Large coefficients currently present in attention projections are
lifted into constant-cell ReGLUs; graph coefficients remain -1,0,+1. Mutable wire
values and attention caches are separate from the artifact.

Each depth executes attention heads then ReGLUs, matching `tfs/net.py`. Attention
uses the integer exponential, Q15 probabilities, the reference rounding and int32
saturation. Equal scores are averaged through integer softmax; the engine does not
replace attention with argmax. Powers-of-four head widths and their specified query
scales allow the score's scale factors to cancel exactly, avoiding an oversized
temporary while preserving the reference score.

The first native test uses the actual exported calculator circuit on
`99999999 * 99999999`, including its forced decimal answer. Every original wire at
every token is compared with the NumPy circuit reference. A separate tie test
distinguishes integer softmax from an argmax shortcut. These verify graph execution;
they establish graph execution, separately from policy training. The coupled test
`test_native_model_and_compiled_skill_readout` also executes the actual GPU model
decoder, device token feedback, compiled priority/masks, and grouped readout, and
compares samples with an independent CPU decoder and joint probability calculation.

```sh
uv run pytest -q -n0 tests/test_tfs_native.py
uv run python -m tfs.native RUN/step_N build/native_skills --capacity 1024
uv run python -m tern.compiler examples/skill_run.tern -o build/skill_run
TERN_DEVICE=gpu TERN_GPU_LOG=1 build/skill_run graph.npy tokens.npy output.npy
```

`skill_run` optionally accepts a fourth input matrix for explicitly mapped input
wires. The actor controller can use the same artifact representation, with no token
feature table. Actor state feedback and decoder dispatch must stay on device when
that integration lands; the standalone driver currently supplies each input row.

The engine retains current wire values and head K/V caches, not every wire's full
history. Debug exports can expose all original wires through the output map.
The first implementation favors exactness over optimized launch counts.

## Decoder composition and forcing semantics

Exporting the complete checkpoint toolset also writes `composition.npy` and
`components.txt`. Component output maps are concatenated in that exact order into
the composition graph. Priority gating, binary code decoding and token permission
calculation are trit ReGLUs. Component feature tables take token IDs through an
explicit GPU input, so sampled tokens need no host decoding.

`Dec.skill_sample(decoder, control)` consumes GPU control wires
`[force, token, deny0, ...]`. If force is positive, it selects that token directly.
Otherwise it picks the exact highest joint-Q30 probability among permitted tokens,
with lower token ID breaking ties. Padding is removed before within-group softmax;
dynamic skill denial filters candidates after the original hierarchical joint
probabilities are calculated. It does not change group normalization or apply a
flat logit bump. This path currently supports greedy sampling only.

```sh
uv run python -m tern.compiler examples/skill_model_run.tern -o build/skill_model_run
TERN_DEVICE=gpu TERN_GPU_LOG=1 build/skill_model_run STEP ARTIFACTS fs,calc tokens.npy out.npy 11
```

The prefix is teacher-forced. Once exhausted, the next decoder and skill input is
the previous GPU sample; the output records `[sample, force, forcedID]` per position.
Append `check` after the position count to compare with CPU grouped readout on a
small fixture. The driver's model initialization loads checkpoint query levels,
RoPE/YaRN and window metadata.

A local real-checkpoint smoke used `runs/next6-l8/step_03973`, prepared with fs/calc:
D768, 12 layers, V177876/NG244, trit E. Eleven native Metal positions completed in
5.01s, including a supplied `12+34` call and device-autoregressive `4,6,DONE`.
The full base transformer executed at every position. The report and kernel log
are under gitignored `build/skills_native_next6/coupled_probe/`. This demonstrates
real model/skill execution; the call was supplied, and the policy has not yet been
trained to choose skill or actor actions.

## Actor payload isolation

`S.new_context(template)` shares the immutable artifact and allocates private
wires, caches, output and logical clock. `S.step_enabled(context, inputs, enabled)`
takes its enable bit from a device tensor. Disabled opaque actor/task/mail payloads
produce zero tool output and change neither wires nor attention history nor the
tool's logical clock. The base model still consumes the original token. This
preserves an incomplete native tool parse across an opaque actor frame. Tool
contexts need their own initial BOS, just as ordinary standalone transcripts do.

Actor parsing must reciprocally ignore skill-forced output as actor control:
file contents may contain literal actor protocol tokens. That force bit must be
transported from compiled composition to actor circuit input on GPU. A model-written
native filesystem content field remains enabled for the filesystem itself.

After actor vocabulary growth, call `tfs.checkpoint.rebuild_tool_vocabulary(step)`
to re-export existing skill blocks at final cfg.V before native serialization.
This regenerates code width, feature rows, classes and padding metadata while
preserving every tool token ID and configuration.

## Combined checkpoint preparation

`python -m tfs.prepare_native BASE_STEP OUT_STEP` reserves all 16 root blocks
(22 registered components) and native actor v2 in one vocabulary growth. Nets
are exported at final group-padded V; actor descriptors and untrained status are
recorded. DNS qualified marker names (`<|d_go|>`, etc.) avoid the legacy DNS/VM
`<|go|>` naming collision. Existing DNS checkpoints retain their old token names.
Tokenizer collisions are checked before copying checkpoint weights.

`data.validate_dataset` checks uint32 storage for the real vocabulary, ID bounds,
padding exclusion, binary masks and matching lengths, supervised targets, and
exact document leakage across splits. It writes SHA256 token/mask/tokenizer hashes
and explicit provenance to `manifest.json`.

## Source isolation between skills

A token forced from one tool's literal result must not enter unrelated parsers.
For example, copying a filesystem value ending in a literal calculator call must
not execute that call after `fs_done`. Priority alone leaves parser history behind.

The composition graph now appends one `next_tool_enable` wire per component after
`[force,token,deny[V]]`. Compiled ReGLUs produce these from the winning source.
The source's own components continue; declared protocol readers (including the
DNS/fetch pipeline and quote-aware echo/find readers) continue; unrelated histories
are clock-gated. With no forcing source, every component sees model-written tokens.
`skill_session.tern` consumes those permission wires and actor outer-enable on GPU,
with private per-tool logical clocks. `new_context` shares immutable artifact buffers.
This is explicitly versioned `source-isolated-v1` native composition semantics.

`tfs.native_dataset` generates offline traces using the complete priority-ordered
specifications and this source-isolation contract. It does not concatenate forced
responses generated under incompatible individual toolsets. Families are balanced
by task tokens, masks exclude every forced token, and exact duplicate documents are
removed across train/valid. Matching-tokenizer language replay records source spans.
Native actor v2 coordination data is a separate versioned source; compiled TFS
ask/msg examples retain their distinct native skill protocols. Default external
fixture capabilities fail explicitly; positive live transport and GPU tape parity
must be certified separately.

## Native virtual K/V pages

`export_virtual_projector` produces another trit ReGLU artifact for a net's
virtual readers. Token pages take `[token,virtual_position]`; byte tapes take
`[unused_token,virtual_position,window_values...]`. Token features are immutable
weights and positional features use serialized integer base32 descriptors.
The projector outputs each reader's exact K/V cells, without a Python callback.

Export a main graph with `virtual_capacity=N`. `S.page_commit(engine,desc,projected)`
copies projected device values into private virtual cache slots;
`desc=[head,slot,key_offset,value_offset,clear]` may be circuit-generated.
Attention includes real causal rows plus the live virtual rows, using the same
integer softmax. Slots are bounded and contiguous; replacing a page begins at 0.
New actor contexts have independent page counts and cache contents.

A native Metal mounted-filesystem fixture compares every original wire and
projected K/V with the independent reference (2.65s). This establishes token-page
projection and attention; byte-tape fixture coverage, circuit-selected page loads,
physical capability bridges, ports and eviction still require their integration.

The full all 22 model smoke also passed at D768/12layers/V178605 in 11.449 s. Its
11-position calculator call exercised the full base transformer and all 22 graphs,
with compiled source routing. Individual positive paths remain separate checks.

## Corpus and training metadata

The local generated corpus `build/skills_native_next6/dataset_all_v2` validated:
10,000,706 task tokens plus 1,000,298 matching-tokenizer replay tokens in train,
157,904 tokens in valid, uint32/V178605, 4,637,615 supervised train targets, zero
padding/out-of-range IDs, and zero repeated/cross-split duplicate documents.
`manifest.json` hashes tokens, masks, tokenizer and generation provenance.
External fixtures in this initial corpus cover explicit failure paths; actor-native
v2 data is a separate source with its own graph/backend identity.

The native trainer can mix these sources with `sources=TASK_DIR:80,ACTOR_DIR:20`
and report each source via `val_sources=1`. Policy training remains an outstanding
milestone; dataset generation and supplied-action GPU execution do not establish it.

Trainer saves now propagate padding and tool/actor schemas. `native_bundle.json`
explicitly references the immutable exported skill-weight source; `Toolset.load`
follows and validates those references and rejects cycles/schema mismatches.
This avoids copying circuit bundles at every policy checkpoint. Referenced sources
must remain available for offline re-export; serialized native runtime artifacts
remain independently loadable. A focused CPU train/save/reload check exercises
actual optimizer execution and grouped/trit metadata preservation.

A positive HTTP byte-tape fixture now also passes native Metal parity: compiled
window inputs produce exact virtual K/V, and the HTTP request/header/body parser
matches every reference wire at every token. Both token-page and HTTP tape tests
passed in 13.48 s. The response is a recorded fixture, with a fixed activation
position; circuit-selected page loading and a real capability bridge remain.

`--virtual-capacity N` exports bounded cache slots and a `KIND_virtual.npy`
projector for each eligible reader. Artifacts using these extensions are version2;
the current runner accepts versions1 and2, and older runners reject version2.

Source routing currently isolates forced results. Model-written literal control
tokens inside another native tool's payload field still need explicit compiled
field-quotation semantics. Actor task/mail opacity is a separate, completed path.
