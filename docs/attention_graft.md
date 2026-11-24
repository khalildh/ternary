# Compiled attention inside the actual next6 forward

This experiment inserts a dedicated exact read layer between blocks6 and7 of
the actual next6-l8 transformer on Metal. The read result changes the residual
consumed by the remaining six blocks. It is not a final-logit-only intervention.
It is also not all22 existing skills grafted into the transformer's original
heads, nor learned actor routing.

The experiment ran21 memory cases across six conditions on next6-l8
`step_03973`, D768,12 layers, V178605. Exact reads and causal downstream effects
passed. The untrained value bridge did **not** solve the answer task.

## Architecture

`hybrid_int_decode.mv_layers(d,lo,hi)` exposes the existing matrix-vector blocks
without changing their kernels or order. Ordinary decoding still calls the same
embedding, all blocks, final norm and head. `attention_graft.step` runs blocks0..5,
the new dedicated layer, then blocks6..11. The underlying twelve transformer
blocks and their learned weight shapes are unchanged.

The expanded forward carries five reserved int64 registers: phase, initial
address, previous next-address, previous value, enabled. These exact channels do
not enter the model's RMSNorm, quantized QKV projections or residual mixing.
`attention_route_export.tern` compiles the routing rule to sparse trit ReGLUs:
choose the initial address on phase0 and the previously retrieved next-address
thereafter, check bounds, and produce a signed binary query. Each four-hop read
depends on the prior head result. There is no Python semantic router at runtime.

The dedicated head attends over32 actor/mailbox-like memory rows. Keys are exact
six-channel signed address codes, values are `(next_address,value_token_id)`.
The dot score is scaled by64 in Q16. The matching address has a128-unit gap from
the closest other address, beyond the native integer exponential's underflow.
Q30 weights therefore have exactly one nonzero entry. Weighted aggregation,
including its denominator, copies both integer values exactly. Memory contents
are runtime data; routing coefficients are serialized compiled weights.

After four reads, the model's own integer embedding operator maps the retrieved
token to a D768 Q16 vector. The fixed bridge adds it to the block6 residual with
Q16 alpha=65536 and int32 saturation. Block7 then applies its ordinary RMSNorm,
absmax int8 quantization, QKV, attention and FFN. Traces record the added residual,
block7 QKV and attention output, block7 residual, final residual, packed final
normalized words/scale and sampled token. The compiled exact channels retain
their units; the bridge into the learned stream has no exactness guarantee.

## Cases and controls

The frozen procedural test has16 held-out random pointer tables and five causal
controls: original, changed initial address, changed terminal result, changed
intermediate pointer, and changed unread value. Each task follows four links and
returns one of four single-token colors. Initial queries are teacher supplied.
Subsequent routing/read decisions come from compiled weights and attention.
No bridge training or projection calibration used these cases.

Six matched conditions use the same12-token opaque user prefix, memory/query
and one next-token prediction:

| Condition | Retrieval enters model | Final token forced? |
|---|---|---|
| Original | unchanged decoder | no |
| Disabled | experiment wrapper, no read/injection | no |
| Output force | exact read after all twelve blocks | yes |
| Final residual | same fixed bridge after block12 | no |
| Mid residual | bridge after block6, before block7 | no |
| Mid alpha0 | exact in-layer read, zero bridge | no |

All22 native skill components are loaded and bootstrapped on BOS. The supplied
user task is opaque to their parsers, as in native actor v2. None of those TFS
protocols is positively called in this memory experiment; the dedicated head is
the component under test.

## Actual Metal result

| Condition | Held-out exact next-token answers | Warm median end-to-end |
|---|---:|---:|
| Original |0/16|111.86ms|
| Disabled |0/16|111.82ms|
| Output force |16/16|113.11ms|
| Final residual |0/16|112.66ms|
| Mid residual |0/16|112.33ms|
| Mid alpha0 |0/16|112.77ms|

All four reads were exact in every active condition:84 reads per condition
across21 cases,64 of them from the held-out set. There were no saved-model-step
savings: each condition encoded the same12 model tokens. Medians describe this
fixed-order, device-synchronized run; there is no speedup claim. Total process
wall time21.905s, peak resident2,192,097,280 bytes, peak footprint2,769,669,888 bytes.

Mid-layer retrieval changed540..564/768 residual channels before block7,
2283..2292/2304 block7 QKV channels,761..768/768 block7 attention-output channels,
and767..768/768 final residual channels. It changed190..192/192 packed normalized
head words. Changing the initial query, intermediate pointer or terminal result
changed downstream activations; changing an unread value had no effect. Disabled
and alpha0 matched original decoding bit for bit in final residual, normalized
words/scale and greedy token. A separately compiled, unmodified pre-refactor
decoder produced the same baseline integers.

Every unforced condition still chose token400, ` The`. The0/16 score is a strict
single-next-token color score, not multi-token natural-language answer scoring.
The forced-output baseline is exact by construction; it does not demonstrate
learned task decisions. The experiment establishes a causal in-forward attention
connection. It does not establish improved task performance, learned query
selection, or useful integration of all22 skills into internal transformer heads.

## Reproduction

Use the isolated attention-graft branch; large files remain under shared,
gitignored `build/attention_graft/`. The default checkpoint/artifact paths are the
prepared full next6 model and `skills_native_next6/all_artifacts`.

```sh
uv run python -m tern.check examples/attention_graft_run.tern
uv run pytest -q -n0 tests/test_attention_graft.py
uv run python -m scripts.attention_graft prepare
uv run python -m scripts.attention_graft baseline --reference ../codex-actor-architecture --out /ABS/BUILD/attention_graft/pre_refactor
uv run python -m scripts.attention_graft run
uv run python -m scripts.attention_graft report
```

`--reference` points at a separate checkout of pre-refactor commit5dafc19; it is
read-only. Create such a checkout if the actor worktree is unavailable. The
baseline compiles against that checkout's original decoder. Run GPU commands
sequentially, with no overlapping model/training job. Each native process is
bounded to120s. Override checkpoint, skills, cases and output directories with
`--step`, `--skills`, `--cases`, `--out`.

`results/` contains raw Metal logs, `execution.json`, `report.json` and the
attention/address/value/in-layer/downstream-attention/QKV/final-normalization
arrays. `cases/cases.json` records seed, exact expected paths and answers. Native
source/cfg hashes and the router hash accompany future execution reports. The
original pre-refactor baseline and first five-case smoke have separate directories.

## Calibration staged, not trained

```sh
uv run python -m scripts.attention_graft stage-calibration --out /ABS/BUILD/attention_graft/calibration_staged
```

A separate seed stages64 train and32 validation tables. A possible next experiment
learns a768x4 bridge (3072 trits plus fixed scales), keeping the model, exact router,
memory and skill circuits frozen. Initial query selection would still be teacher
supplied. This needs a native frozen-suffix backward/adapter path; no such trainer
was run here. It would retain the full model and six-block activation/backward
buffers. Begin with a bounded pilot and measure memory/time before authorizing a
long run. The saved held-out cases must remain outside calibration.
