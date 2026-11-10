# CPU toy: isolated self-calls in one flat cache

This experiment runs `ask`-style child conversations inline, with a compiled
controller selecting ownership and a compiled mask applied at every attention
layer. It trains a fresh d128/L4/H4 integer hybrid on CPU, then compares the same
checkpoint with an independent recursive baseline that creates fresh decoders.
It builds on the front net in PR #372; it does not replace the production actor
runtime or the production trained model.

## The two isolation fixes

The parent writes a question using its own context. At `GO`, the controller
allocates a new owner and forces a **copy of the question's token IDs** into the
child region. Each copy runs every transformer layer again, attending only to
that child. Reusing the original question's K/V would leak parent context even
if direct attention to the parent's private tokens were subsequently masked.

The child can have private scratch, nested calls, and intermediate results. It
exports only the tokens between `PUBLISH` and `RET`. Those IDs are **decoded
afresh in the parent**, bracketed by forced `RESULT` / `DONE`. Reusing the child's
answer K/V would leak its private scratch. Both bad implementations are explicit
negative controls, and both are detected on random and trained weights.

RoPE uses region-local positions. Private-prefix and scratch mutations include
length changes; isolation therefore covers positional contamination as well as
token-value changes in the tested executions.

```text
parent: question generation → GO ──────────────────────→ RESULT answer DONE
                              │                              ↑ fresh parent K/V
                              ↓ fresh child K/V              │
child:                  copied question → scratch → PUBLISH answer RET
```

## What executes where

`examples/wire/region_net.tern` exports a recurrent ReGLU control circuit. Its
ternary coefficients determine request/quote state, fresh owner IDs, the depth-2
limit, saved parent owners, question/result copy cursors, returns, halting, and
registry provenance. `examples/wire/region_mask.tern` exports the pairwise
permission `(query_owner == key_owner) AND (key_position <= query_position)`.
Its unequal-owner equality-gate lemma is included in the source. This is not an
end-to-end formal proof of the runner.

`tfs/region.py` evaluates those exported integer weights. The clock carries a
fixed bank of numeric registers, performs a generic readout/memory mux, and
appends tokens to **one** `intref_hybrid_decode.Decoder` and its flat K/V cache.
There is no recursive call dispatch or host actor table in this execution path.
Registers are recurrent state, not a stateless inference from the entire token
stream on each tick. Replay starts from zero registers and reconstructs them,
ownership, local positions, forced copies, and logits from the recorded stream.

The decoder's optional `attention_view` hook supplies logical positions and
visibility before layer 1 and enforces that mask at **every** layer. Unsupported
multi-row, bidirectional, sparse, or windowed modes fail closed. The default
decoder path is unchanged. `attention_observer` records actual integer attention
probabilities for the tests.

The existing front net registers forced result spans in the current region's
isolated view. The controller neutralizes untrusted delimiter features for the
registry while retaining the original token IDs as model-visible data. Quoted
and copied `ASK`, `RET`, `RESULT`, and `DONE` tokens cannot dispatch calls or
forge registry entries. This prototype audits registry outputs; it does not
add a trained `bind` skill or wire registry lookups into learned routing.

## Training and measured results

Measured on 2026-11-09, using CPU only and two native trainer threads:

- Fresh integer hybrid: d128, 4 layers, 4 heads, F8, vocabulary 39.
- 125 unique training conversations; 93 validation conversations. Each padded
  row occupies 33 stored positions for a 32-position next-token window. Actual
  conversations are at most 31 tokens. `source_starts=1` samples only complete
  individual conversations, never arbitrary packed 8k windows.
- 1,500,160 input positions in 2,930 updates, batch 16; these counts **include
  padding**. Approximately 323 seconds, 4,651 input positions/second.
- Training uses each region's logical conversation, with forced public replies
  masked from loss. It does not backpropagate through the controller. Bit-exact
  tests establish that these logical views match the inline execution.
- Final checkpoint: `build/region_toy/trained/step_02930`. Aligned validation CE:
  **0.0047499185**, 646 supervised targets. The native trainer's random-window
  validation was 1.617825; that sampler can start inside padded conversations,
  so it measures a different conditioning setup. Both are retained in evidence.

The world and top-level split are reused from `tfs.ask_sft`: facts are trained,
and multihop top-level compositions are held out. Some child questions overlap
training. The compact token grammar differs from the historical English-token
ask checkpoint, so the old 85.8% result is not used as a matched baseline.

| Task | Region toy | Same checkpoint, recursive baseline |
|---|---:|---:|
| One-hop facts (seen facts) | 20/20 | 20/20 |
| Held-out two-hop compositions | 6/6 | 6/6 |
| Held-out three-hop compositions | 5/6 | 5/6 |
| Four-hop depth-limit refusals | 6/6 | 6/6 |

All **38 complete token streams match** between the region runner and the
independent recursive baseline. The one failed three-hop question was
`food(pet(friend(dad)))`: nested calls correctly returned `pizza`, but the parent
wrote `PUBLISH RET`, omitting the answer. It is a learned publication error in
both runners. Four-hop refusal scores are not four-hop reasoning accuracy.

Measured decode time for these 38 cases was **5.12 seconds** for the region toy
versus **3.67 seconds** for the recursive baseline. This Python/NumPy reference
prototype is about 1.40× slower; no speedup is claimed.

The trained-checkpoint structural checks establish:

- Parent secret/prefix-length changes leave child logits and every layer's
  child K/V exactly equal. Child scratch/length changes leave the parent result
  logits and every layer's parent K/V exactly equal.
- Both deliberately leaky cache-reuse controls produce different logits.
- Nested/sibling ownership, quoted controls, empty requests, and depth rejection
  behave as specified. Siblings receive distinct owners.
- The 73-token structural trace replays identically, and every position's logits
  match fresh per-region decoders. Full-sequence and incremental cache contents
  match exactly as well.
- Zero forbidden nonzero attention probabilities across 5,220 layer checks in
  the learned episodes, plus 292 in the structural trace.
- The parent front-net registry records its two public results as indices 0, 1;
  copied delimiter payloads do not create extra records.

Native CPU builds of both `.tern` exporters produce byte-identical files to the
interpreted exports. The exported control and mask matrices contain only
nonzero coefficients -1 or +1. This does not mean every learned-model activation,
scale, parameter representation, or optimizer value is a single trit.

## Reproduce

From this checkout, with its usual Python dependencies and native compiler:

```sh
TERN_DEVICE=cpu TERN_NO_GPU=1 TERN_THREADS=2 \
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
python -m tfs.region_toy --out build/region_toy_repro

TERN_DEVICE=cpu TERN_NO_GPU=1 python -m pytest -n0 -q \
  tests/test_tfs_region.py \
  tests/test_hybrid_decode.py::test_reference_decoder_is_the_training_forward \
  tests/test_hybrid_decode.py::test_reference_trit_queries
```

The runner refuses an existing output directory, generates the corpus, exports
the circuits, compiles the native trainer, trains, and evaluates sequentially.
The matched measured run's machine-readable episodes, source/artifact hashes,
training log, and dataset manifest are in `docs/results/region_toy_cpu/`.
Checkpoints and binaries remain local build artifacts; the PR contains the
reproduction code and evidence, not a production model release.

This remains a serial, depth-bounded CPU prototype. It does not demonstrate
parallel actors, Metal execution, physical K/V reclamation, I/O, production-model
integration, or replacement of continuous latent `reason_more` computation.
