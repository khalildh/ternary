# Native book/context interaction and rescue experiments

This study follows the two source contributions identified by the
[native discovery screen](native_agent_discovery.md): head 0's weighted value at
the original BOOK token and head 3's weighted value at the current question-start
BOS. It distinguishes the first shared arithmetic operation from the operations
that explain the final book-choice score and generated child question.

The experiment runs the **full recurrent d128/L4 toy on CPU**, through the exported
native C program. It does not train or change the checkpoint. All value interventions
are transient experiments. This is not a production-model result.

The [result report](results/native_interaction_rescue/report.md) contains the
findings and exceptions. The [machine-readable summary](results/native_interaction_rescue/summary.json)
and compressed raw outcomes retain every intervention, including numerical-domain
violations, behavioral changes and nulls.

## Fixed protocol

The [initial protocol](results/native_interaction_rescue/protocol.json) was committed
before any new intervention outcomes. Four diagnostic cases include the original
book twins and both previous exception contexts. Six fresh requests use separate
operand pairs, paired across books, in delegation, chains and siblings. Fresh means
separate from the mechanism-discovery cases; no claim is made that they were held
out from the model's training data.

A semantic selector finds the first root-written BOOK_A/B within an ASK question,
excluding the prompt, forced copies, and BOOK_RAW. The intervened forward is the
immediately preceding BOS at block 1. In a chain this is the second child question.
All source changes occur at that one microtick; the full conversation continues.

Four conditions use the same request and prefix:

- **N:** both contributions intact.
- **B0:** remove the head-0 BOOK value contribution.
- **C0:** remove the head-3 current-BOS value contribution.
- **BC0:** remove both.

For a measured tensor or the book score margin `M = logit(BOOK_B) - logit(BOOK_A)`,
the factorial interaction is `I = N - B0 - C0 + BC0`. A nonzero value establishes
non-additivity for that intervention and measurement; it does not identify a
unique mediator or imply that the output token is a book. Actual emitted tokens,
questions, numerical arguments, skill events, actor behavior and stopping are
reported alongside scores. Prefix alignment is checked before comparing logits.

Native captures include the two contributions' probabilities, value scales and
32-dimensional value vectors; attended outputs; shared quantizer maximum, codes
and scale; output projection; residual sum; feed-forward normalization, inputs and
codes; and block output. Fixed model parameters are identified by the pinned
archive and generated source hashes. The code does not synthesize a donor's
numeric values from a hypothesized semantic feature.

## Separate, joint, rescue and reproduction

The source assignments for B0/C0 are set to zero. For each selected intermediate,
**rescue** restores the same-request natural value while the upstream source
removal remains active. **Reproduction** inserts the source-removal value into the
otherwise natural run. Natural-to-natural replacements are sham controls.

These are explicit **value interventions**, extending the earlier boolean-only
study. Their effects must not be described as transferring only branch decisions.
Replacement happens after the original checked arithmetic completes and before
consumers execute. Even a replacement of zero cannot suppress an overflow that
occurred while calculating the original value.

Full quantizer codes and scale form a bottleneck for these two attention-source
changes. Restoring that entire tuple can recover the full downstream computation;
this is a control for routing and intervention correctness, not by itself an
explanation of a learned semantic feature. A feed-forward normalization restore
is partial: the changed residual vector still reaches the block output through
its parallel path.

The diagnostic budget evaluates candidate rescues and reproduction at shared
maximum, quantizer codes, quantizer scale, complete quantizer, projection,
residual, feed-forward normalization/input/codes, and final block output. It also
extends selected tests to each separate source removal. The recorded
[follow-up](results/native_interaction_rescue/followup_plan.json) and
[frozen confirmation predictions](results/native_interaction_rescue/confirmation_plan.json)
state what was selected and when. All planned cases remain in the denominator.

## Reading the residual/feed-forward cross

Four already-executed trajectories form a second factorial comparison:

| Residual path | Feed-forward path | Run |
|---|---|---|
| Natural | Natural | N |
| Natural | Joint-ablation normalization | Normalization reproduction in N |
| Joint-ablation | Natural normalization | Normalization rescue in BC0 |
| Joint-ablation | Joint-ablation | BC0 |

The complete feed-forward normalization tuple supplies the FFN path, while the
residual bypass retains the other vector. Check their interaction at block-1
output, at the next block's input, and at its input-normalization output before
following it to the final score. The first block's output can be additive even
when later normalization makes the two path contributions interact.

Native probes enrich those existing trajectories only after reproducing their
original raw-output hashes on all four query blocks. The enriched probe also
checks structured, lowered and native output equality. Codes-times-scale vectors
are **derived representations**, not extra native captures; their fixed-point
unit factor is common to all four conditions. Codes and scale are retained
separately in the raw evidence.

This comparison locates a nonlinear combination at an observed operation. It does
not establish that the operation is the sole or necessary mediator of the final
book score. No layer-2-normalizer rescue is claimed in this study.

## Numerical bounds are part of the model contract

The original study's compiled `round32` circuit accepts a bounded 40-bit input. Replacing the
quantizer maximum with a much smaller donor value can send intact inputs outside
that contract. Native and lowered programs can still agree with each other while
differing from the unbounded high-level arithmetic expression. This is not a
learned mechanism.

The default is now 63 bits, with regenerated program hashes and provenance.
All five excluded substitutions were rerun within this wider domain: structured,
ReGLU and native C agree across 1,516 checked ticks, including four natural
controls. Answers remain correct; intervention scores and final states change.
The original invalid records remain archived, and the valid reruns are separate
evidence. See [the widening report](round63_interventions.md) and
[rerun summary](results/round63_interventions/summary.json). Historical 40-bit
artifacts are pinned by `manifest-round40.json`; recorded assignment IDs must
not be applied to the new program without remapping through its provenance.

The diagnostic study retains such runs, records the actual input and bound, and
excludes them from semantic equivalence and mediation claims. Confirmation omits
the demonstrated unsafe scalar reproduction direction and uses baseline-maximum
rescues, with the bound checked again in every run. Other value interventions are
also counterfactual and can be off the normal representation manifold even when
all numerical bounds and three-backend checks pass.

## Implementation and reproduction

- `tfs/native_value_intervention.py` copies a verified capture export and inserts
  bounded replacements after selected C assignments. The original library and
  objects remain untouched; fresh copies permit hash-checked object reuse.
- `tfs/native_interaction_setup.py` resolves aliased tensor/tuple boundaries from
  verified compiler provenance and records the actual assignment IDs. It checks
  archive and reconstructed program identity against the sidecar.
- `tfs/native_interaction_study.py` runs full natural baselines and cached-prefix
  counterfactual continuations, recording the complete question/answer trajectory.
  It deliberately disables convergence skipping so measured intermediates cannot
  disappear from a trace. Its raw-output hashes cover directly executed ticks.
- `tfs/native_interaction_validate.py` independently evaluates the structured,
  lowered and native computations at intervention ticks. Invalid bounded-circuit
  inputs are exposed rather than made equivalent by changing the reference.
- `tfs/native_interaction_probe.py` checks the residual/FFN cross across four blocks.
- `tfs/native_interaction_report.py` refuses an incomplete 218-run archive and
  scores all frozen fresh-case predictions.

Use the pinned full export, packed archive and provenance described by
[the exporter](tfs_reglu_export.md) and [viewer](../viewer/README.md). Set all paths
to the corresponding local artifacts. Large native sources, weights and cached
states stay outside Git.

```sh
export TERN_DEVICE=cpu TERN_NO_GPU=1 TERN_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -c "from tfs.reglu_lens import rebuild; b,a,_=rebuild(); b.save('build/interaction-graph'); a.save('build/interaction-arithmetic')"
python -m tfs.native_interaction_setup --root build/interaction \
  --plain "$PLAIN" --archive "$ARCHIVE" \
  --arithmetic build/interaction-arithmetic --provenance "$PROVENANCE"
python build/interaction/native/build.py --jobs 2
python -m tfs.native_interaction_study baselines --root build/interaction \
  --cases cases.json --plain "$PLAIN" --workers 2
python -m tfs.native_interaction_study factorial --root build/interaction \
  --cases cases.json --workers 4
python -m tfs.native_interaction_study rescue --root build/interaction \
  --cases cases.json --candidates qmax,quant,norm --conditions BC --workers 4
python -m tfs.native_interaction_validate --root build/interaction \
  --graph build/interaction-graph --archive "$ARCHIVE" \
  --cases twin_cases.json --out query-validation.json
```

`cases.json` is a JSON list from the committed protocol. For exact full-study
reproduction, the outcome archive contains every complete job definition,
including values and source identities. Recreate its baselines, adjust only the
local trace/output prefixes, and pass the jobs to `native_interaction_study jobs`.
The manifest binds the native library; use the pinned source/archive/compiler
identities, or regenerate matched replacement values after validating another
build. Never reuse recorded values with a different checkpoint.
