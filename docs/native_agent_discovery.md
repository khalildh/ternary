# Mechanism discovery through native source predicates

This study uses the exported agent **as executable code** to search for behavioral
mechanisms. It instruments all 5,908,241 emitted ReGLU conditional expressions,
then changes their branch choices while the native program performs the numerical
computation. The observation shell records questions, actor conversations, skill
results, answers, stopping and decision logits. It does not implement the agent's
policy, transplant a donor activation, or replay a graph executor.

The earlier [pilot](native_agent_tools.md) tested four chosen components. Here the
initial screen covers every one of the **77 components with emitted statements**,
all six phases, and two task families: **924 component/phase/family units**.
Four additional provenance labels describe views with no emitted predicates.

## Protocol and evidence

[The protocol](results/native_mechanism_discovery/protocol.json) fixes screening
and confirmation cases by deterministic ordering, with disjoint ordered operand
pairs. A screen unit whose donor booleans are identical throughout the clean run
is an exact no-op by induction; 526 such units are recorded without rerunning.
The other 398 units are executed. The screen is broad over code components, but
it is not an exhaustive search over individual statements or their combinations.

The study retains all outcomes, including nulls and checked-arithmetic failures.
Failures are not ranked as mechanisms. Answer changes and aligned answer-logit
margin losses select follow-up leads. Only one lead was localized in this study;
other screen effects remain unlocalized or reproduce previously known paths.

The [previous mechanism report](reglu_discover.md) explicitly listed the book
written into a child question as a behavior whose mechanism had not been traced.
The current lead refines that gap. It does not claim to rediscover actor ownership,
compiled arithmetic, late book encoding, operand aliasing, or the returned-result
relay as new mechanisms.

The investigation has a recorded sequence:

1. Whole-program component/phase screen.
2. [Nine query-time interventions](results/native_mechanism_discovery/lead1_localization.json)
   separate early operand encoding from later book retrieval.
3. [All four head-output closures](results/native_mechanism_discovery/lead1_head_followup.json)
   test a tempting attention-based explanation, including the head expected to matter.
4. [Paired book controls and source-contribution closures](results/native_mechanism_discovery/lead1_routing_followup.json)
   distinguish a direct book read from the current question-start contribution.
5. [Frozen predictions](results/native_mechanism_discovery/confirmation_plan.json)
   are evaluated in both directions on separate operand pairs. No source or timing
   rule is changed after inspecting these confirmation outcomes.

Detailed results are in [the report](results/native_mechanism_discovery/report.md).
[summary.json](results/native_mechanism_discovery/summary.json) includes each
confirmation criterion. [runs.jsonl.gz](results/native_mechanism_discovery/runs.jsonl.gz)
retains every executed intervention, including complete logits, actor transcripts,
source selections and failed runs. Baseline results and trace checksums are in
[baselines.json.gz](results/native_mechanism_discovery/baselines.json.gz).

## What the new code does

- `native_agent_survey.py` instruments shared arithmetic helpers once and the
  remaining explicitly emitted products. Every statement has a verified source
  tag and component label. It packs branch decisions into 761,394 bytes per tick
  and keeps compact aggregate counts. Labels contain no graph edges or weights.
- `native_agent_discovery.py` runs complete conversations, records natural traces,
  screens every live component/phase unit, and supports source-range and timing
  restrictions. Jobs are atomic, resumable and identified by their full definition.
- `native_agent_confirmation.py` selects a semantic query time: the forward
  immediately before a root-written BOOK_A/B inside an ASK question. It excludes
  prompt tokens, forced child copies and BOOK_RAW. A chain's relevant header may
  be in its second question. Nesting can use a different preceding token, so the
  head-contribution hypothesis has a narrower, explicitly stated scope.
- `native_agent_discovery_report.py` checks job completeness, archives all results
  and scores the frozen predictions without choosing a successful subset.

Source provenance attaches semantic names **once during preparation**, after
checking the archive and reconstructed-program identities. The intervention then
closes or replays source conditions. A tag is a generated C assignment identity,
not a numerical value to copy. Source ranges are checkpoint-specific.

Replaying a donor's condition preserves the recipient's arithmetic operands:
`donor_condition ? checked_multiply(l, g) : 0`. A true donor condition can select a
negative recipient `g`, so the intervention can violate normal arithmetic
invariants. Overflow errors are retained as failed experiments. This is a causal
intervention tool, not a semantics-preserving optimization or a proof of a unique
learned algorithm. Closing one final weighted-value assignment removes that
contribution; it does not remove that token's influence on attention normalization.
The exploratory attention-mass deletion also retains the original max score, so
it is not identical to recomputing a fully masked softmax with integer rounding.

## Validation and reuse

Every natural tick is compared against the original, uninstrumented native
library on all raw outputs before narrowing. Self-donor controls check the whole
conversation. Unit tests cover both shared helpers and explicit products,
recipient arithmetic during replay, source windows, overflow behavior, metadata
bounds, cleanup, and semantic confirmation timing.

A cached prefix is reused only before the first scheduled intervention. After an
intervention, another stretch can be skipped only if the **entire recurrent state
is exactly identical** to the clean baseline. Execution resumes before the next
possible intervention. Earlier changed observations are preserved, even when
state later converges. Three changed/control experiments match full fresh runs
on final state, complete records, skill events, all decision logits, outcomes and
changed-branch counts ([validation](results/native_mechanism_discovery/convergence_validation.json)).
This validates the reuse mechanism on those experiments; it is not a formal proof
for all possible extensions of the runner.

Counterfactual branch profiles and raw-output hashes cover **directly executed
ticks only**. They exclude cached intervals and are not full-run hash comparisons.
`executed_tick_ids` and reuse counts make that scope explicit. Baseline hashes
cover complete runs. This study does not use wall-clock timings as a performance
benchmark; experiments shared CPU resources.

## Reproduce

Use the exact full recurrent toy/export and provenance described in
[the native exporter](tfs_reglu_export.md). The model/checkpoint and library hashes
are recorded in the result summary. The analysis driver uses NumPy; numerical
execution remains in the generated native library. Use fresh output directories.

```sh
export TERN_DEVICE=cpu TERN_NO_GPU=1 TERN_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

python -m tfs.native_agent_survey build/exact-inline build/full-code-survey \
  --archive examples/weights/recurrent_reglu/inline.npz \
  --provenance build/code-provenance
# Optional: copy the original objects/ directory for hash-checked build reuse.
python build/full-code-survey/build.py --jobs 4
python -m tfs.native_agent_discovery protocol --root build/code-discovery
python -m tfs.native_agent_discovery screen \
  --exported build/full-code-survey --original build/exact-inline \
  --root build/code-discovery --workers 4
cp docs/results/native_mechanism_discovery/confirmation_plan.json \
  build/code-discovery/confirmation_plan.json
python -m tfs.native_agent_confirmation \
  --exported build/full-code-survey --original build/exact-inline \
  --root build/code-discovery --provenance build/code-provenance --workers 2
python -m pytest -n0 -q tests/test_native_agent_survey.py \
  tests/test_native_agent_code.py tests/test_reglu_export.py \
  tests/test_native_agent_confirmation.py
```

The archived follow-up jobs include their complete conditions and source ranges.
To replay them elsewhere, replace their local trace/output prefixes, prepare the
listed recipient/donor natural traces with `baseline`, and pass the jobs to
`native_agent_discovery jobs --jobs ...`. The two extra discovery controls are
listed in `screen_auxiliary_cases.json`. The report generator expects those
follow-up job files as well as the screen and confirmation jobs, and refuses to
archive an incomplete study.

All conclusions concern **one full d128/L4 trained recurrent toy on CPU**.
Confirmation cases are separate from discovery cases, not a new checkpoint or
an independent population of trained models. These results do not establish
mechanisms of the production M5c model, general agent intelligence, or a formal
certificate for the modified binary.
