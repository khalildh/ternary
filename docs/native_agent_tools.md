# Agent interpretability through the exported native program

These tools ask questions about **the agent's behavior** by intervening in its
exported C computation. They report answers, actor conversations, delegation
requests, skill delivery, stopping, faults, and the first changed behavioral
decision. The interface does not ask the investigator to select an activation
wire or inspect a graph.

The implementation has three parts:

- [Source instrumentation](../tfs/native_agent_code.py): identify conditional
  expressions in the generated C and give them stable source identities and
  component labels.
- [Standalone branch controls](../tfs/native_agent_runtime.py): record decisions,
  close a selected component's branches, or replay another run's boolean
  decisions. This ships as `code_tools.py` alongside the native library.
- [Agent study](../tfs/native_agent_study.py): run complete conversations with
  those controls and compare their observable behavior. The Python observation
  shell does not implement actor or skill decisions; the native program does.

## Initial agent findings

Evidence and the automatically generated account are in
[the pilot report](results/native_agent_code/report.md), with complete transcripts
and comparisons in [runs.jsonl](results/native_agent_code/runs.jsonl).
Seven natural runs match the original native program on **1,303 ticks and
223,792,856 raw scalar comparisons**. There are 31 counterfactual experiments:
24 component/phase closures and seven single-tick predicate replays.

| Code intervention | Outcome on six recipient cases |
|---|---|
| Close skill-projection predicates after block 2 | All six answers change; all six still halt; skill events and their numerical results stay identical. |
| Close the same predicates at block 1 | All six complete final states are identical to their baselines, despite changed branch decisions. |
| Close the selected feed-forward code predicates at block 2 | All six conversations, answers and skill events are preserved, but all six final internal states change. |
| Close actor-control predicates at begin ticks | All six reach the token budget without halting. The four delegation tasks create no child actors. This is coordination/termination failure, not six completed wrong answers. |

The seven predicate replays borrow block-2 feed-forward decisions from the leaf
`7+4` for the recipient `2+3`, one aligned tick at a time. Each changes 236–552
predicate decisions and the final internal state, but all seven preserve the
recipient's answer and observed behavior. This is a reported null, not evidence
that predicates globally lack influence. Only boolean decisions are transferred;
neither the donor's arithmetic values nor its answer is copied.

The chain case makes the distinction concrete. Both children still receive the
right questions, `2+3` and then `5+4`; the skill still returns `5` and `9`. Closing
the result-projection code changes the last child's encoded answer from `label18`
to `label29`, which the parent faithfully publishes. On this case the code
intervention isolates a failure in producing the answer from the available result
while preserving the observed coordination and arithmetic results. It does not
establish that all raw arithmetic is independent of the skill, or that the same
mechanism generalizes to other problems.

The block-1 control illustrates why branch coverage alone is insufficient: the
modified expressions execute and their predicates change, but that phase does
not use their result in a way that changes the final state. The feed-forward
experiment is a narrower null: preserved behavior coexists with changed internal
state. Neither null establishes global dispensability of a component.

Fifteen unit/exporter tests pass. A natural delegated conversation and its
skill-projection counterfactual also match exactly in isolated 181-tick runs
using only the five-file package, without NumPy, repository imports or the source
archive ([standalone audit](results/native_agent_code/standalone.json)). The
released wrapper adds explicit loading of `program.py` (avoiding a Python import
collision with `program.so`) and optional source-statement selection. Its generated
C is byte-for-byte identical to the pilot build
([artifact identity](results/native_agent_code/c_source_identity.json)).

## Questions the tools can test

1. **Does the agent actually use a skill result?** Disable the code that projects
   the result into the model, while leaving the skill calculation and its output
   record intact. Compare the final answer and the child's subsequent question.
2. **When does that computation matter?** Repeat the intervention at a different
   layer phase. A changed branch count with an identical final state is evidence
   that the altered computation was irrelevant in that execution context.
3. **Which behavior depends on learned versus compiled computation?** Compare
   closing feed-forward code branches with closing actor-control branches, and
   report the resulting transcript, delegation, skill use and stopping behavior.
4. **Can a different execution path change an answer without transferring a
   numerical activation?** Borrow only another prompt's true/false branch
   decisions at one aligned tick. All arithmetic operands still come from the
   recipient. A changed answer is a causal effect of that predicate intervention;
   it is not, by itself, a complete explanation of the agent's algorithm.

## What the intervention changes

A normal emitted expression is equivalent to:

```c
result = g > 0 ? checked_multiply(l, g) : 0;
```

The code tools change its condition:

```c
/* close selected source branches */
result = 0;

/* transplant a boolean decision, keeping recipient arithmetic */
result = donor_condition ? checked_multiply(l, g) : 0;
```

Both affine expressions are still evaluated in their original order, with their
original overflow checks, before choosing the branch. Natural mode preserves the
exporter's exact checked semantics. Interventions intentionally change semantics:
closing a branch can suppress a product overflow, and replaying a true condition
can select a recipient's negative `g`. Such experiments can leave the model's
ordinary operating distribution. Numerical faults are reported, not converted
into successful answers.

The instrumentation rewrites individual C call sites and explicit multiplication
expressions. Small arithmetic helpers gain a source-site argument; the rest of
the generated program is unchanged. The runtime exposes boolean decisions and
counts, not an internal activation array. It executes no packed graph and loads
no original weight archive. An analysis-disabled build remains separate.
Here a branch means a source-level conditional expression; Clang may implement
it with a conditional select rather than a hardware branch instruction.

Source provenance is used **once during preparation**, to attach labels such as
`actor.control`, `skill.projection`, `attn.mask` and `ffn.codes` to C source
locations. The archive identity and reconstructed program digest are checked
against the export and provenance. The new manifest records those identities and
each selected statement's original file, line and hash. This is labeling existing
code, not discovering semantic labels from its behavior. Inference needs none of
the provenance files. Both shared-helper and explicitly emitted arithmetic are
instrumented; selecting an unrecognized or missing statement fails preparation.

## Reproduce

Start with the built [full native export](tfs_reglu_export.md) and
the provenance sidecar described in [ReGLU lens](reglu_lens.md). The preparation
step uses NumPy; the exported branch-control runner uses only the standard
library and its native library. Use fresh output directories.

```sh
export TERN_DEVICE=cpu TERN_NO_GPU=1 TERN_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

python -m tfs.reglu_lens provenance --out build/code-provenance
python -m tfs.native_agent_code build/exact-inline build/code-agent \
  --archive examples/weights/recurrent_reglu/inline.npz \
  --provenance build/code-provenance
python build/code-agent/build.py --jobs 4
python -m pytest -n0 -q tests/test_native_agent_code.py tests/test_reglu_export.py
python -m tfs.native_agent_study \
  --exported build/code-agent --original build/exact-inline \
  --out build/code-agent-results
```

The default component set covers 8,855 branch sites in the full toy. Only four
original C translation units change, plus one new support unit. To avoid
recompiling the other units, copy the original export's `objects/` directory into
the new package before building. The builder checks each cached object's source,
compiler signature and binary hash before reuse. Do not share mutable stamp files
by hard-linking them. The original source package is never modified.

For a custom experiment, use `run_case` and `compare`:

```python
from tfs.native_agent_study import run_case, compare

case = ('chain', 2, 3, 0, 4)
clean, _ = run_case('build/code-agent', case)
changed, _ = run_case('build/code-agent', case, experiment={
    'mode': 'close', 'component': 'skill.projection', 'phase': 2,
})
print(compare(clean, changed))
print(changed['actors'])
```

Phases are 0 (begin), 1–4 (transformer blocks), and 5 (finish). The inline addition
result enters after block 2. `tick` can additionally restrict an intervention to
one microtick. Boolean replay checks the recipient and donor's phase, token
position and actor context at that tick; an alignment failure aborts the
experiment rather than silently replaying an unrelated decision. The pilot
replays one tick per experiment, so later behavioral divergence cannot misalign
further interventions.

An optional `sites` list restricts a component intervention to particular source
statements. These IDs index the manifest's C file/line/hash catalog; they are not
activation addresses. This supports bisecting a behavioral effect down to code
locations while retaining the same agent-level outcome measures.

For independent distribution, include `program.py`, `program.so`, `manifest.json`,
`build.json`, and `code_tools.py`. `CodeProgram.configure(...)`, `step(...)`,
`decisions`, and `profile()` work without the repository, NumPy or source archive.
As with the original export, the native library is platform-specific. Each
`CodeProgram` instance is used by one caller at a time; native experiment context
is thread-local and cleared even when arithmetic fails.

## Pilot protocol and limits

The pilot uses six fixed recipient cases: two leaf tasks with different codebooks,
delegation, nesting, a two-step chain, and siblings. Each natural run is compared
against the original native export at every tick, on all raw state and observer
outputs before narrowing. It then closes skill projection at block 2, closes it
at block 1 as a negative control, closes feed-forward code branches at block 2,
and closes actor control at begin ticks. Finally it records a second leaf prompt
and individually replays each block-2 tick where its feed-forward predicates
differ from the first leaf's, provided execution contexts align.

The study records every run, including failed or unchanged interventions. Source
branch counts measure execution, not necessity: the flat program computes many
expressions whose results a given phase does not use. The agent's observable
response to intervention is the evidence of a causal effect. An unchanged answer
does not mean the internal computation was unchanged; the report separately
checks final state and observable behavior.

The generated `report.md` translates these comparisons into bounded agent-level
findings and points to the first changed token/control decision. `runs.jsonl`
retains the complete actor transcripts and skill events so those conclusions can
be checked. `summary.json` records exactness counts, artifact hashes and limits.

This is a targeted pilot on one bounded trained toy, not a hypothesis-free
mechanism search, a held-out generalization benchmark, or a proof that the source
labels explain the learned policy. It introduces a code-based intervention
substrate; finding new mechanisms requires broader screens and independent
confirmation. Existing circuit STARKs do not certify the modified native binary.
