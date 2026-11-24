# A fuzzer that generates verified tasks and policy data

For an executable symbolic checker/optimizer over the same calc/sort graph
semantics, see [Symbolic skill graphs](symbolic_skills.md).

`python -m tfs.task_fuzz OUT` constructs bounded dependency graphs, generates
expert skill calls, and checks every next-token output against the actual compiled
calculator/sort circuits. It also produces delegated actor event tapes whose
complete states/dispatch outputs agree between the exported trit-weight controller
and its independent integer reference.

This is an offline data factory. Python drives the existing reference evaluators
and compiler subprocesses; it does not add a host implementation to the production
GPU system. No model is trained by this command.

```sh
# A small, completely verified fixture corpus; outputs are gitignored.
uv run python -m tfs.task_fuzz build/task-fuzz --cases-per-split 10 --seed 7

# Use a prepared calc/sort-only checkpoint and its actual tokenizer/IDs.
uv run python -m tfs.task_fuzz build/task-fuzz-real --step RUN/step_N --cases-per-split 100

uv run pytest -q -n0 tests/test_task_fuzz.py
```

The default byte codec is explicitly a test fixture, not full-model training data.
With `--step`, compiled artifacts and the tokenizer are loaded from that checkpoint.
The initial verifier deliberately rejects toolsets containing other components:
omitting their possible arbitration/quoting effects would falsely certify a trace.

## Generation and split policy

Initial graphs cover single calculations, chains, fork/join arithmetic, sorting
followed by arithmetic, sorting followed by counting, and division errors. Values
favor boundaries such as zero, one, and decimal-width changes. At each generation
step, several seeded candidates compete by inverse coverage frequency over graph
shape, operations, value buckets, and direct/delegated modes. Small single-node
problems also produce no-tool answer controls. Actual corpus coverage
and generator seeds are recorded.

A family's SHA-256 covers topology, operations, and dependency positions while
excluding literal values and wording. A separate fixed split seed assigns the
whole family to train/valid/test buckets (80/10/10). Generation seeds cannot move
an existing family across splits. Prompt-template banks are also split-specific.
Whole episodes remain together, and exact task IDs are checked for leakage.

## Outputs and evidence

- `train.jsonl`, `valid.jsonl`, `test.jsonl`: canonical task graphs, expert calls,
  arguments/results, expected answer, compiled/reference certification, coverage,
  and optional actor state witnesses.
- `manifest.json`: family assignments, counts, seeds, circuit identities,
  tokenizer identity, source commit and generator file hashes, backend, and explicit
  scope limitations. Per-corpus manifests hash the token/mask files too.
- `sft/`: direct native-skill documents in checked uint32 token files with one-byte
  supervision masks. Prompts and forced results have mask zero; chosen calls and
  final answers have mask one. No-tool controls contain only the prompt and answer.
  Document offsets are saved; JSONL records retain the token/mask witness too.
- `heldout/`: separate `eval.bin`/mask files, never training filenames.
- `circuits/`, `controller/`: the specific exported weights used for verification.

Delegated episodes have controller-ABI event witnesses, payload spans, and every
state/dispatch output. Tool completion delays vary deterministically by task ID.
Skill traces and actor witnesses share the verified task results, but are checked
separately: this does not replay a joint model/actor/skill runtime or establish
that a learned policy consumes child results correctly.
Those witnesses are not native-v2 token conversations. **Delegated episodes are
excluded from token SFT** until full protocol/reply replay can certify their token
materialization. Direct documents are therefore explicitly labeled
`direct-native-calc-sort-only`. They contain no legacy JSON actor calls.

This first version checks Python/NumPy evaluation of real compiled weights. It
does not certify GPU execution, model-selected actions, a ten-million-token corpus,
or the complete skill catalogue. GPU replay, native actor-token SFT, richer failure
mutations, state-coverage feedback, and document-grounded tasks are follow-up work.
The production full-toolset oracle generator remains `tfs.native_dataset`; this
module adds held-out graph families and compiled execution witnesses rather than
replacing it with another unchecked oracle.

An execution mismatch writes the complete seeded case to `failure.json` and stops
the build before corpus export. Failed certification never silently becomes a
training example. Automatic shrinking of counterexamples is not implemented yet.

## Real-vocabulary policy training integration

`tfs.task_fuzz_training` keeps the original narrow verifier guard intact. It loads
all 22 component layouts, masks and the actor v2 V178605 tokenizer from the
prepared next6 checkpoint. A separate integration verifier replays the complete
source-isolated oracle and reference grammar masks, rejects every passive control
ID or unexpected passive forcing event, and evaluates the actual exported
calculator/sort graphs on each component's logical token history.

The batched verifier checks raw code, fire and silence at each enabled position.
It maps disabled positions to the native clock-gating contract, verifies chosen
priority and actual compiled composition force/routing outputs, and rejects any
divergence from the full oracle. The composition artifact's output dependencies
are checked so unchecked passive-mask wire values cannot affect these selected
outputs. Passive component graphs themselves are **not** replayed or GPU certified.
Materialized active feature-weight hashes, composition hashes, full checkpoint
schema/tokenizer identity, generator identity, and witness hashes are recorded.
No checkpoint or vocabulary metadata is rewritten.

```sh
python -m tfs.task_fuzz_training PREPARED_STEP OUT \
  --composition ALL_ARTIFACTS/composition.npy --documents-per-split 24

# Bounded CPU verification shards; each family stays in its original split.
python -m tfs.task_fuzz_training PREPARED_STEP OUT \
  --composition ALL_ARTIFACTS/composition.npy --shards 4 \
  --train-documents 1200 --heldout-documents 50 --workers 4
```

Four shards produced 298,833 distinct
verified training tokens (91,488 supervised), 17,266 validation tokens, and 16,713
separate held-out test tokens. 818 duplicate training candidates were removed;
no family crossed a split. The local output is
`build/fuzzer_policy_training/verified_250k`.

Each selected document is direct or no-tool; delegated structured-event witnesses
are excluded before execution and cannot enter the merge. Calls and final answers
are supervised, forced results and prompts are masked. Test data only appears in
`heldout/eval.bin`, and is never given a training filename. Actor-v2 curriculum
remains separately versioned and is not mixed into this first task-graph run.
The parent training job uses only these verified PR289 documents and separately
verified language replay, avoiding generic calculator-chain sources that could
cross the graph-family holdout boundary.

On the same 72 real-tokenizer documents (5,648 tokens), batched verification took
7.374s versus 49.372s incremental; token and mask files were byte-identical.
Focused tests compare both evaluators and reject passive control injection,
corrupted forced masks and witness changes. Generation remains CPU-only;
model training/evaluation is a separate native GPU job.
