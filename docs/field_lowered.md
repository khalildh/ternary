# Continual agent with a lowered execution harness

See [the four-call follow-up](field_chains.md) for the expanded selector and longer programs.

The [earlier policy](field_agent.md) chose one of 30 short numeric programs.
Its Python driver emitted the requests and carried results between steps.
This experiment trains a transformer to handle that protocol and exports it
with the instruction selector, clock, actor controller, compiled skills, KV
updates and persistent associative memory in one integer tensor graph.

## Results

The native CPU trainer ran 2,400 updates from scratch (614,400 positions,
including padding). The actor has width 64, two blocks, four heads and
vocabulary 94. Private training sequences have 32 positions. Each batch
contains two child conversations, two one-call root conversations and
four two-call root conversations. Only actor decisions contribute to loss.
Teacher results come from the compiled numeric circuit. The final checkpoint
was used without selection. [Training log](results/field_stream/lowered/training.txt)

The original seed 17 post-feedback instruction policy and frozen next6
encoder were reused. The 128 requests are the earlier agent panel, so the
comparison tests transfer to the new harness. Root operand pairs were
excluded from actor training. Children can share operands with training.

| Measure | Result |
|---|---:|
| Selected the intended program | 98/128 |
| Executed the selected program correctly | 128/128 |
| Completed the intended workflow | 98/128 |
| Halted | 128/128 |
| Forbidden attention entries | 0 |

[Episode traces](results/field_stream/lowered/episodes.jsonl) include 174
compiled skill calls, with 46 two-call workflows. Exact execution requires
the requested child tokens, intermediate values, public answer, halt and
attention isolation. All 30 failures came from instruction selection.
Original phrasing in fresh sentences scored 83/96 and new phrasing scored
15/32. The previous Python runner also scored 98/128. This result shows
that the graph can take over execution on this panel. It establishes no
accuracy advantage.

The [memory trial](results/field_stream/lowered/memory.json) assigned eight
color aliases to the eight tasks. Before teaching, one of eight worked.
After saving the memory and loading a fresh graph, eight of eight worked
on different operands. Revising the first association changed the next
answer and retained all seven others. This tests identical instructions
with new numbers. These updates change memory, with fixed model weights.

## Boundaries

* A separate frozen next6 model encodes the request into 768 signed bytes.
  The two operands are explicit inputs. The graph scores the 30 programs
  and constructs its own seven-token prompt. For two calls the right
  operand of the second call is always 2.
* The trained actor emits child questions and publications. Tern's existing
  recurrent graph handles delegation, token copies, execution, private
  attention, stopping and faults. The host executes the fixed graph and
  observes the stop handshake. No child calls or answers are supplied at
  inference. An extra idle tick checks that the entire state stays fixed.
* A lesson supplies a one-based program ID verified externally from numeric
  examples. A root halt commits the association. A lesson cannot change
  its own episode's choice. The graph matches exact feature vectors,
  overwrites an existing key in place and otherwise cycles through 16 slots.
  The host saves and restores four tensors between episodes. Use trusted
  files and inputs. No gradients are computed during deployment.
* The graph has 56 physical token slots and four microticks per token.
  This experiment does not incorporate the four-million-token archive or
  establish open-ended planning. The transformer was trained separately
  from the next6 instruction head. The two parts were composed at export.

## Reproduce

Use the base model and CPU library from [the earlier agent](field_agent.md),
its data-agent directory, the feedback/full-17.npy policy and a native
hybrid trainer from [the training pilot](field_training.md). Use a C11
compiler named clang on PATH for the ReGLU evaluator. This Linux run used
GCC via a local clang symlink. Choose new output directories.

```sh
export TERN_DEVICE=cpu TERN_NO_GPU=1 TERN_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
PKG=scripts.research.field_cpu
python -m "$PKG.lowered_train" /tmp/trainfield data-agent actor-fit
python -m "$PKG.lowered_actor" data-agent actor-fit/run/step_02400 feedback/full-17.npy lowered
python -m "$PKG.lowered_eval" lowered/graph data-agent episodes.jsonl
python -m "$PKG.lowered_memory" "$MODEL" "$LIB" data-agent lowered/graph lessons
python -m "$PKG.lowered_run" "$MODEL" "$LIB" lowered/graph 'Apply the amber rule.' 11 4 --memory lessons/revised.npz
TERN_LOWERED_GRAPH=lowered/graph python -m pytest -n0 -q tests/test_lowered_learning.py tests/test_field_agent.py
```

The example generates two child requests, computes 11 minus 4, doubles 7,
and returns 14. To teach another binding, pass a JSON array of trusted
input/input/output triples with --teach, --data data-agent and --save
new-memory.npz. Use the new snapshot on the next request. The verifier
requires one unique matching program.
