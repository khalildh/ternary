# Learned recurrent actor transition

This experiment implements the fuller encoder/core/readout architecture after
the negative fixed-loop pilot in `thinking_actor_block.md`. It is an integer CPU
toy qualification, not an integration into M5c. Training and held-out evaluation
are pending; passing implementation tests is not evidence of improved chaining.

## Architecture

```
typed program memory + actor-private working state + actual tool result
                          |
                    learned encoder
                          |
               shared recurrent transformer core <---+
                 |        |                         |
                 |        +-- earlier core K/V -----+
                 |        +-- stable encoded memory
                 v
                    learned readout
                 /                  \
              THINK                COMMIT
            more depth          PC + request frame
                                     |
                           compiled actors and skills
                                     |
                           next actual tool result
```

Three parameter banks serve the encoder, core and readout. Only the core bank
repeats; gradients from every repetition accumulate into it. Attention occurs
inside every core iteration. The existing integer depth-attention operation
provides content-dependent access to earlier core keys and values. This is not
an exact reproduction of LoopRes's attention-residual implementation.

Memory is encoded once per model call. Its rows are restored after each core
and readout layer, and their gradients accumulate at the encoder. Query states
evolve. History is local to the current call, never shared between actors.
The compiled actor controller, owner permissions, filesystem and bounded VM
remain unchanged. No proposed request reaches the executor until COMMIT.

The initial core is the previous jointly trained block. Encoder and readout
output projections start at zero, preserving its original one-pass query logits
exactly. The new gate query has a separate fixed role tag.

## Training and controls

The initial qualification uses seed zero, 4,000 updates and four examples per
batch, comparing variable depth against a one-core-pass control with the same
parameter count and data schedule. This is equal-update, not equal-compute.
Core depths start at 1, expand to {1,2}, then {1,2,4}. Learning rate is one tenth
of the preceding joint-block continuation. All banks train jointly.

Programs now include forwarding nodes: an instruction can require following
multiple references before its opcode and argument are visible. The memory
contains instructions, not correct tool results. Training targets are verified
program transitions; evaluation uses model-generated requests and actual skill
returns. Two outer calls receive backpropagation through their own latent state.
Supervised training still supplies correct external scalar results: free-chain
evaluation, rather than training loss, measures robustness to execution errors.

A small retention term applies on direct programs only where the original
teacher agrees with the target. The gate is supervised to predict whether its
own current PC/request proposal is correct. Correctness is available only during
training; inference compares the learned THINK and COMMIT logits. A gate that
commits wrongly or refuses to commit is a failure, not repaired by the runtime.

The adaptive evaluator recomputes the prefix for successive depths. Its reported
block count includes that extra work. This initial implementation is not an
efficient incremental decoder. Fixed-depth controls explicitly bypass the gate.
Both modes compare discrete outer resets with hybrid resets every two calls.
Neither reset changes compiled actor state.

Reference count is not a proof of the minimum number of core iterations: encoder
and readout also contain attention. Longer references and history ablations must
be assessed empirically. Python still drives the numerical executor and depth
selection; this is not a claim that the whole new loop is lowered into weights.

## Validation and reproduction

The targeted suite contains 28 passing tests covering original one-pass query
parity, dense/sparse integer gradients and optimizer states, shared parameter
banks, fixed memory, retention, depth attention regressions, and withholding
requests while THINK is predicted. A three-update runtime smoke run is not a
trained result.

Set `TERN_DEVICE=cpu`, `TERN_NO_GPU=1`,
`PYTHONPATH=build/step-loops-deps:.`, and BLAS/OMP thread counts to one.

```sh
python -m tfs.recurrent_actor_train --out build/recurrent-actor-full-s0 --steps 4000
python -m tfs.recurrent_actor_train --out build/recurrent-actor-control-s0 --steps 4000 --control
python -m tfs.recurrent_transition_eval --checkpoint build/recurrent-actor-full-s0/model.npz --out build/recurrent-full-adaptive --depth 4 --count 64
python -m tfs.recurrent_transition_eval --checkpoint build/recurrent-actor-full-s0/model.npz --out build/recurrent-full-fixed --depth 4 --count 64 --fixed
```

Use `--references 3` for reference-resolution programs, `--no-history` for a
same-weights history ablation, and `--depth 1 --fixed` for the one-pass control.
Evaluation retains per-episode failures, predictions, gate attempts, checkpoint
hash, compiled state-preservation checks and cross-owner visibility counts.

Research informing this design: [Huginn](https://arxiv.org/abs/2502.05171),
[Retrofitted Recurrence](https://arxiv.org/abs/2511.07384), and
[LoopRes](https://github.com/NUS-HPC-AI-Lab/LoopRes). These motivate hypotheses;
their results do not establish that this integer actor architecture will improve.

## Continuation

The seed-zero recurrent checkpoint scored 350/448 complete hybrid chains on
ordinary programs with adaptive depth. A further 4,000-update continuation uses
`--initial build/recurrent-actor-full-s0/model.npz`, retaining the final
{1,2,4} depth curriculum throughout. Only this model is trained further. The
first run did not save optimizer state, so this continuation restores its
weights but initializes a fresh optimizer and learning-rate schedule. New
500-update snapshots also save integer optimizer state and data-generator state.
The original checkpoint is preserved. Continued held-out results are pending.
