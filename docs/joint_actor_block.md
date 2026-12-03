# One jointly trained recurrent block for compiled actor programs

This experiment replaces the [composed neural instruction reader and request
decoder](neural_actor_requests.md) with one freshly initialized, jointly trained
parameter bank. Its attention reads the supplied instruction memory, its
triadic FFN generates the next-PC and request predictions, and the same bank
generates child publication tokens. No checkpoint from the old reader, request
decoder, or child decoder is loaded.

## Architecture and execution boundary

```
32 stable typed instruction rows                 actual compiled return
           │                                             │
           └─────────────┐              ┌────────────────┘
                         ↓              ↓
                  one shared integer block
                  attention + triadic FFN
                         │
                9 output query positions
                  ├─ next PC + full latent state
                  └─ 8 predicted protocol-token slots
                              │
                    compiled actor controller
                              │
                   compiled skill / filesystem
                              │
           same shared block predicts child publication
                              │
                  compiled return to parent
                              │
          next iteration: latent or own-predicted-PC reset
```

The block has width 256, four attention heads, a 16-by-16 triadic expansion,
and a 128-symbol readout: 369,408 matrix/gain entries, excluding quantization
scale arrays. Saved int64 parameter arrays including scales occupy 2,966,784
bytes (2.83 MiB); this is not packed ternary storage or total runtime memory.
One PC query and eight request queries share all
weights. Root requests have eight tokens; publication has three. The compiled
controller decides when to stop consuming the predicted slots: an actor switch
or halt ends the frame. The runtime does not insert a correct request prefix,
repair an invalid token, select an instruction row, or format an output frame.

The initial instruction rows contain a source-node ID, successor ID, operation,
and right argument. Their addresses are randomly permuted. The initial PC is
the supplied program entry point. Scalars, requested codebook, root/child mode,
and output-position IDs enter fixed typed input ports. These are structured
inputs, not unrestricted natural-language instruction parsing. Initialization
sets typed query/value routes, but attention keys start random and the model
must learn retrieval. All matrices and gains train; only the unused placeholder
embedding stays zero. RoPE is the identity.

The root retains the entire 256-value PC-query output between calls, apart from
clearing fixed external-input and memory-key bands. Discrete-only resets this
working vector from its **own predicted PC after every call**. Hybrid resets
every two calls; its intervening call consumes its own continuous latent state.
Both use the same checkpoint. A wrong PC is not repaired from the instruction
table. The terminal instruction must cause a learned publication and halt.

Each child receives the actual scalar produced by the compiled tool and its
actual codebook. It uses a private working vector and the same model weights,
then returns through the original compiled controller. Parent working state is
unchanged while the child runs. The explicit actor registers, owner labels,
mailbox/copy protocol, and in-model filesystem remain in the compiled system.
There is no additional learned decoder or token KV cache in this experiment.
The runtime still schedules calls and supplies fixed typed ports; this is not a
new export of the entire system into one monolithic compiled circuit.

## Joint integer training

Each seed starts from a fresh initialization and receives 6,000 optimizer
updates, batch size four. Training unrolls two root transitions, carrying the
model's first latent output into the second call. Intermediate labels supervise
the next PC and every emitted request token. Child-publication examples are
mixed into the same batches, with the second step masked. Gradients from the
second call pass through the carry transform into the first call; the summed
gradients update one shared bank. PC gradients are weighted by four to balance
the eight output slots. There is no separate frozen reader, request decoder,
or child model.

The training source is the existing fuzzer corpus: 2,816 programs at lengths
1, 2, 3, 4, 6 and 8. Training samples program segments, fresh node layouts,
codebooks, and child scalar values. Correct previous tool results are supplied
as external inputs during supervised training. Evaluation instead feeds back
actual generated requests and actual compiled returns. Thus this is joint
two-step supervised training, not differentiation through the compiled tools or
through hard argmax resets, and not reinforcement learning.

Forward, backward, normalization, and optimizer arithmetic use the repository's
integer CPU trainer. The sparse matrix path rejects floating-point operands;
dense/sparse tests require identical gradients and full optimizer state. JSON
losses and timing summaries use ordinary reporting arithmetic.

## Carry-scale control

The first trial carried the raw latent vector. A seed-zero development probe at
2,000 updates had 73/73 first-step PC predictions but only 26/45 second-step
PC predictions, and 0/73 complete second-call frames. Output positions often
collapsed onto the same token. This motivated normalizing the carried latent
before inserting external inputs.

In the same probe, the raw second-call carry had mean L2 magnitude 3,562,845
in Q16 (about 54 times the initial one-hot vector's magnitude of 65,536).
The normalized run at the same update count kept it between 65,534 and 65,536,
predicted both steps' PCs correctly (73/73 and 45/45), and produced 44/73 exact
second-call frames. The fresh initialization produced no exact frames in this
probe. These measurements support a carry-scale problem, while the remaining
frame errors show that normalization alone does not solve joint learning.

The normalized variant applies integer RMS normalization with fixed gain 1/16
at width 256, keeping latent L2 magnitude near one in Q16. It preserves the
latent direction; it is not a discrete reset. Backpropagation includes the
normalization derivative. Raw and normalized runs use the same seeds and data
streams, each for the same 6,000 updates. Raw trials are retained in the report.
Development probes use training-source programs; final checkpoint choice does
not use held-out chain scores.

## Evaluation and interpretation

The comparison uses 64 programs at each of 2, 4, 5, 7, 8, 12 and 16 calls,
repeated for seeds 0, 1 and 2. Lengths 5, 7, 12 and 16 were absent from training.
Both feedback conditions execute freely. Complete success requires the exact
ordered requests, correct compiled tool results, correct final filesystem and
answer, and a predicted halt. A generic 33-call bound stops failures. PC accuracy
alone is not counted as successful execution.

The ten operations cover calculator add/subtract/multiply, sort min/max,
filesystem write/read/delete, and VM sum/Fibonacci. The filesystem has four
scalar slots; the VM executes its bounded compiled instruction tables. This is
not arbitrary filesystem access, arbitrary bytecode, or unsupplied planning.
Each root launches and waits for one child per instruction; these scores do not
establish learned concurrent scheduling or arbitrary nested actor programs.
The eight parallel output slots are a bounded protocol interface, not a
general autoregressive language decoder.

All three seeds finished. Each cell below repeats 64 programs across the three
independently trained seeds; it does not represent 192 unique programs.

| Calls | Discrete complete | Hybrid complete | Discrete correct requests | Hybrid correct requests |
|---|---:|---:|---:|---:|
| 2 | 130/192 | 130/192 | 192/192 | 192/192 |
| 4 | 134/192 | 134/192 | 192/192 | 191/192 |
| 5 | 131/192 | 129/192 | 192/192 | 192/192 |
| 7 | 140/192 | 138/192 | 192/192 | 191/192 |
| 8 | 133/192 | 132/192 | 191/192 | 189/192 |
| 12 | 130/192 | 124/192 | 191/192 | 183/192 |
| 16 | 133/192 | 122/192 | 188/192 | 176/192 |

Discrete-only produced **1,338/1,344 correct ordered request chains** and
931/1,344 complete successes. Hybrid produced **1,314/1,344 correct request
chains** and 909/1,344 complete successes. In 407 discrete and 405 hybrid
failures, the entire ordered request chain, filesystem and halt were correct;
only the final encoded root answer was wrong. The aggregate therefore should
not be read as a 30% tool-selection failure rate.

The final development probes also isolate that weakness: all three seeds
produced 73/73 first-call requests, 45/45 second-call requests and 29/29 child
publications, but the two root-finish groups scored 31/54, 28/54 and 54/54 for
seeds 0, 1 and 2. Seed two completed 447/448 discrete programs and 438/448 hybrid
programs. Its 16-call scores were 63/64 and 57/64. This seed variation is retained,
not hidden by reporting only the best run.

Navigation and protocol generation are also separate metrics. Discrete's
predicted PCs were correct at every visited nonterminal step, including runs
that aborted early on malformed requests. Hybrid had some wrong PCs on longer
chains. `pc_path_correct` requires a full-length correct path and can therefore
be false because execution stopped early; the archive separately records the
first wrong PC and `pc_prefix_correct` to distinguish those cases.

The normalized runs executed 20,625 compiled tool events and passed all
43,936 explicit-state preservation checks, with zero cross-owner visibility
violations. Successful complete chains cover all ten operations. The actual
latent histories differ between feedback modes in 1,343/1,344 paired cases;
the remaining pair terminates before a second root call. This is a real latent
carry comparison, not two names for the same discrete executor.

The result supports **jointly learning instruction reads, recurrent navigation,
and actor request generation in one shared block**, with compiled tools and
actor state intact. It does **not** show that hybrid is better than discrete-only,
or that this first joint training recipe matches the earlier composed system's
192/192 complete scores at every length. The single block introduces a different
bounded output interface, uses fresh training, and has only 32 memory nodes;
this is not a parameter- or training-budget-matched architectural superiority
claim. Final-answer encoding remains a significant optimization weakness in
two seeds, while longer hybrid chains also expose request/navigation errors.

The raw-carry control was substantially worse: at 16 calls, discrete completed
43/192 and hybrid 0/192. Full raw results, all six training histories, all 5,376
episodes, final/development probes, checkpoint and source hashes are in
[the result archive](results/joint_actor_block/README.md).

## Validation

Targeted tests cover dense/sparse integer update parity, future-loss gradients
through the recurrent carry, navigation/request/child gradients entering the
same bank, normalization scale/direction, memory-row permutation invariance,
compiled protocol parity, and runtime independence from judge-only answers.
The latter control poisons expected results and forbids calls to the training
formatter: generated requests, actual results, filesystem and latent history
must remain unchanged. It uses scripted predictions to isolate the host
boundary; learned competence is measured separately by the free evaluations.
All **30 targeted and regression CPU tests passed**, including 13 tests for the
new joint block and host boundary.

Owner visibility checks instrument the compiled permission mask. They are not
the old token decoder's attention-probability metric, because that decoder has
been removed. Model calls and root resets are checked against digests of the
explicit actor state; child calls also check that parent working state is intact.

## Reproduction

Use the existing `build/actor-graph-curriculum-v2` corpus and compiled bundle.
With `TERN_DEVICE=cpu`, `TERN_NO_GPU=1`, `PYTHONPATH=build/step-loops-deps:.`,
and BLAS/OpenMP thread counts set to one:

```sh
python -m tfs.joint_actor_block --out build/joint-actor-normalized-s0 \
  --seed 0 --steps 6000 --normalize
python -m tfs.joint_actor_eval \
  --checkpoint build/joint-actor-normalized-s0/model.npz \
  --out build/joint-actor-normalized-eval-s0 --count 64
```

Repeat seeds 1 and 2. For the raw-carry control, omit `--normalize`, train into
`build/joint-actor-sN`, and evaluate into `build/joint-actor-raw-eval-sN`.
After all six runs finish:

```sh
python -m tfs.joint_actor_report --out docs/results/joint_actor_block
python -m pytest -q -n0 tests/test_joint_actor_block.py
```

Unset `TERN_NO_GPU` for pytest so the repository's device fixture does not
convert unsupported native-device checks into skips; keep `TERN_DEVICE=cpu`.
