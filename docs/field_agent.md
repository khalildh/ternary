# Learning to choose Tern tools from outcomes

See [the lowered agent](field_lowered.md) for trained delegation and persistent corrections inside the graph.

The [continual readout](field_continual.md) on frozen next6-l8 chooses one
of 30 programs. A program consists of one or two calls to the existing
[actor skill circuit](../examples/wire/actor_multi_skill_net.tern). The five
available operations are addition, subtraction, multiplication, minimum and
maximum. The first call takes two separate numeric inputs. A second call
always uses the first result and 2. The runner constructs the actor request
and passes the actual result along. There is no fallback on an invalid call.

This is supervised learning from numeric outcomes. For each task we enumerate
all programs and require exactly one to match all seven input/output examples.
The task author supplies the examples and groups equivalent instructions.
The model learns the mapping from text to program. The existing M5c actor
checkpoints were unavailable. This pilot uses the shared Tern skill circuit
and a new policy, with no long-history archive or free-form tool generation.

## Evaluation

[Per-stage scores](results/field_stream/agent.json) use three task orders
(seeds 17, 31, 53) on the same 128 test requests. Each of four stages
introduces two tasks with 24 instructions each. After every stage, the
replay arms save and reload their state and check weight equality. At test
time the action predictor sees only the instruction. Scoring checks the
ordered operations and final numeric result. Operand pairs and full prompts
are disjoint between training and evaluation. The 12 familiar tests per
task use new sentences around three seen phrases. Four use a new phrase.

| Final stage across three orders | Earlier six tasks / 288 | Latest two / 96 | Total / 384 |
|---|---:|---:|---:|
| Sequential updates | 96 | 88 | 184 |
| Refit latest 48 | 2 | 92 | 94 |
| Balanced 48 | 124 | 47 | 171 |
| Replay 192 | 220 | 70 | 290 |

The 192-slot arm retains all training examples during these stages. It
gets 249/288 familiar and 41/96 novel requests right. Sequential updates
keep the initial center and weights. Replay recomputes the center and
refits. Balanced eviction helped older skills at a cost to new ones.
The runs reuse test items, so the denominators count attempts.

## Learning from errors

A separate follow-up uses one additional alias per task in four feedback
frames. The policy tries each request against numeric examples. On a
mistake it searches for a unique verified program and learns that
association within its existing capacity. We retest the original panel
and four different frames for each alias. No evaluation prompt is replayed.
The aliases themselves are shared between feedback and follow-up.

| Buffer | Corrections | Original / 384 before → after | New / 96 before → after |
|---|---:|---:|---:|
| Balanced 48 | 28 | 171 → 192 | 20 → 86 |
| Replay 192 | 21 | 290 → 302 | 46 → 79 |

Each training score row lists tasks in introduction order. Its four
counts are familiar exact, novel exact, correct numeric answers and
invalid results. Feedback pairs count original and new exact successes.
The compiled Tern reader independently reproduced seed 17's 98/128 and
27/32 after feedback. The exported policy occupies 184,704 bytes and
its separate replay file 150,214 bytes, excluding the model and circuit.

## Reproduction

Use MODEL, RUN and BIN from the [stream](field_stream.md) and
[protected reader](field_introgression.md). The fast circuit evaluator uses
Clang when available. The reported Linux run used GCC for the C11 evaluator.
Use fresh paths for outputs.

```sh
bash scripts/research/field_cpu/build.sh "$BIN"
export LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TERN_DEVICE=cpu
PKG=scripts.research.field_cpu
LIB="$BIN/libternfield.so"
python -m "$PKG.agent_trial" prepare "$MODEL" "$LIB" data-agent
python -m "$PKG.agent_trial" train data-agent trained
python -m "$PKG.agent_feedback" "$MODEL" "$LIB" data-agent trained feedback
python -m "$PKG.agent_trial" run "$MODEL" "$BIN/continual" "$RUN/model.bin" data-agent \
  feedback/full-17.npy 'Please double the sum.' 8 4
```

Teach a separate candidate from trusted examples. Keep the parent for
rollback. This check requires the new instruction to work and does not
guarantee that all prior requests remain correct.

```sh
echo '{"request":"Apply the amber rule.","examples":[[5,2,6],[4,1,6],[3,3,0],[6,2,8],[2,1,2],[1,1,0],[0,0,0]]}' > amber.json
python -m "$PKG.agent_teach" "$MODEL" "$LIB" data-agent feedback/full-17.npz amber.json candidate
python -m "$PKG.agent_trial" run "$MODEL" "$BIN/continual" "$RUN/model.bin" data-agent \
  candidate/agent.npy 'Apply the amber rule.' 11 4
```

The example changed multiplication to subtraction followed by doubling.
The compiled reader returned 14 on the unseen pair (11, 4). This is an
exact instruction test. The policy always selects a program even for
unfamiliar text. Only use it for bounded numeric experiments.
