# Learned dynamics and persistent observations

The lowered actor supports 31 scalar states and up to eight choices per task
from 155 tool and operand pairs. Training observes 16 states per action and
fits a clipped integer affine function per anonymous column. The evaluator
collects all outcomes for scoring, but only the training rows reach the fitter.
The learned graph constructs its own edges without probing the skill at setup.
The skill runs when the actor executes a selected action.

The even-state fit predicted 2,310 of 2,325 withheld outcomes correctly
(1,477 of 1,491 valid outcomes). The random split scored 2,316 of 2,325.
See scores.json for the splits and nearest-observation baselines.
The even-state graph matched independent BFS on all 30 seeded cases in
goals.jsonl, with 108 committed actions. This suite uses operands 1 through 8.
It includes three unreachable and three already-satisfied tasks. The model can
miss feasible paths, so unreachable means unreachable under its current beliefs.
Episodes have a 64-action budget. There is no exploration policy.

## Recovery and persistence

The actor checks the entire 33-token transcript against the raw skill result
and the task's permitted states before committing. It records the result by
state and canonical action, advances to that result and replans. This updates
recurrent memory while leaving both the affine parameters and neural weights
fixed. A rejected action cannot update memory.

Run from the repository root with the numeric skill directory, trained goal
checkpoint, reusable actor circuits and a packed introgression snapshot.
Use fresh output paths.

```sh
pkg=scripts.research.field_cpu
python -m $pkg.world "$data" fit
python -m $pkg.goal_actor "$data" "$checkpoint" actor --nets "$nets" --weights fit/even.npy
python -m $pkg.goal_eval actor/graph "$data" goals.jsonl
python -m $pkg.world_snapshot actor/graph "$packed" updated '{"start":1,"goals":[16],"options":[[86,17],[85,1]]}'
python -m $pkg.world_snapshot actor/graph updated restarted '{"start":1,"goals":[17],"options":[[85,1],[86,17]]}'
```

The first command using the snapshot forecast 16 for 1 × 17, observed 17,
then used 17 − 1 to reach 16. The next process forecast and returned 17 in one
step despite reordered choices. Without those observations the graph reported
17 unreachable. Tests also cover forbidden outcomes and altered delivery.

The snapshot uses 4,805 signed bytes plus 72 bytes of version, world fingerprint
and checksum in unused layer tails. Only load trusted snapshots. The checksum
detects corruption and the fingerprint binds the action list and fit. Use a
fresh snapshot if the underlying skill changes.

On the 4,194,304-token run the snapshot stayed at 4,203,272 bytes with all
2,040 span slots intact. The native protected reader produced byte-identical
output on the 32 passkey questions before and after both episodes (32 exact).
The output SHA-256 was
`50cfefd1f9f4bb3cc47e5fe8e725a1ea2411975cdb8b570a2e13022118eb08b6`.
This size excludes model weights and runtime scratch space. The text reader
and planning actor use separate regions of the same snapshot. The actor does
not learn dynamics from the text or attend to every previous token.

## Transfer to new objects and randomized action rules

Run the example with `python -m tfs.relational_world examples/planning/observations.json examples/planning/transfer.json --export learned`.
Each observation supplies before, action and after. A null after denotes
rejection. Facts use a predicate followed by space-separated object names.
A call binds distinct objects by position. A task supplies calls, initial facts
and goals. No rules are supplied at test time. The example learns from a box
and a bag and moves a book while preserving the pen's location.

The host infers conjunctive guards and unconditional effects, binds arguments
and enumerates up to 256 reachable states. The saved tensor graph chooses the
shortest plan in that inferred model. This assumes fully observed deterministic
state and all relevant objects named in each call. Ambiguous logs can produce
incorrect rules. Rejected examples help distinguish necessary preconditions
from incidental correlations. Conditional effects and hidden state can violate
these assumptions. Inputs are structured facts, not free-form language.

Run `python -m scripts.research.field_cpu.transfer_eval` to regenerate
transfer.jsonl. Each of 50 seeds creates 12 actions with random two-literal
guards and one distinct set/clear effect over seven bits. Each fit starts
from scratch. Each action reserves 32 of 128 inputs for scoring. The same
reservation applies to every strategy. A separate bitset BFS chooses a
longest reachable target among eight starts per seed and verifies optimality.
Plans are replayed in the independent simulator. An insufficient fit counts
as a full miss. There are 4,768 applicable held-out transitions out of 19,200.

| Sampling | Observations | Exact transitions | Optimal tasks |
| --- | ---: | ---: | ---: |
| 24 random per action | 14,400 | 18,714 | 44/50 |
| 48 random per action | 28,800 | 19,200 | 50/50 |
| 96 random per action | 57,600 | 19,200 | 50/50 |
| Adaptive | 9,820 | 19,200 | 50/50 |

Adaptive discovery needs a resettable simulator and the local fact vocabulary.
It tests single-fact changes around successful calls and seeks another success
when a reserved neighbor is unavailable. It never queries held-out inputs.
The 221 total shortest-path steps cover this generated family only.

## Retaining named models in the same field

The remaining 20,659 bytes after the numeric observations hold a checksummed
JSON object of named schema sets. Saving a name replaces that world's rules
and retains other names. Oversized writes fail. Use trusted snapshots only.
The learner and planner can run in separate processes.

```sh
pkg=scripts.research.field_cpu
python -m $pkg.schema_memory restarted transport learn examples/planning/observations.json combined
python -m $pkg.schema_memory combined transport plan examples/planning/transfer.json
python -m $pkg.world_snapshot actor/graph combined roundtrip '{"start":1,"goals":[17],"options":[[85,1],[86,17]]}'
cmp combined roundtrip
```

On the 4,194,304-token snapshot the reloaded model produced the three-step
book transfer plan. The arithmetic actor recalled 17 directly, leaving the
combined snapshot byte-identical. Running the native overlay on that snapshot
reproduced the same 32 passkey outputs and output digest recorded above.
Combined snapshot SHA-256 was
`f3ce1cc3563261f891cabdb9b59cacb70b5111d5dfe76392107e5a30acd45341`.
