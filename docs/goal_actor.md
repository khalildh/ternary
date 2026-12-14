# Goal-directed lowered actor

Give the graph a start, any acceptable goal values, forbidden values and
up to eight allowed operations. No sequence, separators or call count are
supplied. For example, from 3 reach 23 with +4, ×2 and −1 available.
The graph selected ×2, ×2, ×2, −1, giving 6, 12, 24, 23.

## What learns

The [four-call actor](field_chains.md) was fine-tuned with a fresh optimizer
for 1,000 updates of 192 positions, including padding. Its job is to
delegate one requested operation with arbitrary operands in 0–30, receive
the tool value, publish it and halt. The data builder holds out tuples
where (13 × left + 7 × right + opcode) modulo 11 is zero. The earlier
checkpoint may have seen these operations. [Training log](results/field_stream/planning/training.txt)

The planner is an exact algorithm. It uses a deterministic transition table
populated by probing the Tern calculator and sort circuits on each possible
state. Invalid and forbidden destinations are masked. Each goal gets value
31. Reverse propagation subtracts one per step, with zero for unreachable.
A deterministic tie break chooses the earliest allowed shortest action.

The graph builds a single-action prompt from that choice. The learned actor
generates the child request. The graph checks the actual token trace,
including the compiled skill result and published return, against the
selected transition before advancing. A mismatch rejects the episode.
On success the graph clears the actor-local caches and plans again from
the returned value. The host evaluates ticks and collects the trace. No
host procedure chooses the next operation. Up to 30 calls suffice for a
shortest path on 31 states. This is a specialized checkpoint for goal mode.

## Results

[30 seeded problems](results/field_stream/planning/goals.jsonl) matched
an independent breadth-first search, with three cases each at distances
0 to 8 and three unreachable. All 108 actions in the 24 nonempty plans
matched the arithmetic oracle. Cases were sampled by distance, not from
a natural workload. Costs are uniform, goals are explicit and the
environment is known and deterministic. These tests do not establish
open-ended language understanding or learned search.

## Reproduce

Use the previous four-call checkpoint, compiled skills and native trainer.

```sh
export TERN_DEVICE=cpu TERN_THREADS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=scripts.research.field_cpu
python -m "$P.goal_train" /tmp/trainfield fit4/run/step_02000 data-agent goal-fit
python -m "$P.goal_actor" data-agent goal-fit/run/step_01000 agent
python -m "$P.goal_run" agent/graph data-agent 3 23 add:4 mul:2 sub:1
python -m "$P.goal_eval" agent/graph data-agent goals.jsonl
```

For an exported bundle containing graph/ and skill/, set TERN_GOAL_ACTOR
to that directory for the real checkpoint tests in tests/test_goal_actor.py.
Use the bundle directory for data-agent in goal_run. The generic CPU
ReGLU evaluator needs a C11 compiler available as clang.
