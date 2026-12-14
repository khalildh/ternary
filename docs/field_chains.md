# Four-call lowered actor and instruction selection

This extends the [two-call agent](field_lowered.md). The selector now combines
frozen next6 features with signed hashes of words and four-character substrings.
This gives the classifier access to short cues such as "double". We trained
one integer readout on 288 short requests and a second on 200 single-operation
clauses. The sets overlap. Numeric outcomes supplied the original task labels.
We manually grouped additional phrases with those tasks. The earlier evaluation
was visible when designing this change. Scores on the same panel measure
regression and improvement on known requests. They cannot separate the effects
of more examples, new features and the changed training schedule.

## What the graph does

A short request selects one of the prior 30 one- or two-call programs. For an
explicit chain, separate two to four clauses with semicolons. The host splits
the text and encodes each clause. Inside the graph the second readout chooses
one operation per clause, then the actor generates requests, consumes the
returned values and stops. Separators supply order and count. The graph does
not infer an unrestricted plan from a paragraph.

The tools are addition, subtraction, multiplication, minimum and maximum.
The first call uses the two input integers. Subsequent calls always use the
last result and **2**. All intermediate results must be in 0 through 30.
Unknown wording can select an unintended tool. Short requests retain the
old 16-slot correction memory using the original next6 vectors as keys.
Explicit chains bypass those overrides and cannot be taught as single labels.

## Training and test protocol

We continued from step 02400 of the width-64 two-layer actor with a fresh
optimizer for 2,000 updates of eight 56-position sequences. The 896,000
positions include padding. Each batch has one child and seven root sequences,
including two three-call and three four-call conversations. The clock has
100 physical slots. A complete four-call conversation takes 96 tokens.
[Training log](results/field_stream/four_call/training.txt)

We reserved complete three- and four-operation tuples by enumerating each
length in fixed tool order and excluding indices congruent to 3 modulo 7.
The evaluation selects 16 distinct valid programs per length with seed 923,
using the existing held-out root operand pairs. These operations and shorter
subsequences can appear during training. Exact success requires the ordered
child requests, actual tool returns, public answer, halt and attention isolation.
Each longer panel repeats a small vocabulary of clauses across programs.

## Results on short requests

The [original 128 requests](results/field_stream/four_call/episodes.jsonl)
went from 98 to 118 exact workflows. All 96 familiar phrases in new frames
worked, as did 22 of the 32 alternate requests. The eight additional short
requests also worked. The actor executed every selected program correctly.
The short-request selector and the actor weights are identical across all
three four-call exports. We checked the serialized graph, initial state
and all 725 constants. Only the 769 by 5 clause matrix changed.

## Reproduction

Use the [previous actor](field_lowered.md) paths, including its training run
actor-fit, compiled tools data-agent and earlier frozen encoder features.
The Linux run used GCC via a local clang symlink for the C11 circuit evaluator.
Use new output directories.

```sh
export TERN_DEVICE=cpu TERN_NO_GPU=1 TERN_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
PKG=scripts.research.field_cpu
python -m "$PKG.chain_train" /tmp/trainfield actor-fit/run/step_02400 data-agent fit4
python -m "$PKG.chain_policy" "$MODEL" "$LIB" data-agent heads4
python -m "$PKG.lowered_actor" data-agent fit4/run/step_02000 heads4/policy.npy graph4 --step-policy heads4/step.npy
python -m "$PKG.chain_eval" graph4/graph heads4/queries.npz episodes.jsonl
python -m "$PKG.chain_transfer" "$MODEL" "$LIB" graph4/graph heads4/queries.npz transfer.jsonl
python -m "$PKG.lowered_run" "$MODEL" "$LIB" graph4/graph 'add the numbers; double it; subtract two; add two' 7 2
cp heads4/queries.npz graph4/
TERN_FOUR_CALL=graph4 TERN_LOWERED_GRAPH=lowered/graph python -m pytest -n0 -q \
  tests/test_field_chains.py tests/test_lowered_learning.py tests/test_field_agent.py
```

The example returns 9, 18, 16 and 18 in successive calls.

## Feedback comparison

All variants start with the same 200 clause examples. We ran the 32 held
programs again using one alternate phrase per operation for the first and
subsequent steps. Ten distinct phrases thus generate the entire alternate
panel. Three caused errors. We associated those phrases with their intended
operations by hand, using the same outcome-verified tool IDs as in training.
One refit adds the three errors and one adds all ten phrases. The latter
rehearses the previous correct decisions. This changes just the five-class
readout. The actor, instruction head and original program split stay fixed.

A third wording set contains ten more clauses. Every variant is evaluated
on that set without adding those phrases to training. It shares the same
programs and operands with the other panels. These are diagnostic results
on limited vocabulary. Exact matches after teaching alternate phrases
measure retention and acquisition. The third set tests transfer.

To reproduce the feedback arms, append `--feedback` or `--replay` to
`chain_policy` with a new output directory. Rebuild the lowered graph with
that directory's heads and the same step_02000 actor. Run `chain_eval` and
`chain_transfer` as above. Run `chain_transfer` again on a separate output
path with `--fresh` to test the third wording set.

| Clause training | Initial wording | Alternate wording | Fresh wording |
|---|---:|---:|---:|
| 200 original examples | 32/32 | 7/32 | 26/32 |
| Add three errors | 32/32 | 14/32 | 32/32 |
| Replay all ten | 32/32 | 32/32 | 32/32 |

The selected replay export completed all 16 three-call and all 16 four-call
programs on each wording set. All 96 episodes halted and no cross-actor
attention was detected. In the errors-only arm two episodes failed to halt
and three failed to execute the selected sequence correctly. The trials
reuse programs and test a single training seed. Results do not estimate
accuracy on arbitrary text or lengths beyond four.

See the [initial alternate](results/field_stream/four_call/alternate.jsonl),
[initial fresh](results/field_stream/four_call/fresh.jsonl),
[errors-only](results/field_stream/four_call/errors_only.jsonl) and
[replay](results/field_stream/four_call/replay.jsonl) traces. Group prefixes
original, repaired and new refer to initial, alternate and fresh wording.
