# Logit perturb-select-vote

Dufour et al. (2026, "Rethinking Neural Thickets Without Weight Perturbations", arXiv 2610.40649) revisit Neural
Thickets (Gan & Isola 2026). Neural Thickets add random Gaussian noise to all of a pretrained LM's weights, score
each perturbed copy on about 200 validation examples, keep the best K and majority-vote their answers. Dufour et al.
show that the weights don't need to change. Their *logit PSV* (perturb-select-vote) keeps the model frozen and gives
each member one random bias vector over the vocabulary, added to the logits at every step of greedy decoding. It
matches or beats the weight version on OLMo-3-7B (MATH-500 63.3 → 81.3). On strong models, temperature sampling
plus a majority vote (TT-MV) recovers most of the gain. On weak models, they report that the validation selection
matters.

This page tries logit PSV on an integer hybrid. Logit PSV needs only the logits, so it fits the integer decoder as
it is, and the bias is a Q16 integer vector.

## What is built

- **`hybrid_int_gen bias=SIGMA`** gives row r the fixed bias of member m = `bias_from` + r. The bias is in Q16
  nats, added to the logits before every sampled token. With `bias_dist=gauss` (the default), each component is
  SIGMA times an Irwin-Hall normal: 12 `rand32` draws summed, minus 6. That uses integers only, gives the same
  values on every machine, and has std 0.998 over 100k components. With `bias_dist=trit`, each component is SIGMA
  times a uniform trit. Draws are keyed by `bias_seed=` and the member id, so a member's tokens don't depend on its
  batch (tested). Biased decoding uses the CPU sampler (the logits are read back each step) and supports only the
  flat head (not two-level heads).
- **`hybrid_int_gen tasks=`** now also writes `DIR/rows.tsv` with one line per task and row:
  `task row member correct answer`. The answer comes from `maxrl.answer_of`: the normalized text after the last "so
  the answer is". This is what the vote compares.
- **`examples/psv.tern test=DIR [val=DIR] k=1,4,16,64`** does the selection and the vote. It ranks members by
  their correct count on `val=` and takes the top K. On each test task it votes over the members' stated answers;
  a tie goes to the best-ranked member. Without `val=`, members are taken in id order, so the vote runs without
  selection. On rows sampled without a bias, that is TT-MV. It also prints the members' mean test accuracy and
  the best single member's test accuracy (an oracle).
- **`scripts/research_psv/sweep.sh WORK CKPT [N]`** runs the arms below on `WORK/val.tsv` and `WORK/test.tsv`.
- Tests are in `tests/test_logit_psv.py`.

## Experiment (CPU, the unified-training pilot's model)

- **The model.** The base model of `docs/unified_training.md`'s pilot, rebuilt: a 400-token BPE trained on puzzle
  text, and a d128 L2 hybrid (4 heads, F 16) trained on 1M tokens of traces at sizes 1..3. Its val loss is 0.48.
- **The tasks.** `puzzles tasks`: val is 200 tasks (seed 11) and test is 400 (seed 12), all at sizes 1..3.
  Greedy decoding scores 15.5% on both.
- **The arms.** Each arm has N = 64 members and `n=160` tokens:
  - Gaussian biases with σ = 0.25, 0.5, 1, 2 nats
  - trit biases with σ = 1
  - TT-MV at T = 0.3, 0.7, 1.0 (no bias, all of the vocabulary). Each row here is a sample, not a reusable member,
    so its "selection" ranks rows by luck on other tasks and doesn't mean anything.

Test accuracy at K = 1 / 4 / 16 / 64. The standard error is about 0.018 at these accuracies.

| arm | members' mean | best member on test (oracle) | selected on val | no selection | pass@64 |
|---|---:|---:|---|---|---:|
| greedy | 0.155 | | | | |
| gauss σ 0.25 | 0.143 | 0.168 | 0.153 0.153 0.153 0.155 | 0.153 0.150 0.148 0.153 | 0.56 |
| gauss σ 0.5 | 0.133 | 0.160 | 0.125 0.143 0.155 0.148 | 0.155 0.155 0.160 0.148 | 0.61 |
| gauss σ 1 | 0.117 | 0.153 | 0.130 0.125 0.135 0.155 | 0.135 0.140 0.153 0.155 | 0.66 |
| gauss σ 2 | 0.079 | 0.125 | 0.083 0.100 0.110 0.150 | 0.033 0.075 0.138 0.153 | 0.68 |
| trit σ 1 | 0.122 | 0.148 | 0.133 0.133 0.155 0.160 | 0.133 0.143 0.160 0.163 | 0.59 |
| TT-MV T 0.3 | 0.137 | 0.163 | | 0.125 0.138 0.160 0.145 | 0.63 |
| TT-MV T 0.7 | 0.111 | 0.148 | | 0.110 0.130 0.130 0.135 | 0.69 |
| TT-MV T 1.0 | 0.094 | 0.128 | | 0.093 0.123 0.143 0.145 | 0.68 |

**Result: no gain at this scale.** No arm beats greedy by more than one standard error, at any K, with or without
selection.

- **There are no experts nearby to select.** The best of 64 members, scored on the test set itself, reaches 15–17%,
  only just above greedy's 15.5%. The member that val selects scores 30–33 of 200 on val, and greedy scores 31. That
  is the noise maximum of 64 draws near 15%, and on test it lands back at or below greedy.
- **Voting only recovers greedy.** As K grows, the vote climbs back from the members' mean to about greedy's 15.5%.
  The members' errors are spread out, but the most common answer is mostly greedy's own.
- **The diversity is there, but the vote can't use it.** pass@64 is 0.56–0.69, so a verifier picking among the 64
  answers would gain a lot (that is best-of-N, not PSV). The correct answer is rarely the plurality.
- **Why.** Every greedy failure states an answer, and the answer is wrong: 84.5% of test tasks are wrong answers,
  and none are missing or malformed. The errors are in carries, products and room tracking, which depend on the
  context. A fixed, context-free bias over 400 tokens can shift the format or the answer prior, but not an
  arithmetic step. In the paper, PSV helps a weak model in two ways. On USPTO, selection finds a bias that leans
  towards the majority class. On Countdown it helps through answer diversity. Our answers are numbers that change
  with every task, so a majority-class bias has nothing to lean on. Only the track family's answers (a few rooms)
  could be shifted that way, and its gain stays within the noise.

So the paper's account holds here as a null result: logit PSV gains as much as output diversity, selection and
voting can give. On a 2-layer model doing exact arithmetic, that is nothing over greedy.

## On the Mac

The paper's gains come from models of 0.5B–8B parameters on tasks where the base model is often right and its
answer distribution is skewed, so a bias can help. The test worth running is the d768 / next6 checkpoints on
`modelbench` items that can be scored automatically, plus the puzzle tasks after the unified-training midtraining
(`docs/unified_training.md` "Plan on the Mac"):

```sh
scripts/research_psv/sweep.sh WORK RUN/step_N 64      # WORK/val.tsv, WORK/test.tsv from puzzles tasks
build/psv test=WORK/g0.5/test val=WORK/g0.5/val k=1,4,16,64
```

On the Mac the biased rows decode on the GPU, with the logits read back each step (`bias=` turns off GPU sampling).
Things to try there:

- **The trit-ES comparison.** Does weight-space search with trit flips (`evo/`, `examples/evo_trit_es.tern`) find
  anything that logit PSV at the same budget doesn't? Trit flips are large, discrete perturbations, beyond the
  first-order regime the paper relies on (where its agreement already falls to 25% at σ = 6e-3).
- **Biases from steering vectors.** Use steering vectors (`steer=`, `docs/steering.md`) as the perturbation space.
  They depend on the context, unlike a logit bias.
