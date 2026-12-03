# Adaptive factor search for a nonlinear N-role memory

The [Tern experiment](../examples/adaptive_nary_energy.tern) tests whether extending a bounded factor vocabulary from training data can discover a useful higher-order relation without enumerating all `2^N-1` role masks. It is an **integer-only learned energy**, not a sparse-tensor integration. The prior sparse-tensor reader still has exponential contraction cost at these arities; this experiment isolates factor search and return-all decoding.

## Method

Each role is a bit. The target is the last role; three randomly permuted input roles determine it. The main rule is `y = (a + b + c + a*b*c) mod 2`: parity with an exception when all three inputs are 1. A second, simpler control uses `y = a*b*c`. All other input roles vary freely. The seeds fix the role permutation, data shuffle, cue masks, and damage. Every method in one run gets the identical training, validation, test states, and queries.

The base search includes all masks of degree 1 through 3 plus any affine constraints found by GF(2) elimination. The adaptive search starts with those masks, ranks degree-3 masks containing the target by absolute signed correlation on **training positives only**, keeps the best 32, and extends each by one role. It deduplicates masks. The 10-role control also tries every nonempty mask. All three methods use the same greedy learner: add at most eight signed parity-character terms, each with trit gain `-1` or `+1`, to improve integer energy margins against one- and two-bit flips. A validation set with labeled corruptions chooses the number of terms; the acceptance cutoff is the maximum training-positive energy. The synthetic rule supplies labels for validation corruptions. Test labels are used only for scoring.

Training, validation, and balanced tests have disjoint input states. At 10 roles, they contain 48, 12, and 24 positive tuples; at 12/16 roles, 192, 64, and 128. Half of each split has `a*b*c=1`. A separate natural-frequency random sample has 64 tuples at 10 roles and 128 otherwise. For each seed, 32 balanced-test tuples become cues with four missing roles. The noisy condition also flips one of the remaining observed roles. The target answer set is **all valid tuples** within the cue's zero- or one-error budget, including valid tuples absent from training. The decoder enumerates all 16 missing-role assignments, and for noisy cues all possible single-bit repairs of observed roles; it retains completions below the energy cutoff. This is exact enumeration of a bounded cue neighborhood, not an approximate proposal stage. Results pool true positives, false positives, and misses over the 32 cues; F1 below is computed from those pooled counts. “Target” requires accepting the true tuple **and rejecting** its last-role flip.

## Results

Main parity-with-exception rule. These are pooled counts across three seeds at 10/12 roles and two seeds at 16 roles; times are median learned-factor fit times on this machine, excluding compilation and evaluation.

| Roles | Search | Candidates | Clean all-answer F1 | Noisy all-answer F1 | Balanced target | Natural target | Median fit |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | degree ≤3 | 175 | .782 | .714 | 38/72 | 69/192 | 50 ms |
| 10 | adaptive | 259 | .943 | .897 | 62/72 | 152/192 | 70 ms |
| 10 | exhaustive | 1,023 | .794 | .711 | 24/72 | 53/192 | 222 ms |
| 12 | degree ≤3 | 298 | .778 | .743 | 244/384 | 137/384 | 547 ms |
| 12 | adaptive | 449–453 | .984 | .957 | 345/384 | 355/384 | 778 ms |
| 16 | degree ≤3 | 696 | .818 | .735 | 104/256 | 46/256 | 1,270 ms |
| 16 | adaptive | 1,001–1,003 | 1.000 | 1.000 | 256/256 | 256/256 | 1,352 ms |

The adaptive learner selected the four-role mask containing `a,b,c,y` among its accepted terms in **all eight** main-rule runs. At 12 roles, two of three seeds were perfect on both cue conditions; the third reached clean F1 .956 and noisy F1 .872. All-answer F1 scores candidate sets, not just recovery of the source tuple. The exhaustive 10-role candidate pool contains the useful mask, but this greedy learner did not select it in those three runs. More search choices therefore did not imply a better fit here.

The simpler AND control did **not** show a consistent benefit. At 10 roles, pooled clean/noisy F1 was .783/.694 for base and .788/.697 for adaptive. At 12 roles it was .905/.811 for base and .893/.795 for adaptive. Its target discrimination was poor in both cases. Adaptive growth is therefore useful for this particular nonlinear exception rule under this learner; it is not a general solution to learning arbitrary N-way associations.

The candidate pool is still biased toward factors containing a predesignated target, and training uses balanced examples so the rare exception is well represented. Evaluation enumerates a bounded four-missing-role neighborhood and relies on the known synthetic rule for exact labels. This does not establish efficient unconstrained return-all over arbitrary missing roles, sparse tensor repair at N=16, or language generalization.

## Reproduce

Run from the repository root:

```sh
TERN_COMPILER=python uv run python -m tern.compiler examples/adaptive_nary_energy.tern --run -- 10 exception > examples/adaptive_nary_energy_exception_n10_results.txt 2>&1
TERN_COMPILER=python uv run python -m tern.compiler examples/adaptive_nary_energy.tern --run -- 12 exception > examples/adaptive_nary_energy_exception_n12_results.txt 2>&1
TERN_COMPILER=python uv run python -m tern.compiler examples/adaptive_nary_energy.tern --run -- 16 exception > examples/adaptive_nary_energy_exception_n16_results.txt 2>&1
TERN_COMPILER=python uv run python -m tern.compiler examples/adaptive_nary_energy.tern --run -- 10 > examples/adaptive_nary_energy_n10_results.txt 2>&1
TERN_COMPILER=python uv run python -m tern.compiler examples/adaptive_nary_energy.tern --run -- 12 > examples/adaptive_nary_energy_n12_results.txt 2>&1
```

Python invokes the Tern compiler; data generation, learning, validation, and scoring run in Tern. The committed [raw results](../examples/adaptive_nary_energy_exception_n10_results.txt) also include the [12-role](../examples/adaptive_nary_energy_exception_n12_results.txt), [16-role](../examples/adaptive_nary_energy_exception_n16_results.txt), [10-role AND](../examples/adaptive_nary_energy_n10_results.txt), and [12-role AND](../examples/adaptive_nary_energy_n12_results.txt) runs. Wall-clock fit times may vary by machine.
