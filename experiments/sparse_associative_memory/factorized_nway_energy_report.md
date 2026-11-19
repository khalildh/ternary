# Direct factor discovery for N-way memory

This follows the [exhaustive higher-order energy experiment](nway_energy_generalization_report.md). That experiment learned a small number of useful Boolean product terms, but searched all `2^N−1` subsets of roles. Here the energy **learns the product factors directly**, with no subset list during fitting:

`E(x) = − Σ[r=1..R] gain[r] × Π[i=1..N] factor[i,r,x[i]]`.

Each binary role's two factor values are `√2 cos(angle[i,r])` and `√2 sin(angle[i,r])`. Training minimizes single-role-flip pseudolikelihood on complete positive associations. Prefix and suffix products compute all flipped energies in `O(batch × N × R)` per update. The factor count is `R(N+1)` float32 parameters, compared with `2^N−1` candidate terms in the earlier exhaustive basis. Factors may involve every role; this is a compact **dense factor model**, not a sparse tensor write.

## Protocol

Five seeds (0–4) give disjoint complete-association training, validation, and test splits. The rule generator is used to label validation corruptions and test candidates, but the optimizer sees only complete training associations. The validation set selects among ranks 1, 2, 4, and 8, with two random starts each, after 500 Adam updates per candidate. Validation average precision is the primary selection score; validation set F1 breaks ties. The cutoff for returning answers is separately fitted on validation positives and labeled one- and two-role corruptions. This is **more validation supervision than positive-only fitting** and should not be confused with an unsupervised stopping guarantee.

| Task | Complete rule | Train / validation / test per seed |
|---|---|---:|
| parity5 | Five roles have even parity | 10 / 2 / 4 |
| parity8 | Eight roles have even parity | 83 / 19 / 26 |
| copy8 | Last role equals first | 83 / 19 / 26 |
| double_parity8 | Each of two four-role groups has even parity | 41 / 10 / 13 |
| random8 | Last role follows a fixed random table of the first seven | 83 / 19 / 26 |
| parity12 | Twelve roles have even parity | 1,024 / 256 / 256 |
| parity16 | Sixteen roles have even parity | 1,024 / 256 / 256 |

The random table is generated with seed `20261119` and is the negative control. For parity12, 1,536 distinct valid rows are sampled from the 2,048 possible; for parity16, 1,536 distinct valid rows are sampled directly from 15-bit inputs without building the 65,536-state space. Test queries reveal various role subsets. A separate noisy query hides one role and corrupts one observed bit; the decoder may tolerate one mismatch but is not told which role is wrong. It evaluates all candidates consistent with those rules. The exact-lookup baseline returns matching stored training associations only.

## Results

The table uses the middle partial-cue count for each arity: 3 of 5, 5 of 8, 9 of 12, and 12 of 16 observed roles. Means pool the five seeds. Average precision (AP) measures whether valid completions rank above invalid ones; all-answer F1 measures the actual set returned by the validation energy cutoff.

| Task | Selected ranks across five seeds | Held-out last-role accuracy | Partial-cue AP | All-answer F1 |
|---|---|---:|---:|---:|
| parity5 | 1, 1, 1, 1, 1 | 100% | 1.000 | 0.817 |
| parity8 | 1, 1, 1, 1, 1 | 100% | 1.000 | 0.991 |
| copy8 | 1, 2, 2, 2, 1 | 99.2% | 0.998 | 0.969 |
| double_parity8 | 2, 4, 2, 4, 2 | 100% | 1.000 | 0.960 |
| random8 | 8, 2, 8, 2, 4 | 44.6% | 0.776 | 0.498 |
| parity12 | 1, 1, 1, 1, 1 | 100% | 1.000 | 0.998 |
| parity16 | 4, 1, 2, 1, 4 | 100% | 1.000 | 0.995 |

The random-rule result is near the 50% target-prediction chance level. It shows that success on the planted parity rules is not general recovery of unrelated unseen associations. Its partial-cue AP of 0.776 is helped by compatible **training associations** among the candidates; the energy cutoff included the held-out target on only 26.2% of those queries. The copy rule also shows that direct factor optimization is imperfect even on a pairwise-representable task: one seed's held-out target accuracy was 96.2%, while the earlier explicit pairwise model reached 100% on that task.

The cutoff remains an important limitation. On parity5, AP was 1.000—the model ordered every valid answer ahead of every invalid one—but the cutoff included only 70% of held-out targets, yielding 0.817 all-answer F1 at three clues. With only two validation positives per seed, calibration is fragile. A perfect ranking does **not** itself provide a reliable "return all" boundary.

One saved model can be queried directly:

```bash
python experiments/sparse_associative_memory/factorized_nway_energy.py \
  --model-file experiments/sparse_associative_memory/factorized_nway_energy_results/models/double_parity8_seed0.npz \
  --cue 1.01.1.1
```

It returns `10010101` and `10011111`, both valid completions; the latter was held out from training. The same cue in the earlier exhaustive test also had exactly these two valid answers.

## Cost and interpretation

The selected float32 model arrays occupy **24 bytes** for parity5, **36 bytes** for parity8, **52 bytes** for parity12, and **68–272 bytes** for parity16. These figures count learned angles and gains only, excluding training associations, Adam state, Python overhead, validation sweeps, and decoder scratch space. A selected 16-role fit took a median of about 1.4 seconds locally, but **eight fits** were attempted per seed for rank and restart selection. These timings are local CPU measurements and are not comparable to GPU benchmark claims.

Factor discovery here avoids enumerating all role subsets. The original retrieval measurements enumerated `2^(N−observed)` candidates (or more when allowing a cue error), so they did not establish constant-work generation. At 16 roles with eight observed, each original query scored 256 candidates. A later [factor-aware decoder test](factorized_nway_decoder_report.md) added exact interval pruning. It skips many scores for copy-like constraints but little work for parity, and the Python bounded search is slower than vectorized enumeration in the measured cases. The task family is simple and binary; this test does not establish that the same factors will learn natural token-context relations or integrate with the sparse tensor memory.

## Reproduce and files

From the repository root, with the dependencies in `requirements.txt` installed:

```bash
python experiments/sparse_associative_memory/factorized_nway_energy.py
```

The script writes `results.json` (configuration, fit choices and per-seed metrics), `raw.csv` (48,560 scored query/model records), `scaling.png`, and 35 selected `.npz` model files. The run used NumPy 2.4.6, PyTorch 2.15.0, scikit-learn 1.7.2, and Matplotlib 3.11.2. NumPy controls split and cue randomness, and each PyTorch initialization has a recorded seed.
