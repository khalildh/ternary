# N-way energy generalization: held-out associations

This is the next controlled test after the [CRAM method probe](cram_mini_sudoku_report.md). CRAM uses a pairwise categorical energy and pseudolikelihood training from complete solutions; this experiment asks when a higher-order energy helps recover complete associations that were never stored. The comparison uses the same seed-controlled splits and cue sets for each model. It is a synthetic relation test, not a TinyStories or language result.

## Models and data

Every role is binary. Four relations are enumerated solely to generate disjoint training, validation, and test associations and to score answers:

| Task | Valid complete associations | Train / validation / test per seed | Defining rule |
|---|---:|---:|---|
| parity5 | 16 | 10 / 2 / 4 | Even parity across five roles |
| parity8 | 128 | 83 / 19 / 26 | Even parity across eight roles |
| copy8 | 128 | 83 / 19 / 26 | Last role equals first; six roles are free |
| double_parity8 | 64 | 41 / 10 / 13 | Each disjoint group of four has even parity |

Five seeds (0–4) independently permute each task's valid associations. The *pairwise* model has role terms of degree one or two. The *higher-order* model searches a Boolean product basis up to degree N, with an L1 penalty selecting sparse learned coefficients. Each term is a product of the participating role signs, so its interaction factorizes across roles. This basis supplies potential high-order interactions; the training data determines their coefficients and which terms remain nonzero. The *exact lookup* returns only stored complete associations that match the cue.

For both energy models, fitting minimizes single-role-flip pseudolikelihood with L1 regularization. The regularization strength and maximum degree are selected on **validation positives plus labeled one- and two-role corruptions of those positives**. No test association is used in fitting or model selection. The selected energy returns every compatible state with energy no greater than the maximum training-solution energy. This stopping threshold is not an oracle count of answers. Exact lookup returns stored matches.

Partial queries reveal two or three roles for parity5, and three, five, or seven roles for eight-role tasks. Each held-out test association generates three independently masked queries at every clue count. Noisy queries reveal all but one role and corrupt one observed bit; the decoder admits up to one mismatch without knowing which role is wrong. The original held-out association is therefore in the candidate set, but it need not be the only valid answer. "All-answer F1" compares returned states with **all** valid states that meet the cue rule. Target accuracy separately asks for the last role from all preceding roles. Exact lookup abstentions count as misses.

## Results

Means pool the five seeds. The number of test queries per clue count is 60 for parity5, 390 for parity8 and copy8, and 195 for double_parity8.

| Task | Model | Held-out last-role accuracy | All-answer F1 at 3 (parity5) or 5 clues | Noisy-cue F1 |
|---|---|---:|---:|---:|
| parity5 | Pairwise | 45.0% | 0.667 | 0.667 |
| parity5 | Higher order | **100%** | **1.000** | **1.000** |
| parity5 | Exact lookup | 0% coverage | 0.489 | 0.674 |
| parity8 | Pairwise | 48.5% | 0.667 | 0.667 |
| parity8 | Higher order | **100%** | **1.000** | **1.000** |
| parity8 | Exact lookup | 0% coverage | 0.628 | 0.718 |
| copy8 | Pairwise | **100%** | **1.000** | **1.000** |
| copy8 | Higher order | **100%** | **1.000** | **1.000** |
| copy8 | Exact lookup | 0% coverage | 0.661 | 0.718 |
| double_parity8 | Pairwise | 38.5% | 0.411 | 0.384 |
| double_parity8 | Higher order | **100%** | **1.000** | **1.000** |
| double_parity8 | Exact lookup | 0% coverage | 0.430 | 0.613 |

Validation selected one fifth-order term for parity5, one eighth-order term for parity8, the same one pairwise term for both models on copy8, and two fourth-order terms for double_parity8, in every seed. The copy task is the positive control: higher-order machinery is unnecessary when a pairwise rule suffices.

An exact example from `example_queries.json` is the five-clue cue `1.01.1.1` in double_parity8. Its two valid completions are `10010101` and `10011111`; the latter was held out from training. Higher order returned **both and only those two**. Exact lookup returned only `10010101`. Pairwise returned eight strings, including six invalid completions. This shows why reporting only whether the held-out target appears would hide false answers.

## Cost and limits

| Eight-role task | Selected energy degree | Candidate terms | Active terms | Stored coefficient + mask arrays | Median five-clue query time |
|---|---:|---:|---:|---:|---:|
| parity8 | 8 | 255 | 1 | 4,080 bytes | 0.11 ms |
| copy8 | 2 | 36 | 1 | 576 bytes | 0.05 ms |
| double_parity8 | 4 | 162 | 2 | 2,592 bytes | 0.09 ms |

Those bytes are the dense NumPy float64 coefficient and int64 mask arrays actually retained by this implementation. An active-term-only representation would be smaller but was not implemented or timed. For comparison, exact lookup's raw `int8` training arrays occupy 664 bytes for parity8 and copy8, and 328 bytes for double_parity8, excluding Python overhead and indexing. The timing includes candidate filtering and fresh feature evaluation in Python/NumPy; it is only an illustrative local CPU measurement, not a speed comparison with the paper.

The main scalability limitation is explicit: the higher-order candidate basis has `2^N - 1` possible terms at full degree, and exhaustive completion evaluates up to `2^(N - observed_roles)` states. Sparse final weights do **not** make finding the factors or searching candidates cheap automatically. The relations here were deliberately simple and exactly representable in this basis. This result establishes a small controlled generalization capability, not general language learning or arbitrary-N efficiency.

## Reproduce

From the repository root, install `experiments/sparse_associative_memory/requirements.txt`, then run:

```bash
python experiments/sparse_associative_memory/nway_energy_generalization.py
```

The script writes `results.json` with config, selected factors and validation trials; `raw.csv` with every query's metrics; `example_queries.json` with the concrete ambiguous cue; and `recovery.png`. The version used here has NumPy 2.4.6, scikit-learn 1.7.2, and Matplotlib 3.11.2. Query randomness is controlled by the five NumPy seeds and the logistic solver uses a fixed random state.
