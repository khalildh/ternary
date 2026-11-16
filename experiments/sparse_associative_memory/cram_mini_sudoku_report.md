# CRAM method probe: partial-cue recovery and a five-way limit

Paper: Hoover, Blayney, and Whittington, [*Classical Energies Learn to Reason 1,000× Faster than Looped Models*](https://arxiv.org/abs/2611.17309v1), 2026. Reference implementation: [Prefrontal-AI/CRAM](https://github.com/Prefrontal-AI/CRAM), inspected at commit `62bbe830c7d6f87f2ba18f30a28039258b986454`.

## What was tested

This CPU experiment implements the paper's central idea: learn unrestricted symmetric pairwise categorical costs from complete valid states using pseudolikelihood; clamp partial cues; search by stochastic single-cell updates and stop at a threshold derived from training-solution energies. It tests recovery on unseen 4×4 Sudoku solutions and whether the same pairwise family can represent a genuinely five-role relation.

It does **not** reproduce the paper's 9×9 Sudoku-Extreme benchmark or its GPU training and inference speed. Specific adaptations: 180 of the 288 possible 4×4 boards for training per seed, no symmetry augmentation, 300 full-batch SGD updates with momentum 0.5 and post-update L1 threshold, constant temperature 0.4, a median-local-cost focus rule, four chains of up to 1,000 moves each. The paper uses 1,000 9×9 training rows, digit augmentation, 32 updates, an annealed focused Gibbs search, and a separately tuned focus threshold. The energy is unstructured: row, column, and box relations are not given to the model.

For each of seeds 0, 1, and 2, the script tests 32 boards disjoint from its 180 training boards, samples two independently masked cues per board at each clue count, and evaluates 192 cues per clue count. It reports valid Sudoku completions, the exact original board, and exact recovery only when the clue pattern has one valid completion among all 288 boards. Exact original recovery is not the right sole measure for ambiguous cues, because another valid completion is also correct. The stopping rule is assessed separately: a low learned energy can occasionally belong to an invalid board.

## Results

| Revealed clues | Valid completion | Exact original | Exact if unique | Wrong early halts |
|---:|---:|---:|---:|---:|
| 4 | 180/192 (93.8%) | 43/192 (22.4%) | 9/10 (90.0%) | 12 |
| 6 | 184/192 (95.8%) | 113/192 (58.9%) | 82/87 (94.3%) | 4 |
| 8 | 191/192 (99.5%) | 167/192 (87.0%) | 154/155 (99.4%) | 0 |
| 10 | 191/192 (99.5%) | 186/192 (96.9%) | 183/184 (99.5%) | 0 |
| 12 | 192/192 (100%) | 192/192 (100%) | 191/191 (100%) | 0 |

The pseudolikelihood loss fell from 1.3863 to about 0.1225 on each seed. The search used the maximum energy of a training solution as its threshold. That threshold produced 16 invalid early halts at four or six clues, so it is not a reliable validity certificate in this small test. Some valid held-out completions never crossed it; the search returned its lowest-energy visited board at budget.

For a higher-order check, all 16 five-role binary states satisfying `role5 = XOR(role1, role2, role3, role4)` were used for training. Each pair of roles is independent in this balanced set. Pseudolikelihood therefore left the pairwise costs effectively zero (maximum absolute cost about 5.6e-7), and target accuracy from four cues was 8/16 (50%). An exact five-way association lookup gives 16/16. This is a structural limitation of a purely pairwise energy, not evidence that the Sudoku experiment failed. A CRAM-inspired system for arbitrary N-way text associations would need higher-order factors, latent variables, or another mechanism to represent such interactions.

The 4×4 model has at most 1,984 independent float32 parameters (120 cell pairs × 16 value pairs + 64 biases), about 7.8 KiB before sparse encoding or optimizer state. The implementation stores a redundant 16×16×4×4 tensor, 16 KiB, plus biases. This is a tiny puzzle model, not a measured memory cost for language.

## Reproduce

From the repository root, with NumPy, PyTorch, and Matplotlib installed:

```bash
python experiments/sparse_associative_memory/cram_mini_sudoku.py
```

Outputs are `cram_mini_sudoku_results/results.json`, `raw.csv`, and `recovery.png` in this directory. The JSON records all parameters and per-seed training statistics. The CSV records each masked cue, returned board, ambiguity count, validity, energy, moves, and halt status. Randomness comes from NumPy generators seeded 0, 1, and 2; PyTorch initialization is exactly zero, and training is deterministic on CPU in this setup.
