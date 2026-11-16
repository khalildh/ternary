# S-means in the TinyStories prototype memory

The [S-means article](https://suayptalha.github.io/s-means-blog/) proposes scale- and distortion-aware clustering with distance-weighted seeding, distortion-guided revival, and final-pass shrinkage. This experiment substitutes the authors' [official CPU implementation](https://github.com/suayptalha/s-means/tree/83c20d09621bf8be2b7ca896359d17c1cca54f0c) into our prior [e-means prototype memory](tinystories_emeans_report.md). It tests whether improved clustering of context cues improves next-token retrieval here. It does **not** reproduce the article's GPU or large global clustering benchmarks.

## Matched setup

- The same 3,072 TinyStories training stories yield **172,024** context/next-token pairs. The 256-value learned-unit cues come from the existing softmax-trained rolling-state reader, with a separate reader checkpoint for each seed. The cues are normalized to unit length before clustering and retrieval.
- Contexts are clustered **within each observed next-token class**. Of 4,842 token classes, 313 receive two to four prototypes; the remainder receive their exact single-class mean. This yields **5,560** prototypes for every method. Classwise S-means uses its own published seeding and update rule; e-means uses its own random-row initialization. Both use the same training rows, class labels, prototype budget, and 5-epoch budget in the matched comparison.
- At inference, the label of the **single nearest Euclidean prototype** is returned. No model rankings are combined. A chunked NumPy exact-distance scan replaces Faiss for the S-means probe because Faiss crashed in this combined runtime. Re-scanning both saved e-means memories with the same NumPy rule produced **zero prediction differences** from their Faiss results on all four held-out seed/split combinations.
- S-means is run with **1** and **5** training epochs in each of the two seeds. The 1-epoch run tests the short-budget motivation of the article; the 5-epoch run matches the earlier e-means budget. Each held-out slice contains **1,600** fixed queries from 80 stories. The article's implementation is pinned to commit `83c20d09621bf8be2b7ca896359d17c1cca54f0c`.

## Results

| Seed | Method | Training context MSE ↓ | Nearby correct / 1,600 ↑ | Distant correct / 1,600 ↑ |
|---|---|---:|---:|---:|
| 20261109 | E-means, 5 epochs | 0.3503 | **513** | 417 |
| 20261109 | S-means, 1 epoch | 0.3543 | 491 | **418** |
| 20261109 | S-means, 5 epochs | **0.3496** | 491 | 407 |
| 20261110 | E-means, 5 epochs | 0.3596 | 458 | 399 |
| 20261110 | S-means, 1 epoch | 0.3635 | 454 | 379 |
| 20261110 | S-means, 5 epochs | **0.3589** | **467** | **407** |

![S-means prototype comparison](tinystories_smeans_graph.png)

Five-epoch S-means gives slightly lower **training** context MSE than five-epoch e-means in both seeds, by about **0.2%** relative. Its held-out next-token effect changes direction: S-means minus e-means is **−22 nearby / −10 distant** correct in seed 20261109, and **+9 / +8** in seed 20261110. Paired 95% story-bootstrap intervals are **−46 to +1 / −34 to +13** and **−13 to +31 / −16 to +32**, all spanning zero. One-epoch S-means has higher MSE than five-epoch e-means in both seeds and no reliable held-out accuracy gain.

The 5-epoch S-means centroid training stage took **15.0** and **12.2 seconds** in these runs, versus **12.4** and **10.5 seconds** for 1 epoch. Earlier e-means snapshots record **9.5** and **9.6 seconds**, but those runs were made earlier and do not form a controlled speed benchmark. Each memory stores **5.43 MiB** of float32 prototype coordinates plus about **22 KiB** of integer labels; the pretrained reader adds about **1.00 MiB** of weights. The tokenizer and sparse codebook are excluded.

## Interpretation and limits

S-means improves geometric fit slightly at the matched 5-epoch budget, but better centroid MSE does not consistently improve this next-token readout. The article's largest benefits arise in global clustering with hundreds or thousands of centers, skewed distributions, and short epoch budgets. Here each independent class has at most **four** centers, so its initialization and distortion-aware revival have much less room to help. This is an inference from the different workloads, not a direct test of the article's reported gains.

The learned cue was trained before clustering, and no gradients flow through the prototype memory. This test does not establish end-to-end language learning, long-context prediction, faster generation, or a GPU performance gain. The held-out TinyStories slices have been reused across this research series; the bootstrap intervals describe variation across these stories rather than a fresh external benchmark.

## Reproduce

From the repository root, install `experiments/sparse_associative_memory/requirements_smeans.txt` in a Python environment, then run `setup_faiss_emeans.py` for the prior e-means helper import. The scripts fetch the pinned dataset/tokenizer on first run and cache them under ignored `work/`.

```bash
D=experiments/sparse_associative_memory
python "$D/setup_faiss_emeans.py"
python "$D/tinystories_smeans_prototypes.py" \
  --sample-cache "$D/work/tinystories_sample_3072_val128.json" \
  --tokenizer-cache "$D/work/tokenizer" \
  --external-test-cache "$D/work/tinystories_validation_10000_80.json" \
  --checkpoint "$D/tinystories_learned_state_3072_r2_model.npz" \
  --epochs 5 --seed 20261109 \
  --output "$D/work/smeans_recheck_results.json" \
  --memory-output "$D/work/smeans_recheck_memory.npz"
python "$D/verify_tinystories_smeans.py" \
  --sample-cache "$D/work/tinystories_sample_3072_val128.json" \
  --tokenizer-cache "$D/work/tokenizer" \
  --external-test-cache "$D/work/tinystories_validation_10000_80.json"
python "$D/summarize_tinystories_smeans.py"
python "$D/plot_tinystories_smeans.py"
```

Change `--epochs` to `1` for the short-budget run. For seed 20261110, use `tinystories_learned_state_3072_r2_seed20261110_model.npz` and `--seed 20261110`. The verifier reloads all four committed S-means memories and reproduces every nearby and distant prediction.
