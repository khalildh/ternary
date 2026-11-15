# E-means prototypes for next-token memory

This experiment tests the [e-means clustering algorithm](https://arxiv.org/abs/2611.09501) as a prototype memory for the [learned rolling-state reader](tinystories_learned_state_report.md). It uses the official [NumPy/Faiss reference implementation](https://github.com/facebookresearch/faiss/tree/ebab8f784c1d177129602269d5ad966c525fbdcb/contrib/e_means), pinned to a source commit. E-means updates cluster centroids from mini-batches with exponential moving averages, an annealed step, and dead-cluster revival. This is **clustering**, distinct from the [pairwise energy-loss experiment](tinystories_energy_report.md).

## Memory design

Each training context is paired with its observed next token. For each token separately, contexts are clustered into one to four prototypes. A token gets one prototype until it has 64 training contexts, then one more per 32 contexts, capped at four. Single-prototype classes use their exact mean. Multi-prototype classes use the official `NumpyEmeans` for five passes. At prediction time, the **single nearest prototype** across all tokens supplies its token label. No softmax or trigram scores are combined with that nearest-neighbor result.

There are two controlled comparisons. A single exact mean per token tests whether multiple prototypes help. Ordinary five-pass Lloyd updates start from the **same initial centroids** and use the same prototype budget, testing whether the e-means update itself helps. Neither method is given another model's ranking. This is a **class-conditional adaptation** of an unsupervised clustering algorithm; the paper's claimed speedups for large global clustering problems do not transfer automatically to this use.

Three context representations were tested with seed 20261109:

1. **Fixed:** a fixed rolling state and two recent sparse token codes, each normalized to unit length and concatenated (768 values). Its state update is not learned.
2. **Learned:** the 256-value output cue of the existing softmax-trained reader, with its magnitude retained.
3. **Learned unit:** that same cue normalized to unit length before clustering and retrieval.

The learned-unit representation was best on the separate **480-query development** slice (128 versus 111 and 103 correct for e-means) and was repeated with code/train seed 20261110. Both learned variants use a state and cue already trained with softmax on the training stories. Their prototype centroids are fitted without backpropagation. The fixed variant shows what this prototype memory does without a learned state.

Training uses the same first 3,072 TinyStories training stories and first-64-token prefixes as the reader experiment, producing **172,024 context/next-token pairs**. The two held-out slices each contain 1,600 matched next-token queries from 80 stories. The codebook, tokenizer, story samples, query positions, and original reader checkpoints are unchanged. The e-means model uses **5,560 prototypes**, from 4,842 observed target tokens; 313 tokens get more than one prototype. Exact Faiss L2 search scans all prototypes at prediction time.

## Results

Top-one correct out of **1,600**. The development slice has **480** queries.

| Representation and reader | Development | Nearby | Distant |
|---|---:|---:|---:|
| Fixed cue, e-means prototypes, seed 20261109 | 103 | 395 | 348 |
| Learned cue, e-means prototypes, seed 20261109 | 111 | 489 | 401 |
| Learned unit cue, one mean/token, seed 20261109 | 61 | 276 | 220 |
| Learned unit cue, Lloyd prototypes, seed 20261109 | 107 | 487 | 416 |
| **Learned unit cue, e-means prototypes, seed 20261109** | **128** | **513** | **417** |
| Learned unit cue, Lloyd prototypes, seed 20261110 | 118 | 456 | 377 |
| **Learned unit cue, e-means prototypes, seed 20261110** | **122** | **458** | **399** |
| Original softmax reader, seed 20261109 / 20261110 | 187 / 189 | 744 / 731 | 656 / 645 |
| Independent trigram backoff | — | 667 | 618 |

![Nearest-prototype accuracy compared with matched baselines](tinystories_emeans_graph.png)

With the normalized learned cue, e-means gives lower **training** context-to-prototype MSE than Lloyd: **0.3503 versus 0.3562** in the first seed and **0.3596 versus 0.3645** in the second. Its next-token gain is smaller and varies by slice: **+26 nearby / +1 distant** correct in the first seed, **+2 / +22** in the second. A paired story bootstrap gives e-means minus Lloyd **+1.63 percentage points** (95% interval **+0.13 to +3.19**) nearby in the first seed and **+1.38** (**+0.13 to +2.69**) distant in the second; the other two intervals include zero. This supports a modest clustering improvement, not a consistent prediction advantage.

The prototype memory is far behind the original learned softmax reader on matched prompts. For example, in the first seed, learned-unit e-means gets **513/417** versus softmax **744/656**; paired differences are **−14.44** (95% interval **−16.81 to −12.12**) and **−14.94** (**−17.31 to −12.63**) percentage points. The same direction holds in the second seed. It also trails trigram on both slices in both seeds.

The learned-unit prototype payload is **5.43 MiB** of float32 centroids plus about **22 KiB** of int32 token labels. The original rolling-state reader adds **1.00 MiB** of learned weights. The fixed 768-value prototype payload is **16.29 MiB** plus labels. These figures exclude the tokenizer, sparse codebook, Faiss index overhead, and temporary arrays. Compressed `.npz` prototype memories for both learned-unit seeds and every per-query prediction are saved. Re-loading both saved memories reproduces their held-out predictions exactly.

## Interpretation and limits

E-means fits a compact set of context prototypes and improves clustering MSE over equal-pass Lloyd in both learned-unit seeds. Better geometric clusters do **not** make a competitive next-token predictor here. The nearest-prototype rule represents each observed next token separately and cannot learn a shared decision boundary as the trained softmax reader does; this is a plausible explanation for the gap, not a proven mechanism. A larger or jointly trained prototype memory might behave differently.

The representation comparison was exploratory, though the learned-unit choice also wins on the development slice. The held-out slices have been reused in this research series, so bootstrap intervals are descriptive. The test covers only first-64-token next-token prediction. No 4,096-token recall, generation, approximate search speedup, or exact return-all retrieval is established. The official e-means algorithm is used to update **classwise** centroids, but its original paper measures global clustering on much larger embedding collections.

## Reproduce

From this directory, install `requirements.txt` into `work/venv`. The pinned setup helper downloads and checks three official MIT-licensed reference files because Faiss 1.16.0 does not yet package the e-means Python module:

```sh
work/venv/bin/python setup_faiss_emeans.py
work/venv/bin/python tinystories_emeans_prototypes.py \
  --sample-cache work/tinystories_sample_3072_val128.json \
  --tokenizer-cache work/hf_cache \
  --external-test-cache work/tinystories_validation_10000_80.json \
  --checkpoint tinystories_learned_state_3072_r2_model.npz \
  --representation learned_unit --train-stories 3072 --epochs 5 \
  --output work/emeans_results.json --memory-output work/emeans_memory.npz
work/venv/bin/python summarize_tinystories_emeans.py
work/venv/bin/python plot_tinystories_emeans.py
work/venv/bin/python verify_tinystories_emeans.py \
  --sample-cache work/tinystories_sample_3072_val128.json \
  --tokenizer-cache work/hf_cache \
  --external-test-cache work/tinystories_validation_10000_80.json
```

Change `--representation` to `fixed` or `learned` for the controls. Use the second checkpoint and `--seed 20261110` for the second learned-unit seed. The summary, graph, and verifier use committed snapshots; outputs passed with `--output` and `--memory-output` can go to ignored `work/` for a clean reproduction.
