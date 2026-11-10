# Sparse polynomial context weighting without dense Q/K

## Test

I used the pretrained GPT-2 tokenizer only; no language-model weights. Token codes were learned from the training sentences as sparse signed vectors with **five active trits**. Q and K use these same sparse codes; no dense projection was added. Each token value is position-rotated before a weighted sum forms the context vector. A coordinate-sparse, signed Hebbian matrix maps that vector to next-token scores. There is no exact context lookup.

Five weighting rules were run: the original raw sparse cubic; separate sparse Q/K permutations; the repository's **integer Q16-to-Q15 softmax** on sparse dot scores; a **signed cubic residual plus a nonzero baseline**; and a uniform sum. Integer-softmax probabilities are multiplied by the square root of context length so equal scores have the same weight as the uniform control. The signed rule gives zero-overlap tokens a baseline weight and can produce negative weights for negative sparse overlaps. It clips its cubic residual to keep large overlaps bounded. The last token's guaranteed self-match is excluded from that residual.

Only the softmax calculation uses the repository's integer implementation. The resulting weights are converted to floating point for the associative-memory training and readout; this is **not an all-integer model**.

For each of the eight `fox`/`wolf` sentences, I left that entire sentence out, relearned the codes and associative matrix from the other 17, then ranked the held-out verb given its first three tokens. Three seeds yielded **24 held-out predictions per variant and width**. This evaluates unseen full contexts on a tiny patterned corpus, not general language modeling.

## Results

| Width | Context weighting | Earlier cue tokens given nonzero weight | Correct verb top 1 | Correct verb top 3 |
|---:|---|---:|---:|---:|
| 64 | Integer softmax | 100% | 6/24 | 20/24 |
| 64 | Signed baseline + cubic | 100% | 8/24 | 19/24 |
| 64 | Raw sparse cubic | 29% | 2/24 | 14/24 |
| 64 | Separate sparse Q/K | 42% | 1/24 | 15/24 |
| 64 | Unweighted signed sum | 100% | 6/24 | 18/24 |
| 256 | Integer softmax | 100% | 6/24 | 21/24 |
| 256 | Signed baseline + cubic | 100% | 4/24 | 18/24 |
| 256 | Raw sparse cubic | **0%** | 6/24 | 21/24 |
| 256 | Separate sparse Q/K | 2% | 0/24 | 0/24 |
| 256 | Unweighted signed sum | 100% | 4/24 | 18/24 |

The integer-softmax and baseline-plus-cubic rules **restore earlier-token participation** without denser Q/K. At width 64, the integer-softmax top-three result is 20/24 versus 18/24 for uniform, while its top-one result ties at 6/24. The signed baseline reaches 8/24 top one, but this gain is small and varies by seed. At width 256 the signed rule matches uniform. This tiny evaluation does not establish a reliable winner.

The original raw cubic still loses context: at width 256, both earlier weights were zero in every held-out three-token cue. Its context state consisted only of the last token, scaled by one over the square root of three. Its high top-three result therefore cannot be credited to using the adjective or earlier history; top-three is forgiving when there are only a few verbs.

For example, at width 256 and seed 20261109, the held-out `the quick fox` cue had newest-to-oldest weights `[0.57735, 0, 0]` with raw cubic weighting. Integer softmax gave approximately `[0.99785, 0.36710, 0.36710]`, so ` quick` and `the` were present. The true next token ` jumps` still ranked third in that fold.

The signed rule is capable of negative weights: with the full corpus at width 64 and seed 20261109, the context `the red` gives newest-to-oldest weights about `[0.707, -0.707]`. **None of the held-out three-token cues received a negative weight** in this run, so their ranking cannot establish a benefit from negative attention specifically.

## Interpretation

The integer-softmax baseline and signed residual offer two different ways around zero sparse dot products. The former gives tied zero-score tokens positive mass; the latter supplies an explicit nonzero path and lets the residual change its sign. Neither makes the sparse Q/K comparison itself more informative. The [polynomial-attention paper](https://arxiv.org/html/2410.18613v3) does not imply that these fixed sparse codes will learn useful long contexts.

This is a test of fixed sparse Q/K choices and a simple Hebbian output memory, **not** a trained polynomial-attention network. Learned sparse Q/K alignment, a different signed similarity function, more active trits, or multiple sparse heads might behave differently. The small corpus and 24 folds do not establish a general accuracy ranking among architectures. The signed rule's gain was chosen to make one shared negative trit affect the weight, not tuned to maximize held-out accuracy.

## Reproduce

With NumPy and Hugging Face Transformers installed, run these from this directory. The repository root is detected from the script location; `--ternary-root` can override it:

```sh
python sparse_polynomial_context.py --corpus concept_space_corpus.txt --output sparse_polynomial_context_w64_results.json --cache-dir ./hf_cache --width 64
python sparse_polynomial_context.py --corpus concept_space_corpus.txt --output sparse_polynomial_context_results.json --cache-dir ./hf_cache --width 256
```

Both JSON files include all fold predictions, attention weights, rankings, seeds, and sparse memory cell counts. The script also imports the sparse-code helpers saved alongside it.
