# Small transformer as a sparse-memory decoder

This experiment tests whether a small transformer can select the true next
token from the same sparse candidate sets used by the [integer decoder
probe](tinystories_contrastive_decoder_probe.md). The model is trained in Tern,
using a one-layer, 64-wide, four-head attention block with ternary attention
keys and values, a triadic feed-forward block, and 199,744 float32 parameters.
Its loss is ordinary next-token cross-entropy over the **full training
vocabulary**. At evaluation, a sparse candidate set masks its possible
answers. Thus it is a transformer *scorer* for sparse candidates, but it is
**not yet trained with a candidate-conditioned loss**.

## Data and method

The source is the identical pinned GPT-2-tokenized sample: 256 TinyStories
training stories (47,862 tokens), 32 distinct validation stories, and 5,678
evaluation positions. The [preparation script](../examples/prepare_tinystories_transformer_decoder.py)
maps the 2,572 GPT-2 IDs observed in training injectively to compact IDs
2–2,573; zero is unknown and one separates stories. There are 263 unknown
tokens in validation. The same mapping is used for the sparse index and the
transformer. The sparse index has the same 231,437 links and the same
per-window candidate coverage as before.

The [Tern trainer](../examples/train_tinystories_candidate_transformer.tern)
samples 64-token windows from the concatenated training stories, batches four
windows, and trains with AdamW. The [Tern evaluator](../examples/eval_tinystories_candidate_transformer.tern)
resets at each validation story. Because it processes overlapping 64-token
chunks, each query gets 16–64 recent tokens in the transformer. Sparse
retrieval separately uses relative features out to the stated 16, 64, or 256
positions. A “256” result does **not** mean the transformer sees 256 tokens.
The evaluator reports both full-vocabulary top choice and the same scores
restricted to retrieved candidates; it does not combine two rankings.

## Results

At 4,000 steps (1,024,000 token presentations, about 21 passes over the small
training sample), the three tested fixed seeds gave:

| Seed | Transformer, full vocabulary | Transformer, sparse gate | Gate gain |
| --- | ---: | ---: | ---: |
| 20261119 | 1,505 / 5,678 = 26.5% | **1,508 / 5,678 = 26.6%** | 3 answers |
| 20261120 | 1,426 / 5,678 = 25.1% | **1,430 / 5,678 = 25.2%** | 4 answers |
| 20261121 | 1,396 / 5,678 = 24.6% | **1,398 / 5,678 = 24.6%** | 2 answers |

The mean sparse-gated top-choice accuracy is **25.5%** (standard deviation
1.0 percentage point). The earlier hard-four integer decoder scored 22.6%
at the 256-position retrieval setting after six passes. This is a different
architecture and training budget, so the difference is descriptive rather
than a controlled compute-matched comparison. Candidate coverage remains
5,122 / 5,678 = 90.2%, with 877 candidates per query on average.

The near-equality of full-vocabulary and gated scores is the central result:
the transformer supplies almost all of the prediction signal by itself.
Sparse retrieval only changes a few top choices. The current integration
therefore does not yet show a benefit from the memory, despite higher
accuracy than the integer weight-table decoder.

A separate 12,000-step run with seed 20261119 peaked at 1,370 / 5,678 =
24.1% (step 6,000) and ended at 1,328 / 5,678 = 23.4%. Its cosine learning
rate schedule differs from the 4,000-step runs, so it is not a direct
extension of that checkpoint. Within that run, extra passes did not keep
improving validation accuracy.

The 4,000-step generations are repetitive and often inconsistent about names,
places, and actions. On the three reference-seed continuations, the longest
exact contiguous training overlaps are 9, 11, and 10 tokens. Unlike the
97-token copy from the earlier hard-four decoder, these outputs are mostly
new combinations, but they are not coherent stories.

## Cost and limits

The model weights are 798,976 bytes (0.76 MiB). Counting 16 bytes per sparse
feature-target link gives another 3,702,992 bytes (3.53 MiB), or 4.29 MiB
of **logical** model-plus-index payload. This excludes map/list overhead,
token mapping, optimizer state, activations, and GPU buffers. Training uses
float32 weights and gradients; only the attention keys and values are ternary.

The current evaluator computes a full-vocabulary output head before applying
the candidate gate, so the sparse index does not reduce output-head work.
The [direct candidate follow-up](tinystories_direct_candidate_decoder_probe.md)
tests candidate-conditioned training and a candidate-only output projection.

## Reproduce and files

Prepare the pinned TinyStories token files using the [earlier
instructions](tinystories_sparse_decoder_probe.md), then:

```sh
python examples/prepare_tinystories_transformer_decoder.py /tmp/tern_tinystories_memory_probe /tmp/tern_tinystories_transformer_decoder
TERN_COMPILER=python uv run python -m tern.compiler examples/train_tinystories_candidate_transformer.tern --run -- /tmp/tern_tinystories_transformer_decoder 4000 20261119 > examples/tinystories_candidate_transformer_4000_train.txt
TERN_COMPILER=python uv run python -m tern.compiler examples/eval_tinystories_candidate_transformer.tern --run -- /tmp/tern_tinystories_transformer_decoder 250,500,750,1000,1500,2000,3000,4000 > examples/tinystories_candidate_transformer_4000_eval.txt
python examples/summarize_tinystories_candidate_transformer.py examples/tinystories_candidate_transformer_4000_train.txt examples/tinystories_candidate_transformer_4000_eval.txt /tmp/tern_tinystories_transformer_decoder
```

The reference run's [training log](../examples/tinystories_candidate_transformer_4000_train.txt),
[evaluation and decoded generations](../examples/tinystories_candidate_transformer_4000_eval.json),
and [curve](../examples/tinystories_candidate_transformer_4000_eval.png)
are included. The other seed results and the 12,000-step run use the same
scripts. A [reference checkpoint](../examples/tinystories_candidate_transformer_reference_params.npy)
and its [ID mapping](../examples/tinystories_candidate_transformer_mapping.json)
are included for inspection without retraining.
