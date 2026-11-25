# Decode directly from sparse candidates

The [first small-transformer probe](tinystories_candidate_transformer_probe.md)
trained a full-vocabulary language model and only restricted its predictions
to sparse candidates afterward. This experiment changes both parts:

1. During training, the transformer's softmax loss is normalized over the
   **exact sparse candidate set** for each cue. Logits outside that set get
   zero gradient.
2. During inference, a candidate-only output kernel projects the hidden state
   onto **only retrieved token embeddings**. It never materializes the full
   vocabulary logits.

The transformer architecture, token mapping, 256 training stories, 32
validation stories, 5,678 validation positions, 4,000-step schedule, and
three seeds are the same as in the earlier probe. Its float32 parameters and
ternary attention keys/values are unchanged. This is a direct candidate
decoder, though it still uses a fixed 64-token transformer window and the
hand-designed sparse cue features.

## Training masks and correctness

The [mask preparation script](../examples/prepare_tinystories_candidate_masks.py)
rebuilds the 231,437-link index from the compact train tokens. It writes one
packed membership bitset for each training token position (161 uint16 words
for the 2,574-token vocabulary). Positions 16 and later use the union of
every matching sparse posting; there is **no top-K truncation**. Early
positions and story separators use the full vocabulary. The script checks
that every trained target is in its candidate set. Trained positions average
869 candidates, range 48–1,643. The 15.5 MB packed mask is a regenerated
training cache, not an inference model artifact.

The [candidate-loss Tern trainer](../examples/train_tinystories_direct_candidate_transformer.tern)
uses the same initialization, training windows, optimizer, and schedule as
the full-vocabulary trainer. To check the custom GPU loss, we replaced every
mask with the full vocabulary for one training step. Its loss and saved
parameter file matched the old full-vocabulary trainer **exactly**. With
real masks, gradients outside the retrieved set are zero.

## Held out results

All values below are correct next tokens out of 5,678 queries after 4,000
steps, using the 256-position sparse retrieval setting. Candidate recall is
the unchanged **5,122/5,678 = 90.2%**.

| Seed | Direct candidate training, gated | Same model, full vocabulary | Earlier full-vocabulary training, gated |
| --- | ---: | ---: | ---: |
| 20261119 | **1,348 (23.7%)** | 1,211 (21.3%) | 1,508 (26.6%) |
| 20261120 | **1,411 (24.9%)** | 1,296 (22.8%) | 1,430 (25.2%) |
| 20261121 | **1,355 (23.9%)** | 1,196 (21.1%) | 1,398 (24.6%) |

Direct candidate training averages **24.2%** gated top-choice accuracy. Its
own candidate gate adds **2.4 percentage points** on average, so this model
really does depend on sparse retrieval. The earlier full-vocabulary-trained
model averages 25.5% gated accuracy, so candidate-only training costs about
1.3 points in this setup. Neither closes the large gap from 90.2% candidate
recall to correct selection.

The candidate-only output kernel also works with the **earlier
full-vocabulary-trained transformer**. For all three seeds it reproduces that
model's gated counts (1,508, 1,430, and 1,398) and all generated token IDs
exactly, without computing a full-vocabulary output. This is the best
accuracy-plus-inference-cost combination observed here. Its sparse gate still
changes only 2–4 correct answers versus its own full-vocabulary choice, so
the memory's contribution to prediction remains small.

The 100-token continuations remain repetitive and inconsistent. In the
reference seed they repeat “big tree” and “I can help you”; the longest exact
contiguous overlaps with training are 17, 17, and 9 tokens. These are not
coherent new stories.

## Candidate-only output and speed

The [candidate-only Tern evaluator](../examples/eval_tinystories_direct_candidate_head.tern)
computes a hidden vector with the transformer, then dots it only against
retrieved token embeddings. It accepts variable candidate-set sizes; no
answers are cut off. Across all three seeds, its held out correct counts and
all three 100-token generated ID sequences match the dense-head evaluator
**exactly**.

For the reference seed's three 100-token continuations, candidate-only
generation took 0.914 seconds combined versus 3.387 seconds with the dense
head on the same machine, a **3.7× local speedup**. These timings include
retrieval and the transformer forward pass. This is a small fixed
sample, not a scaling benchmark. Training still computes a full-vocabulary
logit matrix before applying the candidate mask; only inference is sparse
in the output head. The sparse index also retains its posting-list lookup
cost as the stored corpus grows.

For the earlier full-vocabulary-trained reference model, candidate-only
generation took 0.772 seconds for the same three continuations versus 1.713
seconds for the dense head (**2.2×** locally). Dense and candidate-only
generation outputs matched exactly. The held-out evaluator timings are not
used for a speed claim because the dense evaluator scores three retrieval
window settings while the candidate-only evaluator scores only the 256 one.

Model parameters remain 0.76 MiB and the index's logical link payload is
3.53 MiB, excluding Python maps/lists, GPU buffers, token mapping, and
optimizer state. The mask cache is an additional training-time artifact.

## Reproduce and files

First prepare the pinned TinyStories sample and compact IDs as in the
[previous probe](tinystories_candidate_transformer_probe.md). Then:

```sh
python examples/prepare_tinystories_candidate_masks.py /tmp/tern_tinystories_transformer_decoder
TERN_COMPILER=python uv run python -m tern.compiler examples/train_tinystories_direct_candidate_transformer.tern --run -- /tmp/tern_tinystories_transformer_decoder 4000 20261119 > examples/tinystories_direct_candidate_transformer_train.txt
TERN_COMPILER=python uv run python -m tern.compiler examples/eval_tinystories_candidate_transformer.tern --run -- /tmp/tern_tinystories_transformer_decoder 250,500,750,1000,1500,2000,3000,4000 > examples/tinystories_direct_candidate_transformer_eval.txt
TERN_COMPILER=python uv run python -m tern.compiler examples/eval_tinystories_direct_candidate_head.tern --run -- /tmp/tern_tinystories_transformer_decoder 4000 > examples/tinystories_direct_candidate_head_eval.txt
python examples/summarize_tinystories_candidate_transformer.py examples/tinystories_direct_candidate_transformer_train.txt examples/tinystories_direct_candidate_transformer_eval.txt /tmp/tern_tinystories_transformer_decoder
```

The [training log](../examples/tinystories_direct_candidate_transformer_train.txt),
[evaluation JSON with decoded generations](../examples/tinystories_direct_candidate_transformer_eval.json),
[curve](../examples/tinystories_direct_candidate_transformer_eval.png),
[candidate-only inference log](../examples/tinystories_direct_candidate_head_eval.txt),
[full-vocabulary-trained model through the candidate-only head](../examples/tinystories_full_train_direct_head_eval.txt),
[mask manifest](../examples/tinystories_direct_candidate_masks.json), and
[reference checkpoint](../examples/tinystories_direct_candidate_reference_params.npy)
are included. The two other seed logs and decoded results are included too.

A [learned sparse context-code follow-up](tinystories_learned_sparse_context_codes.md)
replaces the hand-designed retrieval features with sparse trits derived from
the transformer's learned hidden state and measures recall, index cost, and
generation.
