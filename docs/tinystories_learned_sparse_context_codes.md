# Learned sparse context codes for TinyStories retrieval

The [candidate-only decoder probe](tinystories_direct_candidate_decoder_probe.md)
found that the original sparse index returns about 877 token candidates per
query, contains the correct token in 90.2% of held-out queries, and barely
changes the full-vocabulary transformer's predictions. This follow-up asks
whether a code derived from the transformer's **learned context state** can
retrieve fewer candidates while retaining target coverage and improving
decoding. The decoder checkpoint is frozen throughout each comparison.

## Method

We reuse the pinned sample of 256 TinyStories training stories and 32 separate
validation stories, with 5,678 evaluated positions from position 16 onward.
The one-layer Tern transformer has a 64-token window, 64-dimensional hidden
state, ternary attention keys and values, and a tied output embedding. Its
training objective is still full-vocabulary next-token cross-entropy. The
previous seed-20261119 checkpoint is reused; seeds 20261120 and 20261121
were retrained with the same schedule, and their final training losses match
the previous logs.

The [Tern exporter](../examples/export_tinystories_context_codes.tern) records
the frozen transformer's 64-value hidden vector for each training and
validation next-token position. A sparse code retains the `K` coordinates
with largest absolute value and their signs; the other coordinates are zero.
Each coordinate is therefore a **trit** (negative, zero, positive). For each
training context, every pair of active signed coordinates links to the
observed next token in an inverted index. Repeated pair-token links deduplicate.
At query time, a token is a candidate if at least `H` distinct matching
pair keys link to it. This is a set-membership threshold, not a second
ranking added to the decoder's scores. No validation target is inserted into
a candidate set.

The [Python sweep](../examples/probe_tinystories_learned_sparse_codes.py)
measures target recall, candidate-set sizes, and the frozen decoder's top
choice for `K=4,5,6,7,8,12` and several `H` values. Python only builds and
analyzes the index from **Tern-generated** hidden states; model training,
hidden-state extraction, and the selected configurations' candidate-only
decoding run in Tern. The [Tern evaluator](../examples/eval_tinystories_learned_sparse_codes.tern)
scores only retrieved token embeddings on GPU and generates three 100-token
continuations per seed. It never forms a full-vocabulary output for those
queries. The Python and Tern evaluators agree exactly on target coverage,
top-choice count, and index links for the selected configurations.

The codes are learned **indirectly** through language-model training. Choosing
the largest signed coordinates, pairing them, and setting the hit threshold
are fixed design choices. There is no retrieval-specific contrastive loss or
learned posting-address function in this experiment. The sweep is exploratory
on one validation set; it is not an independently tuned test estimate.

## Results

The chart shows the seed-20261119 sweep and a control made by shuffling
training next-token targets relative to their context codes. The shuffled
control preserves target frequencies but breaks the association between a
code and its target. Its index and candidate counts differ, so the gray
points are a diagnostic rather than a perfectly size-matched baseline.

![Sparse code retrieval tradeoff](../examples/tinystories_learned_sparse_codes_summary.png)

The table aggregates the **same three seeds** used in the previous decoder
probe. Each seed has 5,678 held-out queries; percentages below pool the
17,034 queries. `K/H` means active trits / required matching pair keys.

| Retrieval | Mean candidates | Target in set | Correct top choice | Distinct index links | Unchanged 100-token continuations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original relative cues | 877.0 | 90.2% | 4,336 / 17,034 (25.5%) | 231,437 | reference |
| Learned 8/2 | **621.3** | **90.4%** | 4,335 / 17,034 (25.4%) | 427,325–437,437 | 9 / 9 |
| Learned 4/2 | **83.0** | 74.6% | 4,340 / 17,034 (25.5%) | 116,709–118,899 | 8 / 9 |
| Learned 4/4 | **22.6** | 59.2% | 4,293 / 17,034 (25.2%) | 116,709–118,899 | 0 / 9 |

The 8/2 code cuts the candidate set by **29%** while keeping target recall at
about 90%, but its index has about **1.9 times as many distinct links** as
the original. The 4/2 code cuts candidates by about 91% and uses about half
the links, but misses roughly one quarter of true targets. Its unchanged
top-choice score is therefore **not** evidence of equivalent recovery: many
newly missed targets were positions where the frozen decoder was already
wrong. The 4/4 setting changes all nine generated continuations and slightly
reduces accuracy; its target coverage is only 59%.

The shuffled-target control shows that the learned codes carry useful context
information. For example, seed 20261119's real 8/2 index gives 90.2% recall
with 617 candidates. The shuffled 8/3 and 8/4 indexes give only 82.4% recall
with 749 candidates and 79.6% recall with 561 candidates, respectively. These
are different index sizes and do not prove an optimal retrieval design.

Generation quality does **not** improve. For 8/2, all nine 100-token outputs
match the original index token for token. At 4/2, eight of nine match. The
original outputs already repeat short phrases and confuse characters; the
changed 4/4 outputs remain repetitive. One seed-20261119 continuation from
the original and 8/2 system begins:

> “tree. He lived in a small house with her mom. One day, Tim and the park.
> The cat was very happy.”

The changed 4/4 continuation starts “dog named Tim. Tim loved to play with
his friends,” but later repeats “Tim” and “big tree.” Exact decoded outputs
and longest contiguous training overlaps are in the
[summary JSON](../examples/tinystories_learned_sparse_codes_summary.json).

## Storage and timing

Using the previous *logical* estimate of 16 bytes per distinct pair-token
link, the original index is 3.53 MiB, the 8/2 indexes are about 6.5–6.7 MiB,
and the 4/2 indexes are about 1.8 MiB. The model's 0.76 MiB float32
checkpoint is common to all. These are not resident-memory measurements:
Python/Tern map and list overhead, GPU buffers, token mapping, and source
corpus storage are excluded. The exported seed-20261119 train hidden-state
array is a regenerable 12 MiB cache used to build the index; retaining it
would add that cost. Inference only needs the built index and model.

The [replicate results](../examples/tinystories_learned_sparse_codes_replicates.json)
include separate index construction, retrieval, candidate scoring, and
generation timings. They are local Python-backend/GPU measurements under
different work per stage. We do not infer an end-to-end speedup from candidate
count alone: learned-code extraction and posting lookup have costs too.

## Reproduce

Prepare the pinned TinyStories sample and compact token IDs using the
[previous instructions](tinystories_candidate_transformer_probe.md). Copy the
[reference seed-20261119 checkpoint](../examples/tinystories_candidate_transformer_reference_params.npy)
to `DATA/params_4000.npy`, or retrain one of the other seeds with
`train_tinystories_candidate_transformer.tern`. Then run:

```sh
TERN_COMPILER=python uv run python -m tern.compiler examples/export_tinystories_context_codes.tern --run -- DATA 4000
uv run python examples/probe_tinystories_learned_sparse_codes.py DATA --checkpoint DATA/params_4000.npy --output examples/tinystories_learned_sparse_codes_results.json
TERN_COMPILER=python uv run python -m tern.compiler examples/eval_tinystories_learned_sparse_codes.tern --run -- DATA 4000 8 2
```

The [sweep JSON](../examples/tinystories_learned_sparse_codes_results.json),
[intermediate-width sweep](../examples/tinystories_learned_sparse_codes_midwidth_results.json),
[shuffled control](../examples/tinystories_learned_sparse_codes_controls.json),
[chart](../examples/tinystories_learned_sparse_codes_summary.png),
and selected Tern logs for all three seeds are included. The `.npy` hidden
arrays and additional seed checkpoints are generated locally and are not
committed.

## Interpretation

The learned state can support a more selective sparse lookup, and the
shuffled control shows that its context-to-token links matter. But this
experiment **does not improve prediction or generation**. To test whether
the memory can contribute more than a gate around an already competent
decoder, the next design would train the context code or address function
for retrieval itself and evaluate on a separate final test set. It should
keep candidate recall, index cost, and generation quality visible together.
