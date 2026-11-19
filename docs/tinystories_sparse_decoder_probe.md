# TinyStories sparse retrieval and integer decoder probe

This probe asks whether sparse token associations can supply useful candidates
to a learned decoder for next-token prediction. It is a small language probe,
not a language model benchmark or a general n-arity learner.

## Data and reproducibility

- Pinned source: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
  at commit
  `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`, first 256 complete
  training stories and first 32 complete validation stories from the raw GPT-4
  text files. The first validation fragment is skipped because it begins in
  the middle of a story.
- Tokenizer: [GPT-2](https://huggingface.co/openai-community/gpt2) at commit
  `607a30d783dfa663caf39e06633721c8d4cfcd7e`. Each story is truncated
  to 256 tokens; the train and validation files are distinct.
- [Data preparation](../examples/prepare_tinystories_memory_probe.py) writes
  token ID files and a manifest with SHA-256 digests. These data files are
  generated locally and are not committed.
- [Tern model](../examples/tinystories_sparse_decoder.tern) builds the sparse
  index, trains the decoder, evaluates it, and prints 100-token generations.
- [Summary script](../examples/summarize_tinystories_sparse_decoder.py)
  decodes generations and writes [results JSON](../examples/tinystories_sparse_decoder_results.json)
  and a [chart](../examples/tinystories_sparse_decoder_results.png).

To reproduce, install `transformers`, `requests`, and `matplotlib` in a
separate Python environment for preparation and summarization. Run the Tern
stage from the repository environment:

```sh
python examples/prepare_tinystories_memory_probe.py --output /tmp/tern_tinystories_memory_probe
TERN_COMPILER=python uv run python -m tern.compiler examples/tinystories_sparse_decoder.tern --run -- /tmp/tern_tinystories_memory_probe > examples/tinystories_sparse_decoder_results.txt
python examples/summarize_tinystories_sparse_decoder.py examples/tinystories_sparse_decoder_results.txt /tmp/tern_tinystories_memory_probe
```

## Method

For each training transition, the sparse index links the target token to
position labeled cue features. Features use relative lags 1, 2, 3, 4, 8, 16,
32, 64, 128, and 256, plus the exact pair at lags 2 and 1. The 16, 64, and
256 settings use the features available within those windows. They do **not**
consume every token in the window. At query time, candidate retrieval takes
the union of target IDs linked to active features. It does not rank them.

The decoder scores each candidate with the sum of signed integer weights for
its active feature-target pairs. Training makes six mistake-driven passes over
the training transitions: add one to the true target's active weights and
subtract one from the mistaken prediction's. The same frozen sparse candidate
index is used for all epochs. The decoder is thus learned, but its features
are designed by hand, and it cannot select an answer missing from the
candidate set. No floating point model parameters are used in the Tern stage.

Evaluation uses every validation position from token 16 onward. Candidate
coverage is the fraction where the true next token is in the retrieved set.
End-to-end accuracy is the fraction where the decoder picks it. Generation
starts from the first 16 tokens of three validation stories and greedily
extends by 100 tokens, feeding its own outputs back as cues.

## Results and limits

The [raw results](../examples/tinystories_sparse_decoder_results.txt) record
index size, epoch mistakes, per-window candidate coverage and accuracy,
timing, and generated token IDs. See the generated JSON and chart for decoded
examples and the full training curve.

The corrected sample has 47,862 training tokens and 6,190 validation tokens.
The index has 231,437 distinct feature-target links. All 5,678 validation
queries are evaluated at each context setting. After six epochs:

| Window | True token in candidates | Decoder top-1 | Mean candidates |
| --- | ---: | ---: | ---: |
| 16 | 5,065 / 5,678 = 89.2% | 1,201 / 5,678 = 21.2% | 745 |
| 64 | 5,116 / 5,678 = 90.1% | 1,111 / 5,678 = 19.6% | 865 |
| 256 | 5,122 / 5,678 = 90.2% | 1,095 / 5,678 = 19.3% | 877 |

Training mistakes fell from 38,313 in epoch 1 to 6,193 in epoch 6, but held
out top-1 remained near 20%. More distant features slightly improved candidate
coverage while adding many distractors and lowering decoder accuracy. This is
evidence that sparse retrieval is finding plausible tokens, while this simple
decoder does not use them well enough to generalize. The final weights have
498,319 nonzero-or-touched entries. The logical link-plus-weight payload is
11,676,096 bytes (11.1 MiB), excluding container overhead.

One 100-token greedy continuation begins plausibly with “red ball. The ball
loved to have fun” but then includes “You can Lily cry the little girl...” and
loses story coherence. The other two have similar grammatical breaks and
topic drift. The system can make next-token predictions and produce text; it
does not yet generate reliable stories.

The work per query is bounded by the number of selected cue features and the
size of their posting lists; it is **not** independent of training corpus
size. The logical byte calculation counts 8 bytes each for a feature-target
link and its bookkeeping key, and 8 bytes each for a weight key and value.
It excludes map, list, allocator, tokenizer, and process overhead. These are
Python backend timings for Tern, not native compiled throughput.

This prototype has no learned rolling state, no trained sparse cell locations,
and no general higher-order factor. Generation quality must be read from the
actual decoded text; token accuracy alone is not evidence of coherent stories.

A [hard-negative contrastive follow-up](tinystories_contrastive_decoder_probe.md)
improves top choice accuracy while exposing substantial copying in one
generated continuation.
