# Contrastive training of the sparse TinyStories decoder

The [previous probe](tinystories_sparse_decoder_probe.md) retrieved the true
next token in about 90% of held out queries, but its integer decoder chose
the true token only 19–21% of the time. This experiment keeps the corpus,
tokenizer, sparse candidate index, feature set, queries, and six training
passes identical. Only the decoder update changes.

The original update was already contrastive in a narrow sense: on a mistaken
prediction it added one to every active feature weight for the true target and
subtracted one for the top wrong target. The new `hard4` mode uses the four
highest-scoring wrong candidates from the **same retrieved set**. For each
wrong candidate within a four-point score margin, it adds one to the true
target's active weights and subtracts one from that wrong candidate's. All
scores, margins, and updates are integers. No rankings from separate models
are combined. See [Tern source](../examples/tinystories_sparse_decoder.tern).

## Held out results

Every row uses 5,678 validation positions. The candidate set itself is
unchanged. Top choice accuracy after the fixed six epochs:

| Context window | Candidate coverage | Original decoder | Hard four decoder |
| --- | ---: | ---: | ---: |
| 16 | 89.2% | 1,201 / 5,678 = 21.2% | **1,349 / 5,678 = 23.8%** |
| 64 | 90.1% | 1,111 / 5,678 = 19.6% | **1,290 / 5,678 = 22.7%** |
| 256 | 90.2% | 1,095 / 5,678 = 19.3% | **1,281 / 5,678 = 22.6%** |

The best validation point was 24.1% at window 16 after five epochs. This is
exploratory; the six-epoch row above is the fixed comparison. Hard four ended
with 878,204 touched weight entries versus 498,319 for the original. The
logical link-plus-weight payload increased from 11.1 to 16.9 MiB, excluding
Python maps, lists, allocator, and tokenizer overhead.

## Generation diagnostic

The first 100-token hard-four continuation reads like a coherent story about
a dangerous mountain. An exact overlap check found that its **first 97 tokens
match training story 178 consecutively**. The held out story's actual next
word after the prompt was “pit”; the contrastive decoder continued with a
passage from a different training story. The other two continuations had
longest training runs of 12 and 28 tokens and then became incoherent. The
original decoder's corresponding longest runs were 11, 11, and 8 tokens.

Thus hard-negative training improves next-token selection, but the striking
fluent example is copying, not evidence of novel story composition. The
remaining 65–70 percentage point gap between candidate coverage and top
choice accuracy is still substantial. A decoder with context interactions or
learned state is a more useful next test than simply increasing the number of
hard negatives.

## Reproduce

Use the data preparation steps in the [previous probe](tinystories_sparse_decoder_probe.md).
Then run:

```sh
TERN_COMPILER=python uv run python -m tern.compiler examples/tinystories_sparse_decoder.tern --run -- /tmp/tern_tinystories_memory_probe hard4 > examples/tinystories_hard4_decoder_results.txt
python examples/summarize_tinystories_sparse_decoder.py examples/tinystories_hard4_decoder_results.txt /tmp/tern_tinystories_memory_probe
```

The [raw results](../examples/tinystories_hard4_decoder_results.txt),
[decoded results](../examples/tinystories_hard4_decoder_results.json), and
[training curve](../examples/tinystories_hard4_decoder_results.png) are checked
in. The summarizer computes the longest exact contiguous generated-token run
found in each training story. It does not perform a fuzzy or semantic overlap
test.
