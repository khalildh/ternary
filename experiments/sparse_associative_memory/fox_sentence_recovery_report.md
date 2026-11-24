# Can the bounded tensor recover whole sentences from `fox` alone?

## Method

This uses the same 18-sentence corpus, all character spans of length at most five, width-256 sparse ternary span codes, and coordinate-sparse three-role tensor as the bounded span experiment. The model contains no explicit complete-sentence node or sentence ID. The decoder receives **only the code for `fox`**.

First, it contracts the tensor with `fox` in the center role to rank possible `(left span, right span)` pairs. It then extends each side using two known adjacent spans to predict the next span. A beam search retains up to 300 partial paths, takes 15 candidates per extension, and allows five extensions on each side. It calls a path “complete” only when it predicts the boundary marker on both ends. The search is limited to 30 visible characters. Its score sums negative logarithms of candidate ranks; this is a search heuristic, not a calibrated probability.

The decoder uses the tensor, span codebook, boundary marker, and text spelling of span tokens. It does **not** consult the training lines or exact observed triples while proposing paths. The training lines are consulted only afterward to measure whether a generated string exactly matches an original sentence.

## Results

There are four original sentences containing `fox`: `the red fox runs`, `the gray fox runs`, `the quick fox jumps`, and `the clever fox hides`.

| Seed | Distinct completed strings | Original sentences found anywhere | Original sentences in top 20 |
|---|---:|---:|---:|
| 20261109 | 85 | 3/4 | 2/4 |
| 20261110 | 207 | 3/4 | 1/4 |
| 20261111 | 167 | 3/4 | 1/4 |

Each seed generated `the red fox runs`, `the gray fox runs`, and `the quick fox jumps` somewhere. None generated `the clever fox hides` within this search budget.

The top outputs show why “found somewhere” is a limited success criterion. Seed 20261109 ranks `the quick fox hides` first and `the red fox hides` second, although neither sentence was in training. It ranks the original `the quick fox jumps` sixth and `the red fox runs` tenth. Seed 20261110 ranks malformed `the red fox runss` first and the original `the red fox runs` third. Seed 20261111 ranks the original `the quick fox jumps` first but also produces malformed strings such as `the quick fox jumpes`.

## What this establishes

The bounded tensor **does retain enough information to reconstruct some complete training sentences**, even without explicit full-sentence records. It also recombines pieces into unseen sentences and creates malformed strings. From `fox` alone, this decoder cannot reliably separate genuine originals from plausible inventions. A boundary-to-boundary path is a candidate sentence, not proof that the sentence occurred in training.

The beam search is approximate and its settings were chosen for this exploratory run. Failure to generate `the clever fox hides` is a failure of this decoder under these settings, not a proof that the tensor lacks that information. The experiment also does not establish how well this scales beyond the small patterned corpus.

## Reproduce

```sh
python fox_sentence_recovery.py --corpus concept_space_corpus.txt --output fox_sentence_recovery_results.json
```

The script uses the same supporting modules as `bounded_span_composition.py`. The JSON includes seeds, complete-path counts, recovered originals, and the top 20 paths with their span breakdowns.
