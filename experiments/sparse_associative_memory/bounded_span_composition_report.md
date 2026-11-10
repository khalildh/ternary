# Bounded span-token associative memory: a recombination test

## Question

Can a sparse ternary tensor suggest a missing span in a **new combination of contexts**, without storing a node for each complete sentence? This experiment uses the earlier bounded span-token design rather than the later full-substring archive.

## Method

- The training corpus has 18 short sentences. Every overlapping character span of length 1–5 becomes a candidate token. There are 560 distinct span tokens and 21,428 distinct observed `(left, center, right)` relationships. Full sentences are longer than five characters and are absent from the token vocabulary.
- A span's sparse signed code has width 256 with five active trits. Its code is derived from the span's observed left and right contexts. Five seeded matchings write each observed relationship into a coordinate-sparse additive tensor. The query supplies two neighboring span codes, and the tensor ranks **all 560** possible center spans. It is not given a list containing only words.
- Eight adjective–verb combinations are held out. Neither `the adjective fox verb` nor `the adjective wolf verb` appears in training for these combinations. The exact `(left span, center span, right span)` relationship for each query is absent too. Both `fox` and `wolf` separately occur with each queried left and right context, so the intended answer is a set of two spans.
- Seeds 20261109, 20261110, and 20261111 change the learned projection and tensor writes. Each seed evaluates all eight held-out contexts: 24 seed-query trials per cue condition, but only **eight distinct context pairs**.
- For noisy-cue tests, one of the five active trits is erased or sign-flipped independently in each of the two cue codes. This corrupts the cue codes, not the text or the stored tensor.
- Four controls use left and right contexts that have no center span supported by both contexts separately in this corpus. They test whether high retrieval scores reliably indicate supported recombination.

The training text is retained as a reproducibility input file. The retrieval model itself contains bounded span codes and sparse tensor cells; it has no explicit sentence IDs, complete-sentence nodes, or exact sentence lookup. The tensor still encodes information learned from those sentences. A follow-up `fox`-only decoding experiment reconstructs some original sentences from these relationships; see `fox_sentence_recovery_report.md`.

## Results

| Cue condition | Top answer is `fox` or `wolf` | Both are top two | Both are in top five |
|---|---:|---:|---:|
| Clean | 20/24 | 20/24 | 23/24 |
| One active trit erased in each cue | 21/24 | 21/24 | 23/24 |
| One active trit sign-flipped in each cue | 11/24 | 10/24 | 14/24 |

The slightly higher erasure result is a small-sample fluctuation, not evidence that damage improves retrieval. Sign flips are substantially more disruptive in this setting.

For example, with seed 20261109, `the quick ___ runs` returns `fox`, `wolf`, `ve`, `olf`, ` br`; its full `fox` and `wolf` sentences were never trained. The same seed fails on `the gray ___ hides`: the top five are ` hare`, ` wolf`, ` fox`, `hare`, `it`. Leading-space fragments are real competing span tokens, rather than filtered-out errors.

The four unsupported controls also receive nonzero tensor scores. Across the three seeds, clean held-out queries have top scores from 23 to 201, while controls range from 10 to 66. These ranges overlap, so a single cutoff on this raw score cannot perfectly distinguish the two groups. This model has no calibrated abstention rule.

### Simpler count baseline

A direct count lookup that intersects separately observed left and right neighbors ranks `fox` and `wolf` first and second for **all 8/8 distinct held-out contexts**. This baseline uses the same bounded-span relationships and no complete sentences. Thus the tensor demonstrates that sparse associative storage can produce these novel combinations, but **this toy corpus does not show that its clean retrieval is better than the simpler count lookup**. The count baseline was not tested on damaged ternary codes, so the noisy-cue rows above are tensor-only results.

### Storage

There are 408,466–414,743 occupied tensor cells across seeds. Packed coordinate and counter arrays use 2,859,262–2,903,201 bytes per seed (about 2.86–2.90 MB decimal). The 561 code vectors, including the boundary marker, add 143,616 bytes at one byte per trit, yielding about 3.00–3.05 MB for these arrays together. These figures exclude token strings, indexing, Python object overhead, and the reproducibility corpus. They are measured payload sizes, not total process memory.

## Interpretation and limits

The model retrieves **known short spans in unseen combinations of familiar contexts**. The resulting phrase is formed by inserting a retrieved span into outer text supplied by the query. It does not learn a new code for the resulting complete phrase or generate an original sentence from scratch. The training set is tiny and deliberately patterned; the three seeds share the same eight contexts, so the 24 trials do not establish performance on natural language. The model also cannot reliably reject unsupported context pairs yet.

This test removes the central shortcut in the prior full-substring experiment: retrieval does not traverse explicit full-sentence nodes. It also exposes the remaining problem: additive tensor interference can rank fragments above the desired spans, even though a simple exact-count baseline works perfectly on these clean toy cases.

## Reproduce

From this directory, with NumPy and Matplotlib installed:

```sh
python bounded_span_composition.py --corpus concept_space_corpus.txt --output bounded_span_composition_results.json
python plot_bounded_span_results.py bounded_span_composition_results.json bounded_span_composition_graph.png
```

The experiment also imports `all_span_sparse_tensor.py`, `all_span_token_context.py`, `letter_concept_memory.py`, `span5_memory.py`, `concept_space_memory.py`, `n12_sparse_tensor.py`, `sparse_tensor_cells.py`, and `sparse_write_load_probe.py` from the same directory. The JSON contains every query ranking, seed, control result, and measured array size.
