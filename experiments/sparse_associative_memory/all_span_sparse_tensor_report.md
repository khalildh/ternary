# All span tokens in an actual sparse ternary tensor

The previous 81 KB span-token store was a counted index. This experiment writes the **same 21,428 distinct observed left–middle–right span relationships** into a materialized coordinate-sparse ternary tensor. It uses the sparse matching rule from the earlier n-way experiments: a span token has five active signed trits; each matching writes five tensor cells for an association; repeated matchings add redundancy. A triple's observed count weights its write. The center span is recovered by contracting the tensor with the left and right span codes, then ranking all known center span codes by signed overlap with the output. The exact triple index is used to score correctness and is **not consulted to make the tensor answer**.

The corpus is the same 18 deliberately patterned sentences. Every overlapping character span of length 1–5 remains a token candidate; no segmentation is selected. The 560 span types receive context-derived ternary codes, plus one sentence-edge marker. The tested relationship has three roles because it is `(left span, center span, right span)`; it is the 3-way instance of the same sparse n-way write mechanism.

## Sparse tensor retrieval

The same 120 seeded observed triples were queried in each setting. A top-one result counts as valid if it is **any** stored center span for that left/right pair, allowing ambiguous relationships. The two cue codes were tested clean, with one of five active trits erased from **each** cue, and with one active trit's sign flipped in **each** cue.

| Code width | Matchings | Occupied cells | Packed counter payload | Clean valid top 1 | Erased valid top 1 | Flipped valid top 1 |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 5 | 176,106 | 1,232,742 bytes | 56/120 | 43/120 | 18/120 |
| 128 | 5 | 337,099 | 2,359,693 bytes | 78/120 | 74/120 | 35/120 |
| 256 | 5 | 408,466 | 2,859,262 bytes | 105/120 | 95/120 | 62/120 |
| 256 | 20 | 944,568 | 6,611,976 bytes | 105/120 | 100/120 | 83/120 |

At width 256 with five matchings, the valid answer appeared in the top five for 119/120 clean cues and 112/120 erased cues. The width-64 tensor is heavily overloaded by so many overlapping span triples. Larger codes reduce interference; more matchings help damaged cues but increase the number of occupied cells.

For the observed cue `red ` / ` run`, the width-256 tensor ranks `wolf`, `fox` first and second. For the **unseen pair** `uick ` / ` run`, which has no stored triple, it again ranks `wolf`, `fox` first and second. This is a candidate recombination from context-derived span codes; it is not evidence that the complete sentence occurred.

The saved width-256, five-matching tensor is a real sparse cell array plus a codebook. Its compressed `.npz` file is 1,246,327 bytes; the uncompressed packed cell payload is 2,859,262 bytes, excluding codebook and Python overhead. The 81 KB exact index and this tensor have different capabilities and storage costs: the index returns all observed matches exactly, while this tensor gives a ranked answer and was tested under damaged **trit codes**. This is not an end-to-end test of missing or misspelled characters in raw text; the relative-letter memory is a separate front end for that.

This small designed corpus and 120 sampled queries do not establish large-scale capacity or robust text understanding. The tensor has substantial failures even at width 256.

## Reproduce

```sh
python all_span_sparse_tensor.py --corpus concept_space_corpus.txt --output all_span_sparse_tensor_width256_results.json --memory-file all_span_sparse_tensor_width256_memory.npz --width 256 --repetitions 5
```

The code also accepts widths 64 and 128 and arbitrary positive matching counts.
