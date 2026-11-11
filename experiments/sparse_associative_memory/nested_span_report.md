# Larger spans composed from span tokens

This experiment stores **every observed contiguous character span**, from one character through a complete input sequence, as a content-addressed node. It does not choose one word segmentation. A longer node has sparse composition links to adjacent shorter nodes; at least one child in each link is a span of up to five characters. For example, the saved graph contains `[red ] + [fox] → [red fox]`. The complete-sequence nodes are marked by a Boolean flag. No opaque sentence IDs or original sentence strings are needed in the saved memory: strings are reconstructed from one-character nodes and composition links.

The same observed composition triples are also written into a **materialized sparse ternary tensor** at width 256 and sparsity five, with five repeated matchings per triple. Given two child codes, the tensor ranks parent codes. The reverse composition links serve a different purpose: from one child, they enumerate every containing parent and therefore every marked complete sequence.

## `fox` query from the saved memory

After saving and reloading only the graph/tensor arrays, a reverse traversal from `fox` visited 255 span nodes and found exactly four complete sequences:

1. `the clever fox hides`
2. `the gray fox runs`
3. `the quick fox jumps`
4. `the red fox runs`

The saved tensor also recovered `red fox` as its top parent from the two child cues `red ` and `fox`. The four-sentence list comes from **reverse containment**, not from one-cue tensor contraction. Both mechanisms coexist in the saved memory.

## Size and damage test

| Component | Count or payload |
|---|---:|
| Distinct content spans | 2,425 |
| Composition triples | 17,458 |
| Packed graph links, character labels, complete flags | 116,873 bytes |
| Occupied tensor cells | 396,815 |
| Packed tensor coordinate-plus-counter payload | 2,777,705 bytes |
| Packed five-trit codebook | 24,250 bytes |
| Compressed saved `.npz` file | 1,253,270 bytes |

On 120 seeded sampled composition triples, the tensor ranked the correct parent first in **120/120 clean** queries and **120/120** queries with one of five active trits erased from **each child cue**. With one active sign flipped in each child cue, it ranked the correct parent first in **52/120** and within the top five in **75/120**. This tests damaged *codes*, not misspelled raw text. The sparse letter memory remains a separate front end for character gaps.

Every substring is stored, so the number of span occurrences grows roughly quadratically with sequence length. This small 18-sentence result does not establish scalable storage for a large corpus. The graph is needed for exact one-to-many sentence enumeration; the tensor provides associative two-child composition recovery and its measured erasure tolerance.

## Reproduce

```sh
python nested_span_memory.py --corpus concept_space_corpus.txt --output nested_span_results.json --memory-file nested_span_memory.npz
```
