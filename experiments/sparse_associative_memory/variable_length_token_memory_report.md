# One token memory with variable-length associations

The text from `token_memory_corpus.txt` was tokenized into 778 lowercase word and punctuation tokens (297 distinct tokens). Every consecutive span of length 3, 5, 8, and 12 was written to **one variable-arity sparse tensor store**. Each token used a unique, seed-controlled width-64 vector with five active signed trits. A cell key includes its arity and coordinate tuple; the implementation groups cells by arity when scanning. No padding tokens were used. Each span received 100 independent sparse matchings, followed by deletion of 20% of occupied cells. Seed: 20261109.

For each span length, 24 stored windows were sampled. The queried missing position rotated among the first, a middle, and the last role. The other roles supplied the cue. Tensor decoding produced one token; a separate exact association index enumerated every stored answer for ambiguous cues.

| Cue tokens | Association roles | Stored spans | Tensor answer in stored answers, clean | Same with one active trit erased from each cue | Exact index contains expected answer |
|---:|---:|---:|---:|---:|---:|
| 2 | 3 | 776 | 13/24 | 7/24 | 24/24 |
| 4 | 5 | 774 | 24/24 | 24/24 | 24/24 |
| 7 | 8 | 771 | 24/24 | 24/24 | 24/24 |
| 11 | 12 | 767 | 24/24 | 24/24 | 24/24 |

For the two-token cue `sparse tensor`, the exact index returns both stored continuations, `,` and `:`. The tensor's single-answer readout returned no exact vocabulary token for that cue. This illustrates why the return-all index matters most for short ambiguous cues.

The exact-index result is a consistency check: it enumerates the associations used to build the index. It does **not** demonstrate that the tensor alone can enumerate all answers. These are stored-phrase recall results, not held-out text prediction. The tested store has arity-tagged partitions: associations of different lengths share one codebook and storage object, but their tensor cells are queried within their own arity.

Reproduce with the Python environment and NumPy from the previous experiment:

```sh
python variable_length_token_memory.py --text token_memory_corpus.txt --output variable_length_token_memory_results.json
```

The JSON result contains the seed, cell counts, memory payloads, per-length metrics, sampled queries, and ambiguous examples.
