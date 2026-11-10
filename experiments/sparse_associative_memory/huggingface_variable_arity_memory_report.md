# Corrected variable-arity token memory

The earlier Hugging Face token experiment stored only adjacent three-token relationships. This follow-up stores **proper contiguous token windows of arities 2, 3, 4, and 5** in one arity-partitioned sparse ternary store. A query supplies all but one role and reads the matching arity partition. The tokenizer is `openai-community/gpt2`, pinned to revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`; no GPT-2 model weights are used.

The input remains the same 18 short sentences. Every window containing **all** content tokens of its sentence is excluded, even if it also includes a boundary marker. Thus the memory has no complete-sentence association. It has 48, 60, 44, and 10 distinct windows at arities 2–5 respectively. The sparse codes have width 256 and five active trits; each window receives 20 seeded matchings. Three seeds were run.

## Direct N-way retrieval

With three known roles, the four-way query `(<boundary>, the,  red, ?)` ranks ` wolf` and ` fox` equally first in seed 20261109. With four known roles, the five-way query `(<boundary>, the,  small,  ha, ?)` ranks `re` first. These are direct tensor contractions over all known roles, not a chain of three-token queries.

For all **stored proper windows**, each role was omitted in turn. A prediction counted as valid if it matched any stored answer to that cue. Across the three seeds:

| Arity | Valid top one | Valid in top five |
|---|---:|---:|
| 2 | 273/288 | 288/288 |
| 3 | 517/540 | 540/540 |
| 4 | 506/528 | 528/528 |
| 5 | 147/150 | 150/150 |

These are **stored-window recall** results. They do not demonstrate recovery of unseen N-way combinations. An exact window map was used only after retrieval to score answers, not to supply tensor predictions.

## Sentence generation from two-word cues

The decoder keeps the cue fixed and extends both ends. At each step it reads the longest available arity with a nonzero tensor signal, backing off to shorter arities if needed. Its search used arities 2–4 for all three tested cues; some searches also used arity 5. The recorded arity counts describe tensor readouts explored during beam search, not necessarily the final winning path.

- `red fox` generated the original `the red fox runs` at rank 1 in all three seeds, and also generated unseen `the red fox jumps` and `the red fox hides`.
- `quick fox` generated unseen `the quick fox runs` at rank 1 in all three seeds. The original `the quick fox jumps` ranked 3, 2, and 4.
- `fox runs` generated both original `the red fox runs` and `the gray fox runs`, but one seed ranked the latter 56th.

The model still produces malformed strings and does not reliably identify originals. These sentences are assembled by chaining shorter N-way relationships; no complete-sentence association was read.

## Cost and scope

Packed tensor coordinates and counters plus the 25 code vectors use 62,802–64,639 bytes across seeds. This excludes tokenizer files, indexes, token strings, Python overhead, and the reproducibility corpus. More arities consume more cells. The algorithm is parameterized by maximum arity, but this corpus has only four- and five-token sentences, so this run can test proper windows only through arity 5. It does **not** establish performance for arbitrary large N or arbitrary subsets of cue roles.

## Reproduce

With NumPy and Hugging Face Transformers installed:

```sh
python huggingface_variable_arity_memory.py --corpus concept_space_corpus.txt --output huggingface_variable_arity_memory_results.json --cache-dir ./hf_cache
```

The JSON contains all query counts, direct examples, generated strings and ranks, arity readouts, seeds, and payload sizes. The script imports the sparse-tensor helpers saved alongside it.
