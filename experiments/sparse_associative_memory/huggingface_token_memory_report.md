# Sparse ternary memory with a Hugging Face tokenizer

## Setup

I replaced the overlapping character-span input with the pretrained `openai-community/gpt2` tokenizer, pinned to revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`. I used its tokenizer only, not GPT-2 model weights. The same 18-sentence toy corpus becomes 77 token positions using 24 distinct token IDs. The memory stores counts for 60 distinct adjacent `(left token, center token, right token)` relationships, encoded in a width-256 sparse ternary tensor with five active trits and five seeded matchings. It stores no explicit complete-sentence node or sentence ID.

The `fox` cue is the tokenizer piece ` fox` (with a leading space). Bare `fox` has a different tokenizer ID; mapping the user's text cue to the observed piece is an explicit input-normalization step.

Three seeds, 20261109–20261111, change the context-derived token codes and tensor writes. For each seed I tested eight adjective–verb combinations absent from training, then searched from only the ` fox` token toward both sentence boundaries. The decoder's beam search is approximate and uses local candidate ranks as its score. Original training lines are used only afterward to mark exact matches.

## Results

| Measure | Result |
|---|---:|
| Held-out two-sided cues with ` fox` and ` wolf` ranked first and second | 8/8 for each seed |
| Original `fox` sentences generated somewhere from the one-token cue | 4/4 for each seed |
| Original `fox` sentences among the top 20 generated strings | 3/4 for each seed |
| Distinct completed strings generated | 90, 117, 82 by seed |
| Packed tensor cells plus token-code arrays | 14,275–14,415 bytes by seed |

For seed 20261109, `the gray fox runs` ranked first, `the red fox runs` third, `the quick fox jumps` sixteenth, and `the clever fox hides` twenty-fifth. The decoder also generated the unseen `the clever fox runs` fourth. Other runs produced malformed strings such as `the red fox runs rabbitre`.

The small memory payload is a measure of the **association arrays and 25 code vectors** (24 observed tokens plus a boundary marker). It excludes the pretrained tokenizer's vocabulary/files, token spellings, indexes, Python overhead, and the reproducibility corpus. It therefore is not a total system memory comparison against the character-span experiment.

## What the controls show

Four two-sided controls had no candidate token supported by both neighboring contexts separately in the training corpus. Nevertheless, the tensor sometimes ranked ` fox` and ` wolf` first and second for those controls too, such as `the bright ___ runs`. It therefore does not know reliably whether a proposed combination was supported. In this small run the controls had lower raw top scores than the eight designed held-out cues, but any cutoff chosen from these same cases would be unvalidated.

## Two-word cues

The same decoder can start with two adjacent tokenizer pieces and extend outward. I tested `red fox`, `quick fox`, and `fox runs` across all three seeds. With `red fox`, it ranked the original `the red fox runs` first every time, while also generating new `the red fox jumps` and `the red fox hides`. With `quick fox`, it ranked the **unseen** `the quick fox runs` first every time; the original `the quick fox jumps` ranked second or third. With `fox runs`, both original sentences (`the red fox runs` and `the gray fox runs`) appeared in the top three every time. More cue text narrows the search but does not make the top output an original by default.

## Interpretation

The pretrained tokenizer makes the representation far smaller and the sentence strings cleaner than the all-spans character version on this tiny corpus. It supplies useful pieces such as ` fox`; the memory is **not learning those pieces from characters**. The corpus is deliberately patterned, and even a simple lookup of separately observed left and right neighbors can solve the eight clean held-out cues. This experiment establishes that the token-based sparse tensor can generate original and novel combinations from a single token, but it does not establish reliable original-sentence retrieval or natural-language performance.

## Reproduce

With NumPy and Hugging Face Transformers installed:

```sh
python huggingface_token_memory.py --corpus concept_space_corpus.txt --output huggingface_token_memory_results.json --cache-dir ./hf_cache
```

The script also imports the sparse-tensor helper modules saved alongside it. The JSON contains all generated strings, their span breakdowns, exact original ranks, two-sided query rankings, control rankings, and array sizes.
