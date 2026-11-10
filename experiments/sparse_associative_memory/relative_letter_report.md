# Relative-context letter memory

This reruns the 18-sentence letter corpus using **local offsets around each character**, rather than absolute positions counted from the start of a sentence. Each character occurrence contributes centered windows with radii 1 through 5. A radius-2 window has two tokens on either side of the missing center, such as `<space> f _ x <space>`. Every radius is stored in the same arity-tagged sparse tensor memory. Letter codes are also derived from relative neighboring letters. Spaces remain explicit tokens. Seed: 20261109; 100 sparse matchings per window association.

## Exact requested cue

| Query | Longest radius with an exact stored local match | All stored answers there | Radius-2 tensor |
|---|---:|---|---|
| `he quick f_x runs` | 2 | `o` (four supporting fox sentences) | `o` |
| `the quick f_x runs` | 2 | `o` (same four sentences) | `o` |
| `the red f_x runs` | 5 | `o` (one supporting sentence) | `o` |

The first two complete sentences were not stored. Their radius-2 local window **was** stored, so this is local pattern reuse rather than recovery of a completely novel character pattern. The earlier absolute-position memory returned no letter for `he quick f_x runs` because removing the first `t` shifted all later positions and changed the sentence's arity.

As a broader edit check, the first character was deleted from every stored sentence. Five surviving letter positions were sampled per sentence, giving 90 radius-2 queries. The exact local index included the intended letter in **90/90**; the tensor's single readout exactly decoded it in **89/90**. These edits were outside the local cue window. Edits inside that window are not covered by this result.

## Sparse memory cost

| Radius | Associations | Occupied cells | Packed counter payload |
|---:|---:|---:|---:|
| 1 | 322 | 13,016 | 91,112 bytes |
| 2 | 286 | 120,608 | 1,085,472 bytes |
| 3 | 250 | 124,342 | 1,367,762 bytes |
| 4 | 214 | 106,984 | 1,390,792 bytes |
| 5 | 178 | 89,000 | 1,335,000 bytes |
| **Total** | **1,250** | **453,950** | **5,270,138 bytes** |

Only occupied sparse tensor coordinates are stored. The five-radius version uses about 5.27 MB of packed counter payload, excluding codebook, exact index, profiles, Python overhead, and temporaries. Radius 2 alone uses about 1.09 MB and suffices for the demonstrated leading-letter deletion; larger radii supply more discriminating context when it matches.

This is an edit-tolerant local associative memory, not a general spelling corrector or language model. Its exact return-all answers come from the local occurrence index; the tensor emits one letter.

## Reproduce

With NumPy installed and the earlier modules in the same directory:

```sh
python relative_letter_memory.py --corpus concept_space_corpus.txt --output relative_letter_results.json
```
