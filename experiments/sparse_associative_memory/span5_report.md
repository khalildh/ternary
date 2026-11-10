# All character spans through length five

I enumerated **every contiguous span of 1–5 characters at every starting position** in the same 18-sentence corpus. Spaces were retained as ordinary characters; the input was not split into words. Each span occurrence was recorded with its sentence, start position, and immediate left and right neighbors. A sparse ternary association of `(left neighbor, span characters..., right neighbor)` was written to one arity-tagged memory for each occurrence. Width 64, five active signed trits, 100 sparse matchings per association, seed 20261109.

The corpus contained 358 character occurrences, yielding **1,610 span occurrences** and **560 distinct spans**. The materialized memory occupied 502,030 sparse cells across span lengths 1–5 and used **4,853,847 bytes** of packed coordinate-plus-int32-counter payload. That excludes the exact occurrence index, codebook, Python overhead, and build temporaries. No dense tensor was allocated.

## Recurring units

The span `fox` occurred in four sentences. Its immediate neighbors were spaces on both sides in all four. The pieces `fo` and `ox` also occurred four times each, but neither had spaces on both sides. This yields a simple boundary-evidence distinction **without pre-splitting words**. The same analysis surfaced `the` (18 occurrences), `wolf` (4), `star` (2), and `quick` (2) as complete spans with boundary evidence. The scoring uses spaces as observed evidence; it is not proof that the memory has independently discovered a linguistic definition of a word.

| Gap cue | Retrieved letter | Boundary-supported span |
|---|---|---|
| `he quick f_x runs` | `o` | `fox` |
| `the red w_lf runs` | `o` | `wolf` |
| `the bright st_r shines` | `a` | `star` |
| `the qu_ck fox jumps` | `i` | `quick` |
| `the white ra_bit hops` | `b` | none at length ≤5 |

For `rabbit`, the whole six-letter span is outside this experiment's limit. The memory still recovered `b` from overlapping five-letter pieces such as `abbit`. For the tested gaps, the exact span index and the tensor readout supported the displayed letters. Overlapping spans supply correlated evidence, so the summed votes in the JSON file are **not calibrated probabilities**.

This experiment establishes a concrete letter-to-span bridge: multi-letter units and word-length spans can be selected from all contiguous character fragments using recurrence and neighboring context. It does not establish open-ended word discovery, semantic generalization, or broad spelling-correction accuracy.

## Reproduce

With NumPy installed and the previous experiment modules in the same directory:

```sh
python span5_memory.py --corpus concept_space_corpus.txt --output span5_results.json
```
