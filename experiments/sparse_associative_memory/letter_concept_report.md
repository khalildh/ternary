# Letter-token concept-space experiment

I reran the 18-sentence concept-space corpus with **letters as tokens**. Spaces are retained as a distinct `<space>` token so word boundaries are not erased; punctuation is ignored. Each sentence contributes every prefix of length 2 or more to one arity-tagged sparse tensor store. Letter codes are derived from observed positions and surrounding letters using the same width-64, five-active-trit projection as the word experiment. Seed: 20261109; 100 sparse matchings per prefix association.

## Results

| Measure | Letter tokens | Earlier word tokens |
|---|---:|---:|
| Token occurrences | 358 | 72 |
| Vocabulary | 26 | 22 |
| Prefix associations | 340 | 54 |
| Occupied tensor cells | 139,343 | 4,679 |
| Packed tensor counter payload | 2,333,085 bytes | 36,427 bytes |

This is **sparse storage** in both cases. The letter version costs about 64 times as much tensor payload because it writes many more and longer prefixes, not because it allocates a dense tensor. These payload figures exclude the exact sentence index, concept profiles, Python objects, and temporary arrays.

For every observed full sentence, each letter was omitted in turn and the other letters were used as cues. The tensor exactly recovered **358/358** missing letters. Example: `the red f_x runs` returned `o`. Shorter-prefix samples varied: 14/18 for arity 5 and 17/18 for arity 8; the exact index retained all stored answers.

The unseen combination `the quick f_x runs` was not in the corpus. Its exact index had no answer, and the tensor did not decode a letter. A simple context-profile ranking put the intended `o` fifth. Thus the excellent stored-sentence recall does not show that the letter-level memory can generalize to new text. The corpus is deliberately small and repetitive.

At letter level, the context profile mostly reflects spelling and character position. It does not directly capture the word-level `fox`/`wolf` relationship from the previous experiment. A useful next design would represent **both** levels, linking letter spans to word occurrences rather than replacing words entirely.

## Reproduce

With NumPy installed and the earlier modules in the same directory:

```sh
python letter_concept_memory.py --corpus concept_space_corpus.txt --output letter_concept_results.json
```
