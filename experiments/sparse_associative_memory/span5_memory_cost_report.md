# Cost of repeating every span write

The original up-to-five-character span run stored 1,610 span occurrences with **100 sparse matchings each**. That created 805,000 attempted cell writes and 502,030 occupied cells, using 4,853,847 bytes of packed coordinate-plus-counter payload. For 18 short sentences, this is a large overhead; sparse storage does not by itself guarantee compact storage.

I rebuilt the same memory with 1, 5, 20, and 100 matchings. The same 125 seeded queries were used at every setting (25 sampled from each span length). A query was counted as successful when the tensor's single decoded letter was among the exact stored answers for that cue. The exact answer index was held constant.

| Matchings per span | Occupied cells | Packed tensor payload | Tensor answer in stored answers |
|---:|---:|---:|---:|
| 1 | 7,881 | 70,339 bytes | 94/125 |
| 5 | 36,456 | 330,407 bytes | 114/125 |
| 20 | 127,088 | 1,182,022 bytes | 115/125 |
| 100 | 502,030 | 4,853,847 bytes | 116/125 |

The specific `he quick f_x runs` query still decoded `o` from the `fox` span at **every** tested setting. The jump from five to 100 matchings added only two successes in this sample while multiplying packed tensor payload by about 14.7. Five matchings are a reasonable choice for this toy corpus, but this does not establish their adequacy for larger or noisier data.

One-character spans were the hardest: at five matchings, only 17/25 sampled queries returned a stored answer. Repetition cannot remove genuine ambiguity and can compound interference from similar learned character codes.

Payload figures omit the exact span index, codebook, Python object overhead, and temporary build memory. The 100-matching experiment should not be read as a minimal or optimized encoding of these 18 sentences. A compact span table or trie could be substantially smaller if the goal is exact retrieval without tensor-style noisy-cue behavior.

## Reproduce

```sh
python span5_memory_sweep.py --corpus concept_space_corpus.txt --output span5_memory_sweep_results.json
```
