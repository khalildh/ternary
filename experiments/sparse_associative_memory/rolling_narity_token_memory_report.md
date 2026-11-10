# Rolling context integrated into N-way sparse memory

The previous 4,096-token timing used a separate sparse Hebbian next-token memory. This experiment **actually feeds the rolling state into an N-way sparse tensor**. For each training prediction, the association roles are:

`(five-trit code of the full rolling context, one to three recent token codes, next-token code)`.

That creates arity-3, arity-4, and arity-5 tensor partitions. The context state is updated incrementally from all prior tokens, then compressed to five signed active trits before a tensor write or read. The recent token roles retain their own five-trit codes. This is a variable-arity cue with a compressed full-history role, not an explicit full-context tuple. No exact context-count index is queried.

I excluded any local token window that literally covered an entire training sentence; 13 such candidate writes were skipped in this corpus. The rolling code can still contain information about the sentence prefix. The model does not establish that original sentences are unrecoverable.

## Held-out next-token prediction

The same eight `fox`/`wolf` sentences were left out one at a time. Codes and tensor cells were rebuilt from the other 17 sentences for each fold, under three seeds. The input was the held-out three-token prefix; the target was its verb. These are **24 seed-fold predictions** per setting.

| Width | Recent token cue roles | Tensor arity | Correct verb top one | Correct verb top three |
|---:|---:|---:|---:|---:|
| 64 | 1 | 3 | 7/24 | 21/24 |
| 64 | 2 | 4 | 8/24 | 22/24 |
| 64 | 3 | 5 | 0/24 | 0/24 |
| 256 | 1 | 3 | 7/24 | 21/24 |
| 256 | 2 | 4 | 13/24 | 23/24 |
| 256 | 3 | 5 | 0/24 | 0/24 |

The arity-5 failure matters: these toy `fox`/`wolf` sentences have only four tokenizer pieces. Their literal four-token sentence associations were excluded, so the arity-5 partition learned only from the few five-piece `hare` and `moon` sentences. It is not evidence that higher arity is generally worse. The arity-4 result is encouraging but the sample is tiny; this run has no matched local-only tensor ablation, so improvement cannot be attributed specifically to the rolling role.

## Context-length work

The timing benchmark trained on all 18 toy sentences, used the **arity-4** partition (rolling role + two recent tokens + next token), and warmed the rolling state with synthetic repeated token IDs. It then measured 100 successive predict-and-append steps in each of three repetitions.

| Width | 16-token initial context | 4,096-token initial context | Packed tensor + code arrays |
|---:|---:|---:|---:|
| 64 | 0.157 ms/step | 0.105 ms/step | 52,000 bytes |
| 256 | 0.278 ms/step | 0.293 ms/step | 55,745 bytes |

The time per step did not grow with the starting context length in this local Python measurement. This follows from bounded work **at a fixed trained memory size**: fixed-width rolling update, a two-token local cue, and a fixed arity-4 tensor scan. A larger training corpus could create more tensor cells and make that scan slower. The byte figures are packed array/code payload estimates; they exclude Python overhead, tokenizer files, and the corpus. The benchmark does **not** test whether a 4,096-token history is accurately remembered or used for natural-language prediction. Compressing the rolling state into five trits may lose important long-range detail, and the position rotation repeats after one vector-width cycle.

## Reproduce

With NumPy, Matplotlib, and Hugging Face Transformers installed:

```sh
python rolling_narity_token_memory.py --corpus concept_space_corpus.txt --output rolling_narity_token_memory_results.json --cache-dir ./hf_cache --width 64
python rolling_narity_token_memory.py --corpus concept_space_corpus.txt --output rolling_narity_token_memory_w256_results.json --cache-dir ./hf_cache --width 256
python plot_rolling_narity.py --width64 rolling_narity_token_memory_results.json --width256 rolling_narity_token_memory_w256_results.json --output rolling_narity_token_memory_graph.png
```

The script imports the sparse-tensor and rolling-state helpers saved alongside it. JSON results include each held-out query ranking, partition sizes, seeds, skipped writes, and timing measurements.
