# TinyStories test of rolling N-way sparse memory

## Question and setup

Can the rolling-context sparse tensor from the small patterned-corpus experiment predict and generate tokens in held-out TinyStories? This probe uses the [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories), requesting revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`. It uses the first 48, 192, or 768 training stories and the first 12 separate validation stories. The first 64 GPT-2 tokenizer pieces of each story are used for the main test. The GPT-2 tokenizer revision is pinned in the script; no pretrained language-model weights are used.

The model learns a sparse signed code with **five active trits** per observed token. Each training next-token association writes one rolling-state code, one or two recent-token codes, and a target-token code into separate 3-way and 4-way sparse tensor partitions. Eight seeded sparse matchings are used unless a result name says `m20`. The tensor ranks only token pieces seen during training. An unseen target is counted wrong; unseen cue pieces have zero codes. Neither a complete story node nor an exact context-count index is used by the tensor predictor.

For comparison, the same train tokens also make unigram, bigram, and trigram count predictors. The trigram uses the previous two pieces; count ties use unigram frequency. A **fixed-context tensor control** replaces the rolling-state role with the same fixed five-trit code in every write and query while keeping the local roles, arity, and matchings. This isolates whether the changing rolling cue helps.

For every main held-out run, 120 positions from the same 12 validation stories are selected with query seed `20261109`, at token positions 4–63. The model seeds `20261109`, `20261110`, and `20261111` are repeated for the 48- and 192-story width-64 runs. The reported counts below are top-one correct out of 120; positions from one story are correlated, so 120 is not an independent-story sample size.

![Held-out and stored-prompt accuracy](tinystories_probe_graph.png)

## Held-out next-token prediction

| Training stories | Width | Rolling 3-way | Rolling 4-way | Fixed-context 4-way | Bigram | Trigram | Target OOV | Packed rolling tensor + codebook |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 | 64 | 30 | 26 | 32 | 48 | 39 | 14 | 1.32 MB |
| 192 | 64 | 27 | 28 | 35 | 47 | 41 | 9 | 4.42 MB |
| 768 | 64 | 26 | 37 | 34 | 48 | 43 | 4 | 12.33 MB |
| 48 | 256 | 34 | 25 | 35 | 48 | 39 | 14 | 1.50 MB |
| 768 | 256 | 34 | 39 | 43 | 48 | 43 | 4 | 20.39 MB |

The three width-64 seeds gave rolling-4-way top-one counts of **26, 24, 24** at 48 stories and **28, 25, 30** at 192 stories. The corresponding fixed-context 4-way counts were **32, 30, 28** and **35, 33, 35**. The bigram got 48 and 47 in every respective seed, because the query positions and count tables did not change. At 768 stories, the rolling cue beats its fixed-context control at width 64 by 37 to 34, but loses at width 256 by 39 to 43. There is no consistent held-out benefit from the rolling role in these runs.

Some queries cannot be answered with the training vocabulary: with 48 stories, 14 targets are unseen and 25 queries have an unseen recent cue piece. The 4-way tensor has zero scores for exactly those 25 queries. With 768 stories, the corresponding counts fall to 4 and 6, yet the bigram remains better. Extra data reduces vocabulary misses but does not close the ranking gap.

## Storage and generalization

To test recall of stored associations, the same 120 positions were sampled from the **first 48 training stories** for every load. Their prompts are therefore held fixed as the training set grows.

| Training stories | Width | Rolling 4-way on stored prompts | Fixed-context 4-way | Trigram counts |
|---:|---:|---:|---:|---:|
| 48 | 64 | 92/120 | 34/120 | 85/120 |
| 192 | 64 | 64/120 | 22/120 | 78/120 |
| 768 | 64 | 32/120 | 26/120 | 66/120 |
| 768 | 256 | 82/120 | 32/120 | 66/120 |

The rolling role is highly effective as a **stored-prefix discriminator** at low load. As more associations share the width-64 tensor, recall of the same old prompts falls sharply. Width 256 restores much of that recall at 768 stories, from 32 to 82, but raises held-out top-one accuracy only from 37 to 39. This separates an interference/capacity problem from the failure to generalize to new stories.

## Later positions and more matchings

With the first 256 pieces of each story available for training, another 120 validation positions were sampled from positions 128–255. Eleven of the 12 validation stories contributed positions. These are a different set of target positions than the early-prefix test, so the table is a harder later-position probe rather than a controlled estimate of the effect of context length alone.

| Training stories | Width | Matchings | Rolling 4-way | Fixed-context 4-way | Bigram |
|---:|---:|---:|---:|---:|---:|
| 48 | 64 | 8 | 0/120 | 9/120 | 22/120 |
| 48 | 256 | 8 | 2/120 | 14/120 | 22/120 |
| 192 | 64 | 8 | 8/120 | 11/120 | 24/120 |
| 48 | 64 | 20 | 2/120 | 8/120 | 22/120 |

The width-64 rolling 4-way tensor still got **98/120** on sampled later positions from its own 48 training stories. Its held-out later-position score was **0/120**. Increasing width, training stories, or matchings did not remove this gap in the runs above. The 48-story later-position test has 17 unseen target pieces and 30 queries with an unseen recent cue; the 192-story run reduces these to 6 and 13. All-zero tensor score queries equal the recent-cue OOV count. The failure on the remaining scored queries is therefore not explained only by missing vocabulary.

## Greedy continuation examples

From the held-out prompt `Once upon a time, in a big`, the 48-story width-64 4-way tensor generated `, there was a little boy named Tim. Tim loved to play with her best sun cameL gray` in 20 greedy tokens. With 768 stories and width 256, it generated `, there was a little girl named Lily. She was very excited and he was a blast job.` The actual continuation begins with a forest and a rhinoceros. The generated text shows familiar story patterns but also repetition, broken joins, and weak prompt grounding. These are illustrative greedy samples, not a fluency score; the full sampled outputs are in the generation JSON files.

## Interpretation and limits

This architecture stores and retrieves many training associations, but the rolling code behaves more like a discriminative key for seen prefixes than a useful generalizer to unseen TinyStories contexts. The fixed-context control often does better on held-out prefixes, while the bigram count baseline is stronger throughout the main test. The poor later-position result may reflect the compressed five-trit state, repeated position rotations, tensor interference, and the small training sample; this experiment does not isolate their individual contributions.

The samples use the first rows, not a random draw from all TinyStories. Training is limited to 48–768 stories, and every accuracy result uses only 120 token positions. Packed byte counts include sparse tensor arrays and code vectors, but exclude Python object overhead, tokenizer files, cached text, and runtime allocations. The sparse read scans occupied cells, so work is bounded by context length at fixed memory size but **grows with training size**. The dataset API revision is requested and a SHA-256 of the returned sample is saved in each result; compare that hash when rerunning.

## Reproduce

From this directory, install `requirements.txt` and run:

```sh
python tinystories_probe.py --sample-cache work/tinystories_sample.json \
  --tokenizer-cache work/hf_cache --output work/tinystories_width64_results.json
python tinystories_probe.py --sample-cache work/tinystories_sample_768.json \
  --tokenizer-cache work/hf_cache --output work/tinystories_768train_width256_results.json \
  --train-stories 768 --width 256
python tinystories_probe.py --sample-cache work/tinystories_sample_768.json \
  --tokenizer-cache work/hf_cache --output work/tinystories_768train_in_sample_width256_results.json \
  --train-stories 768 --width 256 --eval-split train --eval-story-limit 48
python plot_tinystories_probe.py --output work/tinystories_probe_graph.png
```

The script caches the downloaded text under ignored `work/`. The committed JSON snapshots include sample hashes, row IDs, settings, query rankings, coverage, nonzero-score diagnostics, storage counts, and illustrative predictions. The graph script checks that each load in the main comparison uses identical query positions.
