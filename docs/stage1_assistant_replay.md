# Assistant-role chat replay

Corpus likelihood retention does not guarantee instruction following. The fixed
Stage1 prompt comparison found weak ordinary language in both original and
skill-trained checkpoints, including an expanded-checkpoint `Answer: 1` response
to a recursion request that the original answered with a factorial example.
This source supplies general assistant-reply supervision separately from verified
skill calls, grounded post-tool answers and unmasked pretraining replay.

```sh
uv run python -m scripts.stage1_assistant_replay SOURCE_CHAT_TEXT CORPUS_DIR EXPANDED_TOKENIZER RETENTION_MANIFEST OUT
```

The source is an existing `<|endoftext|>`-delimited **training** text file. By
default the harness starts at byte 200 MiB, discards the initial partial document,
and reads whole documents through a 12 MiB byte budget. It uses the original
177147-token HF tokenizer, verifies every old token identity against the expanded
tokenizer, and retains raw-byte and token offsets/hashes. The Python harness does
offline HF tokenization and provenance checks; Tern performs semantic selection
and creates the target masks.

The Tern builder accepts complete alternating user/assistant conversations with
an optional initial system turn. Nested/missing role boundaries, empty user or
assistant turns, missing closing END/EOT, duplicate documents and excluded hashes
are rejected. Mask 1 applies only to assistant content and its closing END;
user/system text, role markers and EOT have mask 0. These are **target-position**
masks, matching the trainer contract. No text, prefix spaces or framing tokens
are inserted. The output is `corpus/train.bin` (uint32 LE) and its one-byte-per-token
`train.mask.bin`.

Exclusions include every whole document retained for Stage1 language evaluation
and every complete document from the original mixed `valid.bin`. Exact fixed
evaluation prompt token phrases are also screened, with and without a leading
space. Semantic paraphrase exclusion is not certified. The source is existing chat
replay; individual answers are not independently fact-verified. Keep its ledger
category distinct from verified skill results.

## Local preparation, 2026-11-08

`build/stage1/assistant_replay_v1/` seals 1,552 complete conversations containing
1,999,972 original-vocabulary tokens and 1,648,321 supervised assistant targets.
Of 2,000 candidates, one had invalid role framing and 447 exceeded the whole-document
token budget. There were no accepted duplicate, excluded-document or exact-prompt
phrase matches. The exclusion set contains 3,823 distinct document hashes, including
all 117 Stage1 retained documents. Every accepted output token span/hash and mask
was checked against its source and the independent existing `phase0.sft_data`
reference. Preparation took 10.07 seconds on CPU with at least 68% memory free.

Manifest SHA-256:
`6f02d9c96748c4f80fe9f354741c63677bd73508d0bd25e45f92cf8773ad3921`.

The manifest pins the corrected v3 retention suite, original/expanded tokenizers,
raw source, accepted document lineage, Tern builder/mask sources and binaries, and
output train/mask hashes. A later training mixture must preserve these pins and
report both processed tokens and supervised targets. No training was launched by
this preparation, and no model improvement or checkpoint promotion is claimed.

Focused interpreter/native tests cover byte preservation, reference target masks,
whole-document exclusion, duplicate rejection, heldout phrases, invalid and empty
turns, unterminated suffixes, and refusal to overwrite existing output.
