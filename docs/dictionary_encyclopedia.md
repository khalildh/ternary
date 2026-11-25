# A dictionary model with a compiled mini-encyclopedia

The trained [dictionary model](dictionary_policy.md) now has 50 short authored
encyclopedia articles and 50 alternate article titles alongside its original
50 definitions. These are educational fixture articles, covering science,
mathematics, computing, and research methods. The texts and aliases are reviewable
in `examples/wire/encyclopedia50.jsonl`.

All 150 lookup keys resolve to 100 unique content bodies. Internal article keys
use the ordinary-token prefix `encyclopedia `, preserving the existing plain-word
definitions. Alternate titles share one compiled body rather than duplicating its
output circuit. The token protocol, vocabulary, and four special-token IDs stay
the same. The articles' token sequences are encoded in compiled trit connections;
the native GPU runner performs matching and emission without a host content lookup.

The initial expanded bundle retains every learned model parameter from the
dictionary checkpoint. A separate mixed-policy fine-tune then teaches article
calls while replaying dictionary calls. The transformer remains D768/L12 with
integer execution, ternary embeddings, and the grouped head.

## What was measured

| Check | Result |
|---|---|
| Compiled/reference CPU checks | 150 known keys and five missing keys exact |
| Full-model GPU supplied-key retrieval | 50 articles, ten aliases, four missing keys exact |
| Frozen dictionary comparison | All 26 generated token traces bit-identical to the previous model |
| Held-out primary article titles | 0/20 frozen → 9/20 after fine-tuning |
| Held-out alternate titles | 0/10 frozen → 2/10 after fine-tuning |
| Training-title controls | 0/6 frozen → 6/6 after fine-tuning |
| Original dictionary benchmark after fine-tuning | 9/20 original test prompts and 6/6 training controls, unchanged scores |

Every article-output token in the supplied-key GPU controls was marked as forced
by the circuit. Every force/silence decision in the free-running comparisons
agreed with the independent spec. Supplied-key controls test execution and are
kept separate from model-selected-call scores.

The fine-tune processed 524,288 tokens in 1,024 updates, seed 7, with batch 2 ×
sequence 256, a 2 GB GC target, activation recomputation, and checkpoints/resume
states every 128 updates. The predetermined final checkpoint was evaluated, with
no selection by test score. Its final-batch loss was 0.0658 and validation loss
was 0.2535. The GPU phase used an exclusive slot and a 25% free-memory guard.

The result establishes compiled article storage and exact retrieval, with partial
learned title selection. For example, the trained model sometimes requests
`encyclopedia electrical circuits` for a question about compiled circuits, or
requests a missing key such as `encyclopedia neural phases` for lunar phases.
Some missing-key responses are followed by repeated protocol tokens until the
generation limit. Full raw traces are retained; the query command renders the
first lookup result and its actual selected title.

This is a 50-article, one-seed pilot. It does not establish large-encyclopedia
scaling, arbitrary question routing, or synthesis across articles.

## Data boundary

Article families are split before policy data generation: 35 training articles,
five validation articles, and ten test articles. Every alternate title stays in
its article's split. The test set has two questions per primary title and one
question per alternate title. Six controls cover three training articles.
Question wording is shared with training, isolating transfer to new lookup keys.

Training has 560 documents: 280 dictionary examples and 280 article examples,
30,621 unique stored tokens total. Validation has 30 documents and 1,936 tokens.
Calls and the final assistant closer are supervised; every compiled content
token and tool closer has zero mask. The original dictionary split is replayed,
but article text and title tokens can expose its old held-out words. Consequently
its post-fine-tune score is a retention comparison, not a new unseen-word result.

The article keys span two to five base tokens. The longest article has 72 tokens.
Generation capacity is derived from the longest content/key rather than using
the earlier 40-token limit, and native skill capacity is 512 positions.
The source circuit has 6,902 wires, 6,498 ReGLUs, eight fixed attention heads and
13 levels. Serialization lifts large attention coefficients into trit operations,
giving 6,990 wires, 6,579 operations and 39 native levels. The dictionary artifact
occupies 31,875,520 bytes, including the generic vocabulary feature table.

## Use the saved model

The measured local package is
`/Volumes/PRO-G40/Code/ternary/build/dictionary_encyclopedia_20261108/`.
It contains `model/`, `compiled/`, `artifacts/`, `evaluate`, `experiment.json`,
`snapshot.json`, source content and result reports. Model and graph hashes are
verified against the tested files. Its compiled-weight reference resolves within
the package, so it does not depend on the old experiment worktree.

```sh
ENCY_PACKAGE=/absolute/path/to/dictionary_encyclopedia_20261108

uv run python -m scripts.research_dictionary.encyclopedia ask \
  --step "$ENCY_PACKAGE/model" --out "$ENCY_PACKAGE" --label solar-query \
  --question 'Look up solar system in the encyclopedia.'

uv run python -m scripts.research_dictionary.encyclopedia ask \
  --step "$ENCY_PACKAGE/model" --out "$ENCY_PACKAGE" --label cat-query \
  --question 'Define cat.'
```

Both questions completed on the full native GPU model in the experiment. The
first returned the complete Solar System article; the second returned
`a small domesticated animal with whiskers`. The command renders actual sampled
tokens and reports the actual selected title, including when it is wrong.
Use a fresh label per query to retain previous reports.

## Reproduce

Use the trained dictionary checkpoint as the source and coordinate exclusive GPU
access. The source must be dictionary-only; other skill sets are rejected before
output is written.

```sh
uv run python -m scripts.research_dictionary.encyclopedia prepare \
  --step /absolute/path/to/dictionary-policy/tuned-final/step_01024 \
  --out build/dictionary-encyclopedia

uv run python -m scripts.research_dictionary.encyclopedia retrieval-control \
  --step build/dictionary-encyclopedia/prepared/step_01024 \
  --out build/dictionary-encyclopedia --label retrieval-control

uv run python -m scripts.research_dictionary.encyclopedia evaluate \
  --step build/dictionary-encyclopedia/prepared/step_01024 \
  --out build/dictionary-encyclopedia --label encyclopedia-frozen

TERN_DEVICE=gpu TERN_GC_MAX_MB=2048 TERN_GC_GROWTH=2 \
  build/dictionary-encyclopedia/train train build/dictionary-encyclopedia/tuned \
  from=build/dictionary-encyclopedia/prepared/step_01024 \
  data=build/dictionary-encyclopedia/dataset tokens=524288 batch=2 seq=256 \
  lr=268435 sched=wsd warmup_tokens=8192 decay=0.2 seed=7 etrit=1 \
  layer_recompute=1 ckpt_every=128 eval_tokens=512 resume_dir=1

uv run python -m scripts.research_dictionary.encyclopedia evaluate \
  --step build/dictionary-encyclopedia/tuned/step_01024 \
  --out build/dictionary-encyclopedia --label encyclopedia-trained

uv run python -m scripts.research_dictionary.encyclopedia regression \
  --step build/dictionary-encyclopedia/tuned/step_01024 \
  --out build/dictionary-encyclopedia --label dictionary-trained

uv run python -m scripts.research_dictionary.encyclopedia publish \
  --step build/dictionary-encyclopedia/tuned/step_01024 \
  --out build/dictionary-encyclopedia --snapshot /absolute/path/to/new-package

uv run pytest -q -n0 tests/test_dictionary_tool.py tests/test_encyclopedia.py
```

Python remains offline tokenizer/reference/process and display glue. Circuit
construction and native model/skill execution are in Tern. This dictionary-only
model uses vocabulary 177,876 and dictionary IDs 177147..177150. Integrating the
content into an all-skills checkpoint requires assigning its own tool block and
re-exporting for that vocabulary; these artifact IDs must not be reused blindly.
