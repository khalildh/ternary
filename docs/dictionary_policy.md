# Learning dictionary calls on held-out words

This extends the [standalone 50-word circuit](dictionary_weights.md) into a
registered token-stream skill coupled to the full native GPU transformer decoder.
The experiment asks whether policy fine-tuning on some dictionary keys transfers
to different keys whose definitions remain available in the compiled weights.
The follow-up [dictionary and mini-encyclopedia](dictionary_encyclopedia.md) retains
these definitions and adds article bodies, alternate titles and a direct query command.

The base is the existing `runs/next6-l8/step_03973`: D768, 12 layers, trit
embeddings and grouped head. Vocabulary preparation adds four dictionary tokens
and group-alignment padding; the resulting vocabulary is 177,876, in 244 groups.
The transformer executes at every input and generated position. The dictionary
graph and priority/permission readout execute on Metal alongside it, and sampled
tokens feed back on the GPU.

The transformer uses causal multi-head dot-product attention with integer
softmax, eight heads per layer: 60 of the 96 heads have a 512-token local window,
and 36 are global. This checkpoint uses RoPE/YaRN and quantized queries/keys/values.
The dictionary has separate fixed heads (`last_mark`, `last_call`, `key0`,
`answer`) for exact protocol/position selection. Those compiled heads do not
learn which word the model should request.

## Data and evaluation boundary

The 50 entries are divided into 35 training keys, five validation keys, and ten
test keys. Training has 280 documents (eight questions per training key), totaling
6,287 tokens. Only the chosen call and final assistant end token are supervised;
the definition and dictionary closer forced by the circuit have zero mask.
The ten unique validation documents are repeated three times (636 stored tokens)
to fill the native trainer's complete windows; this adds no validation keys.

The ten test keys are apple, attention, binary, catalog, ephemeral, forest,
integer, queue, ternary, and trie. Those whole-word strings are checked absent
from the complete training documents, including forced definitions. This is
absence from this policy corpus, not from the base model's pretraining.

Evaluation supplies only BOS, the user question, and the assistant role. It does
not supply any call token, query argument, or expected definition. Each of the ten
test keys receives two question templates also used in training, so this tests
key generalization rather than new question wording. Six prompts on three
training keys are controls. Exact call and complete episode scores are separate.
Every native force/silence decision is checked against the independent spec.
All 50 keys are single tokens under this checkpoint's large vocabulary. The
circuit supports up to eight key tokens and has synthetic multi-token tests, but
this policy experiment does not establish transfer to multi-token article titles.

Before policy training, the full native model made **0/20 exact test calls** and
**0/6 training-key control calls**. A separately labeled supplied-call integration
control returned `lasting for a very short time` for ephemeral on the full model.
That control establishes the execution path, not learned call selection.

## Result: protocol transfer, incomplete key transfer

After the fixed 262,144-token pilot, exact test calls and complete test episodes
improved from **0/20 to 9/20 (45%)**. The six training-key controls improved from
0/6 to 6/6. All 26 trained-model generations used a well-formed dictionary call,
but 11 test prompts requested another entry. All issued calls received exactly
the requested entry's compiled definition; every native force/silence decision
matched the spec. The call tokens themselves were model-selected, not forced.

| Test key | `Define KEY.` requested | `What does KEY mean?` requested |
|---|---|---|
| apple | language | language |
| attention | attention | weights |
| binary | binary | binary |
| catalog | catalog | catalog |
| ephemeral | kernel | kernel |
| forest | forest | forest |
| integer | integer | integer |
| queue | query | query |
| ternary | kernel | kernel |
| trie | lookup | function |

The observed failure is argument selection: for example, a request to define
ephemeral produces a call for kernel and receives kernel's exact definition.
This test does not establish the internal reason for those substitutions.
Training controls cover only act/action/actor, not all 35 training keys.

The predeclared changed-definition control for ephemeral also called kernel, so
it did not exercise the changed entry. A separately labeled **posthoc execution
control** changed binary's compiled definition to `a definition changed only in
the compiled dictionary`. With the same trained checkpoint and no retraining,
both binary questions returned that changed text exactly. That control supports
the compiled-data execution path; it does not increase the held-out score.

Training completed 1,024 integer GPU updates on the full D768/L12 model, with
final-batch training loss 0.0255 and validation loss 0.705. The final checkpoint
was selected in advance rather than by test performance. This result supports
learning the lookup protocol and some transfer to held-out keys, while reliable
argument selection remains unresolved. It does not establish encyclopedia-scale
storage, multi-token title transfer, or reasoning from retrieved articles.

## Reproduction

Run from the dictionary-policy worktree, with exclusive GPU access. Supply the
absolute path to the existing checkpoint; ignored `runs/` directories are not
copied into new worktrees.

```sh
uv run python -m scripts.research_dictionary.policy prepare \
  --step /absolute/path/to/next6-l8/step_03973 --out build/dictionary-policy

uv run python -m scripts.research_dictionary.policy evaluate \
  --step build/dictionary-policy/prepared/step_00000 \
  --out build/dictionary-policy --label baseline

TERN_DEVICE=gpu TERN_GC_MAX_MB=2048 TERN_GC_GROWTH=2 \
  build/dictionary-policy/train train build/dictionary-policy/tuned-final \
  from=build/dictionary-policy/prepared/step_00000 \
  data=build/dictionary-policy/dataset tokens=262144 batch=2 seq=128 \
  lr=268435 sched=wsd warmup_tokens=8192 decay=0.2 seed=7 etrit=1 \
  layer_recompute=1 ckpt_every=256 eval_tokens=256 resume_dir=1

uv run python -m scripts.research_dictionary.policy evaluate \
  --step build/dictionary-policy/tuned-final/step_01024 \
  --out build/dictionary-policy --label trained

uv run python -m scripts.research_dictionary.policy counterfactual \
  --step build/dictionary-policy/tuned-final/step_01024 \
  --out build/dictionary-policy

# Explicitly posthoc: a successful-key execution control, not another test score.
uv run python -m scripts.research_dictionary.policy counterfactual \
  --step build/dictionary-policy/tuned-final/step_01024 \
  --out build/dictionary-policy --counter-word binary

uv run pytest -q -n0 tests/test_dictionary_tool.py
```

The changed-dictionary controls recompile one definition while using the same
trained model checkpoint and questions. They score the changed expected definition
and verify every forced token against that new dictionary spec. The model is not
retrained for either control.

All model parameters are eligible for the existing integer fine-tuning update;
the compiled dictionary weights remain frozen. Processed training tokens include
prompts and forced text: they are not a count of distinct supervised examples.
The intended final checkpoint is fixed before held-out scoring. This is one
small-domain pilot with one seed, not a general language or reasoning benchmark.

Two initial one-million-token attempts were interrupted before checkpointing when
free memory crossed the repository's 25% floor. A shorter checkpointed pilot was
chosen for resource reasons before trained held-out scoring. The other GPU work
must be coordinated: the tighter heap cap does not make concurrent heavy GPU jobs
safe. Result JSON, exact token traces, native dispatch logs, corpus hashes, and
checkpoints remain in the ignored experiment output directory.
