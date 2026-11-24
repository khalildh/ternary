# Sealed assistant-target validation

`scripts/stage1_assistant_validation.py` seals an assistant-only validation set
from the original held-out chat corpus. Selection and mask construction execute
in native Tern (`examples/seal_assistant_validation.tern`); Python handles
tokenizer interoperability, process invocation and independent metadata/mask
checks. This is evaluation data, explicitly forbidden from training.

The selector checks complete chat-role structure, deduplicates whole documents,
ranks eligible conversations by a fixed document SHA-256, and selects 128. Each
row contains an explicit BOS followed by up to512 source tokens; padding and
user/system/role tokens are masked. Assistant content and its closing END are
scored. Truncation retains the whole source document identity for exclusion.
Plain non-chat validation documents are ineligible, not corrupt training data.

The native language evaluator accepts an optional final `TARGET_MASK.npy`
argument. It computes the ordinary frozen full model, with original query,
RoPE/YaRN, grouping and window settings, and gathers only marked target losses.
Masked locations must contain zero loss. The scoring script verifies sealed
inputs and masks before calculating mean CE over supervised targets. Small
negative integer log-approximation losses are retained without clamping.

The local suite `build/stage1/assistant_validation_v1` is sealed at
`c1e71dcb07dd7e1355ed7c3e30a15def3f56be8b23d03c83fed5b39fbf672fd8`.
It has128 unique conversations and13,198 scored assistant targets, drawn from
1,511 eligible conversations. Its whole-document hashes have zero overlap with
the sealed assistant replay or the117-document language-retention suite. The
combined245 evaluation-document identities are excluded by the native-data
producer. This does not certify exclusion of semantic paraphrases.

Frozen native Metal evaluation, batch2, scored every target in each checkpoint:

| Checkpoint | Assistant-target CE |
| --- | ---: |
| Original full-vocabulary prepared model | 1.9555988488 |
| Calculator/sort selected step224 | 2.0528147825 |
| Expanded23-component step224 | 2.0538733121 |
| Six-update joint mechanics smoke | 2.0504940777 |
| Separate latest short-context base checkpoint | 1.9365540834 |

Each evaluation took8–13 seconds with at least42% system memory free. The final
row is a diagnostic from a different context profile without prepared skill
assets; it is not a selected replacement or donor. No weights were blended.
Results and resource receipts are retained under
`build/stage1/assistant_validation_eval/`.

These are teacher-forced token losses. They do not establish factual accuracy,
free-generation quality, learned skill routing or actor competence. The earlier
calculator/sort training improved its narrow task results while worsening this
assistant metric; later training must preserve these regressions for comparison.
Use this suite with the sealed ordinary-language retention and fixed generation
prompts, not as a standalone promotion criterion.

Focused checks cover native/interpreted sealing, exact ranking and truncation,
BOS/padding masks, independently computed masked/unmasked integer model losses,
and masked-only score accounting. The full pre-merge suite was skipped at the
user's instruction.
