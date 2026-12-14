# Selective memory introgression pilot

See [training with distant evidence](field_training.md) for learned admission and LoRA results.

Can next6-l8 recover facts from its 4,203,272-byte snapshot alone? This
experiment tests one admission rule, nearby repetition, and a temporary
transfer of selected key/value rows into the reader. It uses the existing
[streaming experiment](field_stream.md) weights and snapshots.

## Findings

Each score counts exact five-digit answers generated greedily in six tokens
(including a space). The protected reader has no archive or index argument.

| Input and question | Original field | Random retention | Protected KV | Wrong selection | Text replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4,000,000 standard | 0/32 | 3/32 | 32/32 | 0/32 | 32/32 |
| 4,194,304 standard | 0/32 | 0/32 | 32/32 | 0/32 | 32/32 |
| 4,000,000 shorter | 0/32 | 3/32 | 32/32 | 0/32 | 32/32 |
| Fresh 32,768 repeated | 0/12 | 1/12 | 12/12 | 0/12 | 12/12 |
| Fresh 32,768 single | 0/12 | 0/12 | 0/12 | 0/12 | 0/12 |

[Metrics and hashes](results/field_stream/introgression.json) include matches
where the selected span overlaps the target and separate exact answer counts.

The 4M results reuse the previous full-model forward pass and rescan its input
once per frozen snapshot for selection. Those questions were already known
when the policy was designed. Both lengths use the same 32 repeated facts.
The fresh run ingested a new 32K stream through all 12 layers with different
names and numbers. Twelve statements appear twice nearby, twelve only once.
All questions still share exact words with their target. Random retention
uses the same number of slots, with one deterministic seed.

The admission rule works well for these deliberately repeated records. It
misses the single mentions. The text replay control ties the KV transfer
on every group. We have no evidence that the transfer itself improves over
retaining the same text. These results do not establish semantic recall,
general long-context reasoning or learning in the model weights.

## Method

1. Before reading questions or answer labels, find contiguous token runs
   of at least eight tokens repeated with a gap inside a 32-token window.
   Require at least five distinct IDs. Rank by length plus distinct count,
   breaking ties in favor of more recent spans. Keep at most 2,040 windows
   ending at the second occurrence. The heap and chunk overlap are bounded.
2. For snapshots of at most 2^26 tokens, each sum of signed, bounded QKV
   values fits in a signed 48-bit word. Packing the 147,456 sums frees
   294,912 bytes. The snapshot stores up to 65,280 original token IDs plus
   positions and format tags there. A negative length prevents a normal
   decoder from resuming a frozen snapshot. The builder checks byte-exact
   recovery of the original state via `introgression.unpack`.
3. Search these protected slots in memory by longest common contiguous
   phrase of at least three IDs. The newest wins ties. With no match the
   original field answers. A match runs the selected 32 IDs once through
   the model behind the anchor and eight wells. Their KV rows temporarily
   take the 32 recent positions. The question then sees the usual 41-row
   prefix. Each question starts from the same snapshot.
4. The wrong-selection control uses the preceding question to pick a donor.
   Replay feeds the selected IDs as text after the intact field instead.
   The baseline simply disables promotion in the same binary.

This is retrieval over verbatim snippets inside the fixed snapshot. The
centroid-only field still scored zero. The byte limit applies to stored
history, excluding model weights, execution scratch, the selection pass
and the original input used at build time. Treat the snapshots as sensitive.

## Reproduce

Use the pinned weights, MODEL, RUN and BIN from the streaming experiment.
RUN must contain the pilot's input, cases, model.bin and original states.
Use a fresh output directory for each command.

```sh
bash scripts/research/field_cpu/build.sh "$BIN"
export LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
TRIAL=scripts.research.field_cpu.intro_trial
for n in 4000000 4194304; do
    python -m "$TRIAL" evaluate "$MODEL" "$RUN/model.bin" "$BIN/protected" \
        "$RUN" "$n" "/tmp/run$n"
done
python -m "$TRIAL" evaluate "$MODEL" "$RUN/model.bin" "$BIN/protected" \
    "$RUN" 4000000 /tmp/short --short
python -m "$TRIAL" prepare "$MODEL" "$BIN/libternfield.so" "$RUN/input.i32" /tmp/hold
python -m "$TRIAL" evaluate "$MODEL" "$RUN/model.bin" "$BIN/protected" \
    /tmp/hold 32768 /tmp/fresh
TERN_FIELD_MODEL="$MODEL" TERN_PROTECTED_BIN="$BIN" TERN_REAL_CKPT=1 \
    python -m pytest -n0 -q tests/test_introgression.py tests/test_field_stream.py
```

For a standalone read, only the weights, frozen snapshot and digit-free
tokenized questions are needed.

```sh
"$BIN/protected" "$RUN/model.bin" /tmp/run4000000/protected /tmp/run4000000/questions overlay
```
