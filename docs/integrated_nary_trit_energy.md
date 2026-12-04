# Integer and trit n-ary energy with sparse cells

The earlier [continuous-energy integration](integrated_nary_energy.md) trained float angles and gains in Tern. This version trains and reads an **integer-only signed-product energy** while retaining the same signed sparse tensor. The [Tern program](../examples/integrated_nary_trit_energy.tern) uses no float values, trigonometric functions, or float optimizer. Python only invokes the Tern compiler. The run has two evaluations: a [controlled five/eight-role split](../examples/integrated_nary_trit_energy_results.txt) and the [saved original eight-role cues](../examples/integrated_nary_trit_original_results.txt).

## Integer model

Each candidate factor is a product of role values in `{−1,+1}`. An included binary role contributes `+1` for bit 0 or `−1` for bit 1; an excluded role contributes `+1` for either value. The factor gain is `−1`, `0`, or `+1`, and the energy is the **integer** sum `E(x) = −sum_r gain[r] × product_i factor[i,r,x_i]`. Unused factors have gain 0. This is a discrete subfamily of the earlier categorical product energy, with no angle magnitudes. It can express combinations of signed higher-order terms, not only one hard parity constraint.

Tern searches role masks greedily using integer margin violations against all one- and two-bit flips of stored positive tuples. It adds at most four signed factors. The maximum term count is chosen using the final 20% of the **stored training positives** and their one/two-bit corruptions; the task oracle labels those validation corruptions as valid or invalid. This is extra validation supervision, like the earlier polynomial-energy experiment, and is disclosed because positive-only training would not have those labels. The model is then refit on all stored positives, and the energy cutoff is the highest energy of those positives. No final held-out target or cue is used for selection.

The sparse tensor receives the **same complete training tuples** and makes 32 signed matching writes per tuple into aggregated keyed cells. It uses stable width-8, sparsity-2 trit codes. Its integer score threshold is separately chosen on the **same labeled validation candidates**, with ties favoring a stricter cutoff. The combined decoder returns the union of energy and tensor hits. It does not combine rankings, and tensor proposals cannot suppress an energy completion. An exact training-tuple record is used only *after* retrieval to mark answers `observed`; every other answer is marked `predicted but unrecorded`.

## Saved original eight-role cues

This run reuses the earlier files of **3,470 partial cues and 3,470 noisy cues**, but evaluates only the four eight-role tasks: 910 partial queries and 910 noisy queries across five seeds. The 16-role parity task is excluded because this prototype tensor read enumerates all `2^16` signed code-coordinate combinations **per candidate**; it is not a feasible 16-role tensor decoder. The original training IDs were not saved. Tern therefore samples fresh valid training tuples at the original counts—83 for parity, copy, and random; 41 for the two four-role rules—excluding every original held-out target. The continuous checkpoint and the integer model use the **same test cues, not identical training examples**. The random table is the original saved table.

The table reports **mean per-query all-answer F1** for the original partial cues, computed with integer Q10000 arithmetic in Tern. The earlier continuous F1 values are from its saved report. The integer energy, tensor, and union are trained on the same new Tern training tuples.

| Task | Earlier float energy | Integer/trit energy | Sparse tensor | Union |
|---|---:|---:|---:|---:|
| Eight-role parity | 0.991 | **1.000** | 0.668 | 0.668 |
| Two four-role parity rules | 0.960 | **1.000** | 0.397 | 0.515 |
| Eight-role copy | 0.969 | **1.000** | 0.923 | 0.995 |
| Random eight-role rule | 0.498 | 0.695 | 0.684 | 0.695 |

For the one-erasure, one-observed-error queries, integer energy F1 was **1.000** on parity, the two separate parity rules, and copy. Tensor/union F1 was 0.667/0.667 for parity, 0.400/0.455 for the two rules, and 0.920/0.980 for copy. All valid **unrecorded** completions were returned by the integer energy on those three structured tasks: 511, 192, and 665 answer occurrences on partial cues, respectively. The exact observed/unrecorded label counts and 20%-cell-loss conditions are in the raw run.

The random-rule integer model selected **zero factors in all five original-cue seeds**. With no terms, its training-positive cutoff is zero and every candidate passes, giving F1 around 0.695 from recall rather than learning the random mapping. This also explains why the integer F1 is numerically above the earlier continuous F1: their behaviors and training examples differ. The sparse tensor produced many false answers on parity and the two-rule task, so the permissive union reduced F1 despite preserving complete factor recall.

## Nonlinear check

The controlled run adds an **eight-role AND relation**, `bit7 = bit0 AND bit1`, which cannot be represented by affine parity constraints. With three seeds, the integer learner selected **three signed product terms** and returned exactly all 648 valid answer occurrences on the hardest tested cues (three missing roles and one wrong observed bit), with **zero false answers**. Tensor alone returned 570 true and 156 false; the union retained all 648 true answers but added 156 false ones. This shows that the integer energy can express and learn at least one compact nonlinear relationship beyond the prior affine learner. It does not establish arbitrary-rule learning.

## Cost and boundary

The final energy stores at most four factor codes and one integer cutoff. Each code fits in 17 bits at eight roles (mask plus sign), so a tightly packed four-factor representation could use about 12 bytes, before any index or runtime overhead. The tensor in the original-cue run held hundreds to roughly two thousand occupied cells per seed. A 3-byte address plus 4-byte signed counter is a **packed lower bound** of about 7 bytes per occupied cell; the Tern map and exact-membership set occupy more memory. The exact-membership record can be a 32-byte bitset for eight binary roles, although this implementation uses a set. The codebook is specified by a deterministic coordinate rule rather than a stored array.

Training still searches all `2^N−1` role masks; query evaluation enumerates the bounded cue-error ball, and each tensor candidate read enumerates `2^N` code combinations. Thus this is a reproducible **small-arity integer proof of concept**, not an efficient arbitrary-`N` implementation. The 16-role exclusion is a measured design boundary of this reader, not evidence that integer factors cannot represent a 16-role rule.

## Reproduce

From this branch's root:

```bash
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/integrated_nary_trit_energy.tern --run \
  > examples/integrated_nary_trit_energy_results.txt

TERN_COMPILER=python uv run python -m tern.compiler \
  examples/integrated_nary_trit_energy.tern --run -- \
  examples/learned_value_memory_fair_cases.tsv \
  examples/learned_value_memory_noisy_cases.tsv \
  examples/learned_value_memory_random8_table.txt \
  > examples/integrated_nary_trit_original_results.txt
```

All seeds, selected integer terms, integer cutoffs, confusion counts, observed/unrecorded labels, and integer microsecond timings are printed in the committed outputs.
