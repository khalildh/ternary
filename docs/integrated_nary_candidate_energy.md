# Generated candidates and value dedup for integer n-ary energy

The [exhaustive integer/trit learner](integrated_nary_trit_energy.md) scores every nonempty role mask, `2^N−1` candidates. This experiment tests the proposed replacement: generate a small factor set from examples, deduplicate response patterns as factors are constructed, and train the same integer energy over that set. The [Tern program](../examples/integrated_nary_candidate_energy.tern) remains integer-only. It keeps the same sparse tensor writes, cutoffs, cue scoring, and exact observed labels as the exhaustive run.

## Candidate generation

The generator directly constructs all masks of degree 1, 2, or 3 in `O(N³)` loops. It also uses binary elimination on positive tuples to find an affine parity basis, which can include a mask spanning **all N roles**. A candidate factor still has trit gain `−1`, `0`, or `+1` and selected-role values `±1`. The integer greedy margin learner scores only generated candidates; the validation procedure chooses up to four terms using labeled one/two-bit corruptions from the stored training split. The tensor threshold uses those same validation labels. Final test cues do not affect candidate generation or model selection.

The generator keys deduplication by a factor's response on one positive tuple and all its single-bit flips. This is an **exact** contrastive signature for a signed product character: the anchor response plus the response to flipping role `i` reveals whether mask bit `i` is present. Therefore two **distinct masks cannot share this signature**. The code asserts that any signature collision has the same mask; an eight-role audit found **255 unique signatures for 255 masks**. Dedup removes only cases where both routes generated an identical mask, such as the copy-rule pair mask also appearing in the affine basis. It does **not** compress the `2^N−1` full hypothesis set by merging distinct contrastive behaviors.

| Roles | Exhaustive nonempty masks | Generated candidates | Why the global term is present |
|---:|---:|---:|---|
| 5 | 31 | 26 | Affine elimination finds five-role parity |
| 8, parity | 255 | 93 | Affine elimination finds eight-role parity |
| 8, two separate rules | 255 | 94 | Affine elimination finds masks `15` and `240` |
| 8, copy / AND / random | 255 | 92 | Degree ≤3 candidates; copy also found by affine elimination |
| 12, parity | 4,095 | **299** | 298 degree ≤3 masks plus affine mask `4095` |
| 16, parity | 65,535 | **697** | 696 degree ≤3 masks plus affine mask `65535` |

The 16-role candidate count is about **94× smaller** than full enumeration. This is a reduction from a **bounded hypothesis family plus data-derived affine masks**, not from deduplication of different masks. A nonlinear rule whose useful factors require degree 4 or higher and have no affine invariant may be missed.

## Matched eight-role search benchmark

The [paired benchmark](../examples/integrated_nary_candidate_bench8_results.txt) runs the same Tern greedy search, training tuples, and four-term budget with either all 255 masks or the generated set. The figures are the average of three local fits, excluding compilation and query scoring. Candidate generation itself took **0.08–0.11 ms** in the saved run:

| Task | Generated / exhaustive candidates | Generated search | Exhaustive search |
|---|---:|---:|---:|
| Eight-role parity | 93 / 255 | 0.248 s | 0.789 s |
| Two four-role rules | 94 / 255 | 0.109 s | 0.348 s |
| Copy | 92 / 255 | 0.201 s | 0.723 s |
| Nonlinear AND | 92 / 255 | 0.210 s | 0.684 s |

The selected first factors agree on the structured tasks. Later extra factors can differ because both searches are greedy and their candidate order differs; validation selects the final term count. This local timing supports a search-work reduction at eight roles, not a general speed law.

## Recovery and higher arity

On the [saved original eight-role cues](../examples/integrated_nary_candidate_original_results.txt), using the same fresh Tern training splits as the exhaustive integer run, the generated search returned **exactly the same answer sets** for parity, the two separate four-role rules, and copy: mean per-query all-answer F1 was **1.000** on all three tasks' partial and noisy cues. It also returned every valid **unrecorded** completion for those cues. The sparse tensor and union were unchanged because their writes and cutoffs were unchanged.

The random-rule result changed slightly: the bounded candidate family selected spurious terms in some seeds and reached partial/noisy mean F1 **0.690 / 0.694**, versus **0.695 / 0.695** for the exhaustive learner's accept-all behavior. Neither learned the random mapping. In the controlled [five/eight-role run](../examples/integrated_nary_candidate_energy_results.txt), the generated search learned the nonlinear `bit7 = bit0 AND bit1` rule with three terms in all three seeds and returned **648 true, 0 false, 0 missed** answers on the hardest cues. Five-role parity was less stable with only eight stored positives per seed: **175 true, 30 false, 17 missed** in that condition. These limits matter when the candidate set or calibration data are small.

The [12-role](../examples/integrated_nary_candidate_scale12_results.txt) and [16-role](../examples/integrated_nary_candidate_scale16_results.txt) probes each trained on 128 positive parity states and withheld 64. The 12-role search generated **299** candidates in 0.3 ms and fit in **0.33 s**; the 16-role search generated **697** in 1.4 ms and fit in **1.45 s** in their saved local invocations. Both learned the all-role mask, recovered **64/64** held-out last-role targets, and returned **128 true, 0 false, 0 missed** answers across sixteen cues fixing all but four roles. No sparse tensor is built for these probes: the current tensor read enumerates `2^N` code-coordinate combinations per candidate, so they test **factor discovery and return-all only**, not higher-arity integrated retrieval. They do not time exhaustive 12- or 16-role fits.

## Meaning for scaling

The proposed deduplication does **not** solve exponential mask search: under the one/two-bit contrastive training objective, every mask has a distinct exact response signature. The improvement comes from **not generating most masks**. The affine basis can find global parity in polynomial work, while the degree-three family covers the tested compact nonlinear relation. Candidate *generation* is `O(N³)` plus elimination, but this direct greedy scorer still visits each candidate against the training contrasts; with `P` examples and up to `O(N²)` contrasts per example, its work can approach `O(P N⁵)` for fixed degree three. This remains a structural assumption. If the relationship has no useful low-degree terms or affine invariant, the search may fail, and the bounded cue decoder and tensor read still have exponential worst-case work.

## Reproduce

```bash
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/integrated_nary_candidate_energy.tern --run -- bench8 \
  > examples/integrated_nary_candidate_bench8_results.txt

TERN_COMPILER=python uv run python -m tern.compiler \
  examples/integrated_nary_candidate_energy.tern --run -- scale12 \
  > examples/integrated_nary_candidate_scale12_results.txt

TERN_COMPILER=python uv run python -m tern.compiler \
  examples/integrated_nary_candidate_energy.tern --run -- scale16 \
  > examples/integrated_nary_candidate_scale16_results.txt

TERN_COMPILER=python uv run python -m tern.compiler \
  examples/integrated_nary_candidate_energy.tern --run -- \
  examples/learned_value_memory_fair_cases.tsv \
  examples/learned_value_memory_noisy_cases.tsv \
  examples/learned_value_memory_random8_table.txt \
  > examples/integrated_nary_candidate_original_results.txt

TERN_COMPILER=python uv run python -m tern.compiler \
  examples/integrated_nary_candidate_energy.tern --run \
  > examples/integrated_nary_candidate_energy_results.txt
```

The Tern program trains and evaluates all models. Python is only the compiler entry point; the post-run result summaries in this report were calculated from the saved text outputs.
