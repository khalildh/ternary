# Weighted native call prefixes

This is a proposal for a new zero-cursor K0 collection and a bounded first
pass. It does not change the mixed trainer or an existing job, and it does
not grant producer admission. Use the sealed complete collection
`0404973938ff1d58d05c02fb07927d086c560b8fa975b291d9c4ef7c7fdf9e5b`
as the immutable parent.

The 990 distinct prefixes are existing TRAIN call spans: 442 spelling, 128
small VM, 60 SHA, and 360 from the two TRAIN composition DAGs. Retain the
source BOS and use the first existing native N that covers the supervised
call close. No padding, relabeling, or new source examples. For 823 spans the
chosen length is exact. The other 167 include 1–8 real positions past the
close. The source's ordinary policy and forced masks apply unchanged. In
particular, this recipe cannot add the 57 missing positive SHA byte targets
or expand the VM program repertoire.

Repeat spelling and SHA four times and composition twice. For VM, allocate
90 prefix visits per positive algorithm and three repeats per divzero
document. This means one copy of each GCD document, 15 copies per factorial
document, and six or seven copies per sum or Fibonacci document. These are
exposure weights over existing training arguments. They do not increase
unique argument count. The 3,106 repeated rows contain 33,734 invocation and
772 answer labels, including 1,308 masked forced positions after the close.
All 772 answer labels are real source positions carried by the ceiling
extension; the extension adds no subsequent invocation labels on this
source. Across the repeated rows there are 10,389 unique policy positions.
All already occur in the parent.

The producer uses 36 same-N native destinations. It inserts the repeated
prefixes in a deterministic round robin across families, placing distinct
members before repeats within each family. It interleaves the prefix pool
with the original pool, with the first row a prefix where possible.
All 15,677 original rows survive exactly once with their original
relative order within each bucket. The other 201 buckets, including all
93 language buckets, are immutable references to the parent bytes.
The collection retains 237 profiles and the existing 16-bucket actor reserve
within the 256-bucket limit. Frozen321 manifest and row keys do not change.
The separate lineage file records the source bucket ID and row, original
call ordinal and closing position, and repetition ordinal. The receipt
pins all original bucket entries, every changed bucket and its lineage,
the native executables, and the actual cursor replay. It keeps the baseline
capture profile separate from a future learner's input checkpoint.

For a single pass over the proposed order, cap updates at 2,048, sum of
visited N at 262,144, supervised positions at 196,608, and native supervised
positions at 16,384. Cumulative native policy positions must stay at or
below 10% of all policy positions on every visit. Subject to these caps,
prefer native visits and pick the least visited bucket relative to its row
count within the chosen class, preferring an immediately available prefix
on a tie. Each choice uses the actual next row of that bucket and advances
its cursor modulo S. Do not repeat the order in a learner job without a
new budget/accounting decision: cursor contents on the next cycle differ.

Metadata-only projection on the sealed sources:

| One pass, from zero cursors | Original | Weighted |
| --- | ---: | ---: |
| Visits | 1,278 | 1,483 |
| Sum of N | 255,392 | 257,620 |
| Language targets | 180,224 | 180,224 |
| Native invocation targets | 9,149 | 11,259 |
| Native answer targets | 7,228 | 5,121 |
| Duplicate policy positions | 28,883 | 30,821 |
| Prefix visits, first 128 | 0 | 47 |
| Prefix visits, total | 0 | 425 |

The first 128 visits have different target and compute counts, and the
complete bounded passes have different update counts. This is exposure
accounting, not an update-matched ablation. The schedule reaches more
invocation targets at the cost of fewer answer visits under the shared cap.
It retains all full-context answers for a later schedule. Use the same
frozen validation, language retention, and assistant gates before
considering promotion. The detailed `proposal.json` gives first-128 and
whole-order family/operation masses, post-close roles, source-target
duplicates, and the independent cursor replay pin. No heldout example
influences replication or scheduling. Plain pretraining replay remains
outside this frozen chat-profile K0 collection.

Stage metadata without opening training tensor files:

```sh
stage_root=/Volumes/PRO-G40/Code/ternary/build/stage1
python scripts/stage1_weighted_prefix.py stage \
  "$stage_root/ordinary_k0_complete_audit_v2" \
  "$stage_root/native_corpus_250k_v1" "$stage_root/weighted_prefix_projection_v4"
```

After a separate CPU lease, compile the two Tern programs and run the
independent inventory audit and producer. Use fresh paths; the
`weighted_prefix_projection_v4` plan above pins to
`152e3d9f4b90e2c4a6698d30f49492b090ef26050cb5f7f1fc9ce9e92272da19`.

```sh
export TERN_PATH="$PWD/examples" TERN_DEVICE=cpu TERN_NO_GPU=1
python -m tern.compiler examples/build_weighted_prefix_bucket.tern -o "$stage_root/weighted-prefix-writer"
python -m tern.compiler examples/plan_weighted_prefix_order.tern -o "$stage_root/weighted-prefix-order"
python scripts/stage1_weighted_prefix.py run \
  "$stage_root/ordinary_k0_complete_audit_v2" "$stage_root/native_corpus_250k_v1" \
  "$stage_root/weighted_prefix_collection_v1" "$stage_root/weighted_prefix_projection_v4" \
  152e3d9f4b90e2c4a6698d30f49492b090ef26050cb5f7f1fc9ce9e92272da19 \
  "$stage_root/weighted-prefix-writer" "$stage_root/weighted-prefix-order"
```

The lease-backed command authenticates source inventories and all original
bucket pins before and after, independently compares every changed row and
its role/target mask to its exact source slice, and verifies the Tern order
against the projected cursor replay. The code has interpreter fixture
coverage; full native compilation, emission and inventory audit have not
run. A future verifier must independently authorize the receipt, rather
than treating it as admission. The proposal cannot be substituted into an
existing mixed-job resume.
