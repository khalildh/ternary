# Full n-ary integration: pre-run plan

The [integrated Tern program](../examples/nary_integrated_three_edge_probe.tern)
extends the existing 16-energy [aligned learned-pair
model](../examples/nary_pair_learned_aligned_probe.tern) with one integer
candidate energy. It trains sparse cue-pair weights for multi-cue queries
and three-link relation-path weights for one-cue queries from the **same
training associations**. The rule weights use correctly decoded relation
labels, minimum support 10, and exclude paths traversing the direct endpoint
link when learning support. The binary rule energy is
`bucket(target-role frequency) + weighted path evidence + 10000*observed
direct link`. For nonbinary queries, this new mode equals `q0`.

Every query receives **one** candidate energy: validation selects a mode
by query kind and, if a role has at least 10 validation queries, by role.
There is no arithmetic fusion of ranked lists. All 17 energies rank the full
entity vocabulary with exact filtered alternatives. The original 16 energy
formulas, pair training, and their rank columns are intended to remain
unchanged; the comparison script will check this query by query.

Before any integrated run, the checks are:

1. Verify original 16 rank columns against the aligned model on matching
   FB-AUTO resplit queries, and verify mode 16 against the independently
   tested binary rule on matching binary queries.
2. Measure selected full masked-role MRR, worst-tie MRR, Hits@1/10, per-arity
   MRR, rule-selected query count, build entries, wall time, and resident
   memory on all three FB-AUTO resplits.
3. Transfer the fixed code to JF17K and measure the same complete protocol.
   Compare with the earlier complete model and the published RAM number only
   under matching candidate/tie and dataset protocols.

These corpora and some test results have been inspected repeatedly. This
integration is exploratory and cannot establish a fresh independent
benchmark win. The separate matched RAM FB-AUTO runs remain unchanged.
