# Arity-aware validation selection: pre-run plan

The integrated three-link rule exists only for **one-cue** binary queries;
for multi-cue queries its energy equals the existing `q0` mode. A single
kind/role validation gate can therefore reject a useful binary rule when
the same kind/role has many multi-cue queries. This follow-up changes only
the validation gate: select one of the same 17 integer candidate energies
separately for `(query kind, one-cue versus multi-cue)` and, with at least
10 validation examples, for `(role, one-cue versus multi-cue)`.

The [Tern source](../examples/nary_integrated_arity_gate_probe.tern) was
compiled and frozen before its own test run. It leaves all graph/rule and
pair training, candidate energies, candidate vocabulary, filters, and rank
logic unchanged from the prior integrated probe. The full-rank audit will
verify all 17 rank columns match query by query. The main measurements are
complete filtered MRR, worst-tie MRR, per-arity MRR, and rule-selection
counts on FB-AUTO and JF17K. No test labels participate in selection.

This is a validation-chosen single scorer per query, not a weighted blend of
ranked lists. The same source corpora and test sets have been inspected in
earlier experiments; the result remains exploratory. The independent
matched RAM resplit comparison still uses the preregistered frozen model.
