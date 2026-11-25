# JF17K all-cue path probe

The existing JF17K pair-and-walk memory uses its first available cue for
two-hop graph evidence. This Tern probe asks whether **every known role** can
provide path evidence for a missing entity. It builds the same graph from
source training facts. For each cue, it counts whether a candidate has a
positive normalized two-hop path score; the new feature is the number of cues
supporting that candidate. The three probe energies add 8 or 16 times that
support to the count-only score, or 4 times it to the first-cue score. They
are single candidate energies, not merged rank lists.

The first **5,001 validation queries** end at a statement boundary and served
as a design slice. They favored the last new energy for qualifier targets.
The remaining **33,972 queries**, including 7,378 qualifier targets from
5,690 statements, were held out from that choice. The original fixed energy
`f1` was the best of the prior 15 modes on the design qualifier slice.

| Qualifier target | Original `f1` MRR | All-cue support MRR | Change |
| --- | ---: | ---: | ---: |
| Design, 1,045 queries | 0.5235 | 0.5354 | +0.0119 |
| Held out, 7,378 queries | 0.5463 | **0.5587** | **+0.0124** |

A 2,000-resample statement bootstrap gives a held-out paired change interval
of **+0.0097 to +0.0149** MRR. The first 12 existing energies were checked
query by query against the original Tern log. On subject and object queries,
the new energies scored much worse than the existing relation walk. This is a
useful new signal for qualifier recovery, not a full JF17K benchmark win.
The test split has not been evaluated with this feature.

A second [role-aware Tern probe](../examples/nary_multicue_typed_probe.tern)
uses paths whose endpoint has the missing role. It reached **0.5598** qualifier
MRR on the same 7,378 held-out queries, compared with 0.5587 for the untyped
version and 0.5463 for the original fixed energy. Its paired change from the
original has a statement-bootstrap interval of **+0.0106 to +0.0160**.
Role awareness only added about 0.0011 MRR beyond the untyped feature, and
both versions remain weaker on subject and object recovery. The
[role-aware summary](../examples/jf17k_multicue_typed_probe_summary.json)
and [per-query ranks](../examples/jf17k_multicue_typed_probe_results.txt.gz)
are included.

The exact [summary](../examples/jf17k_multicue_path_probe_summary.json),
[compressed per-query ranks](../examples/jf17k_multicue_path_probe_results.txt.gz),
[Tern probe](../examples/nary_multicue_path_probe.tern), and
[analysis script](../examples/analyze_jf17k_multicue_probe.py) are included.
Reproduce from the pinned JF17K adapter described in
[the existing report](nary_pair_walk_selection.md#reproduce):

```sh
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/nary_multicue_path_probe.tern --run -- \
  /tmp/tern_jf17k_nary 28645 823 28645 38973 \
  > examples/jf17k_multicue_path_probe_results.txt
gzip -n -9 examples/jf17k_multicue_path_probe_results.txt
python3 examples/analyze_jf17k_multicue_probe.py \
  /tmp/tern_jf17k_source/valid.txt \
  examples/jf17k_pair_walk_energy_results.txt.gz \
  examples/jf17k_multicue_path_probe_results.txt.gz \
  --design-queries 5001 \
  --output examples/jf17k_multicue_path_probe_summary.json
```
