# JF17K pair, walk, and all-cue path memory

This Tern run preserves all 15 candidate energies in the
[pair-and-walk model](nary_pair_walk_selection.md) and adds one energy from the
[role-aware all-cue probe](jf17k_multicue_path_probe.md):
`first_cue_score + 4 * number_of_cues_with_a_positive_typed_two_hop_path`.
For every known role, a two-hop graph lookup asks whether it supports the
candidate in the missing role. The graph contains only training associations.
The added score needs no new persistent edges, but it does more path work per
query. It is one score for each candidate, not a combination of ranked lists.

The full JF17K validation split selected among 16 energies by query kind and,
where at least ten validation queries existed, by target role. Those choices
were then frozen for the full test split. The protocol ranks all 28,645
entities with filtered average-tie ranks. An independent analyzer compared
the first 15 energies against the previous Tern log on **all 38,973
validation and 67,573 test queries**: every rank matched exactly.

| Model | Full test filtered MRR | Hits@1 | Hits@10 |
| --- | ---: | ---: | ---: |
| Original pair and walk | 0.5133 | 0.4305 | 0.6426 |
| With all-cue support | **0.5164** | **0.4346** | **0.6437** |

The paired gain is **+0.00316 MRR**; a 2,000-resample statement bootstrap gives
**+0.00279 to +0.00350**. The new mode was selected for 10,830 test queries.
Qualifier MRR moved from 0.5875 to 0.5973; subject and object MRR moved by
less than 0.001 each. This confirms that the held-out validation qualifier
signal transfers to test, but the complete model is still below
[RAM's reported JF17K 0.539 MRR](https://github.com/liuyuaa/RAM/blob/fb4de01ef1a8d26ce372e9c73b932b9928b6876b/README.md).
The test set was examined in earlier work, so this remains an exploratory
comparison rather than an independent benchmark claim.

The [Tern model](../examples/nary_pair_walk_multicue_energy.tern),
[compressed rank log](../examples/jf17k_pair_walk_multicue_results.txt.gz),
[summary](../examples/jf17k_pair_walk_multicue_summary.json), and
[audit script](../examples/analyze_jf17k_pair_walk_multicue.py) are included.
Prepare the pinned JF17K adapter as described in the earlier report, then run:

```sh
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/nary_pair_walk_multicue_energy.tern --run -- \
  /tmp/tern_jf17k_nary 28645 823 28645 \
  > examples/jf17k_pair_walk_multicue_results.txt
gzip -n -9 examples/jf17k_pair_walk_multicue_results.txt
uv run python examples/analyze_jf17k_pair_walk_multicue.py \
  /tmp/tern_jf17k_nary /tmp/tern_jf17k_source \
  examples/jf17k_pair_walk_energy_results.txt.gz \
  examples/jf17k_pair_walk_multicue_results.txt.gz \
  --output examples/jf17k_pair_walk_multicue_summary.json
```
