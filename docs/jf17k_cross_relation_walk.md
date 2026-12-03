# Cross-relation walk for JF17K

The [16-energy JF17K memory](jf17k_pair_walk_multicue.md) improves qualifier
recovery but leaves a large object gap. A diagnostic of its full test ranks
found that object queries whose first cue had at least 17 training links
scored about 0.249 MRR. Many such queries have additional roles, so the
first cue alone leaves many competing candidates.

This experiment adds a cross-relation walk to the existing relation walk.
From the known entity, it follows two edges in the training-only global graph
to find similar entities, then follows the requested target-role relation
from each similar entity to candidate answers. Intermediate neighborhoods
above 256 are skipped, and contributions are divided by both intermediate
and endpoint degrees. The new single-candidate energy is
`first_cue_score + 2 * relation_walk_bucket + cross_relation_bucket`.
It uses the existing graph and relation links; no new persistent edges are
written, but each query performs another sparse traversal.

Three candidate formulas were tried on the first 5,001 validation queries,
ending at a statement boundary. The formula above was best for subject and
object recovery. On the remaining validation statements, it improved fixed
subject MRR from 0.4079 to **0.4155** and object MRR from 0.3707 to
**0.3775** against the original `w2` energy selected on the design slice.
The paired statement-bootstrap intervals for these gains are
**+0.0064–0.0090** and **+0.0053–0.0082**, respectively. The
[probe summary](../examples/jf17k_cross_relation_probe_summary.json) and
[rank log](../examples/jf17k_cross_relation_probe_results.txt.gz) preserve
the design and held-out comparison. A separate cue-intersection probe helped
qualifiers but hurt subjects and objects; its
[summary](../examples/jf17k_cue_intersection_probe_summary.json),
[log](../examples/jf17k_cue_intersection_probe_results.txt.gz), and
[Tern source](../examples/nary_cue_intersection_probe.tern) are also included.

The final [17-energy Tern model](../examples/nary_pair_walk_multicue_cross_energy.tern)
keeps the previous 16 energies and lets full validation choose the new energy
by query kind and sufficiently represented target role. An independent audit
matched **every one of the first 16 ranks** on all 38,973 validation and
67,573 test queries against the previous model.

| Full JF17K test model | Filtered MRR | Hits@1 | Hits@10 |
| --- | ---: | ---: | ---: |
| Pair, walk, all-cue support | 0.5164 | 0.4346 | 0.6437 |
| Plus cross-relation walk | **0.5191** | **0.4371** | **0.6473** |

The paired gain is **+0.00268 MRR**, with a 2,000-resample statement-bootstrap
interval of **+0.00231–0.00308**. The new mode was selected on 17,956 test
queries. Subject MRR moved 0.5384→0.5422 and object MRR 0.4338→0.4373;
qualifiers were unchanged. The full validation pass took 86.9 seconds versus
77.9 seconds previously, and test took 154.3 versus 137.2 seconds. These
times include scoring all 17 energies and are not optimized inference times.

The model remains below
[RAM's reported 0.539 MRR](https://github.com/liuyuaa/RAM/blob/fb4de01ef1a8d26ce372e9c73b932b9928b6876b/README.md).
The test split has been examined during this project, so the comparison is
exploratory. This gain confirms that relation-conditioned reuse across
different associations helps, while the remaining gap calls for stronger
candidate interactions or learned entity states.

The [full summary](../examples/jf17k_pair_walk_multicue_cross_summary.json),
[compressed ranks](../examples/jf17k_pair_walk_multicue_cross_results.txt.gz),
and [audit script](../examples/analyze_jf17k_pair_walk_cross.py) are included.
To reproduce from the pinned JF17K adapter:

```sh
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/nary_cross_relation_walk_probe.tern --run -- \
  /tmp/tern_jf17k_nary 28645 823 28645 38973 \
  > examples/jf17k_cross_relation_probe_results.txt
gzip -n -9 examples/jf17k_cross_relation_probe_results.txt
python3 examples/analyze_jf17k_validation_probe.py \
  /tmp/tern_jf17k_source/valid.txt \
  examples/jf17k_pair_walk_energy_results.txt.gz \
  examples/jf17k_cross_relation_probe_results.txt.gz \
  --manifest /tmp/tern_jf17k_nary/manifest.json \
  --new-modes cr1 cr2 crq \
  --output examples/jf17k_cross_relation_probe_summary.json
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/nary_pair_walk_multicue_cross_energy.tern --run -- \
  /tmp/tern_jf17k_nary 28645 823 28645 \
  > examples/jf17k_pair_walk_multicue_cross_results.txt
gzip -n -9 examples/jf17k_pair_walk_multicue_cross_results.txt
uv run python examples/analyze_jf17k_pair_walk_cross.py \
  /tmp/tern_jf17k_nary /tmp/tern_jf17k_source \
  examples/jf17k_pair_walk_multicue_results.txt.gz \
  examples/jf17k_pair_walk_multicue_cross_results.txt.gz \
  --output examples/jf17k_pair_walk_multicue_cross_summary.json
```
