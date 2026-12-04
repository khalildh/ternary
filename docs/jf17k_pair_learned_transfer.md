# Learned pair factors: JF17K validation transfer

The aligned sparse pair learner improved three FB-AUTO resplits. This
validation-only transfer asks whether the same mechanism helps on JF17K,
which has many more relation-position roles and 28,645 answer entities.
The [Tern probe](../examples/nary_pair_learned_jf17k_valid_probe.tern)
keeps the original 15 pair-and-walk energies and adds the trained pair energy.
It reads **training and validation only**; the JF17K test split was not run
for this variant. All feature weights and updates are integers.

The probe used the FB-AUTO setting of 16 deterministic sampled competitors
per training association. We tested 10 and 30 epochs to check whether the
original training length was limiting. The
[summary script](../examples/summarize_jf17k_pair_learned_transfer.py)
selects modes with five-fold statement-grouped validation cross-fitting,
using the same minimum of 10 fitting-fold examples for a role-specific mode.

| Epochs | Original 15-mode cross-fit MRR | With learned pair | Gain | Final-epoch updates |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.455180 | 0.456116 | +0.000936 | 12,223 |
| 30 | 0.455180 | 0.456266 | +0.001086 | 12,272 |

The learned pair energy alone scored 0.327315 MRR at 10 epochs and 0.327752
at 30, versus 0.327451 for the original `p4` energy. The extra epochs made
little difference. A persistent update count does not by itself prove that
more training would solve the problem; inconsistent labels, sparse evidence,
and sampled competitors may all keep updates active.

The earlier [arity audit](jf17k_arity_gap.md) found that the full JF17K gap
to RAM's published result is concentrated largely in binary queries. These
have no cue pairs, so this learner does not add a new feature for them. The
small cross-fit gain does not justify a held-out JF17K run or support a
benchmark-win claim. The [machine-readable summary](../examples/jf17k_pair_learned_transfer_summary.json)
and compressed 10- and 30-epoch validation logs are included.

Reproduce with the pinned JF17K adapter described in
[the relation-walk report](nary_relation_walk.md#jf17k-transfer):

```sh
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/nary_pair_learned_jf17k_valid_probe.tern --run -- \
  /tmp/tern_jf17k_nary 28645 823 28645 10
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/nary_pair_learned_jf17k_valid_probe.tern --run -- \
  /tmp/tern_jf17k_nary 28645 823 28645 30
```
