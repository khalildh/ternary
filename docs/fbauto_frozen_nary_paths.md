# FB-AUTO: frozen adaptive n-ary path energy

Follow-up: [sparse two- and three-cue factors](nary_higher_order_counts.md).

This is the first evaluation of the [adaptive sparse path model](nary_adaptive_path_energy.md)
on a corpus whose test split had not been examined during its development.
The model's six integer candidate energies, validation-only role selector,
minimum 10 validation queries per role, path scale, and tie rule were fixed
before this FB-AUTO test run.

## Source and method

The official [RAM FB-AUTO repository](https://github.com/liuyuaa/RAM/tree/fb4de01ef1a8d26ce372e9c73b932b9928b6876b/data/FB-AUTO)
was pinned to commit `fb4de01ef1a8d26ce372e9c73b932b9928b6876b`.
It has **6,778 train, 2,255 validation, and 2,180 test facts**, with
2-, 4-, and 5-way relations and **3,388 entities**. The
[adapter](../examples/prepare_fbauto_nary.py) treats each relation position
as a distinct role and masks every entity position, producing 27,033 train,
8,895 validation, and 8,564 test masked-role examples. Original split and
fact order are preserved. No complete fact occurs in more than one split.
The generated manifest records source SHA-256 hashes.

The same [Tern scorer](../examples/nary_adaptive_path_energy.tern) learns
sparse cue–target counts and untyped/typed graph edges from **training facts
only**. Validation chooses a candidate energy for each target role when it
has at least 10 examples; other roles use the best validation mode for their
target kind. Test labels set no coefficients, modes, thresholds, or early
stopping decisions. The fitted structures contain 28,034 cue–target count
entries, 13,541 untyped edges, and 14,017 typed edges. Eleven of 15 target
roles received a role-specific validation choice.

Each query ranks all 3,388 entities, filters alternate known correct values
for the exact partial fact across all three splits, and uses average rank
for exact score ties. The [independent verifier](../examples/verify_nary_adaptive_path_ranks.py)
matched 36 sampled full-entity test ranks in each of the six modes. The
RAM [evaluation code](https://github.com/liuyuaa/RAM/blob/fb4de01ef1a8d26ce372e9c73b932b9928b6876b/main.py)
also masks each entity position and filters known answers, but obtains tie
order from `torch.sort`; our average-tie rule is a protocol difference.

## Results

![FB-AUTO frozen n-ary path result](../examples/fbauto_adaptive_path_energy_summary.png)

| Test target | Queries | Fixed factor MRR | Global validation MRR | Per-role validation MRR |
| --- | ---: | ---: | ---: | ---: |
| First entity | 2,180 | 0.560 | 0.625 | **0.626** |
| Second entity | 2,180 | 0.537 | 0.696 | **0.702** |
| Later entity | 4,204 | 0.519 | 0.821 | **0.829** |
| **All positions** | **8,564** | **0.534** | **0.739** | **0.745** |

The per-role score reaches **70.8% Hits@1** and **80.0% Hits@10**. Its
all-position MRR gain is **0.2108** over the fixed factor score and
**0.0052** over the global validation selector. Statement-level paired
2,000-resample bootstrap intervals are **0.2002–0.2211** and
**0.0032–0.0072**, respectively. Five-fold statement-grouped validation
cross-fitting also improves MRR from **0.525** fixed factor to **0.741**
global gate and **0.744** per-role gate.

The main gain is from choosing the appropriate **count evidence** for this
corpus: a fixed other-cue score reaches 0.731 MRR, versus 0.534 for the
fixed factor score. Adding an untyped path to other-cue evidence reaches
0.742; the role selector reaches 0.745. The graph alone should not be
credited with the full 0.211 gain.

The RAM [official README](https://github.com/liuyuaa/RAM/blob/fb4de01ef1a8d26ce372e9c73b932b9928b6876b/README.md)
reports **0.830 MRR** for its trained model on FB-AUTO. Our 0.745 is lower,
and the tie rule differs, so this is **not a published benchmark win**. It is
a fresh test-set confirmation that a variable-arity sparse memory with
validation-selected integer readout substantially improves over its matched
fixed-score control. It does not establish a learned higher-order factor or
language generalization.

The count and two edge collections have about **0.89 MB of illustrative
packed key/count/endpoint payload**, excluding target frequencies, role
domains, maps, lists, source facts, evaluation filters, and runtime. A timed
native Tern rerun reproduced every selected rank, took **27.4 seconds** for
training plus validation plus test, and reached **63.6 MB peak process RSS**
(60.7 MiB). The Tern test loop itself took 13.6 seconds for all six energies
and 8,564 global ranks. These are Mac arm64 measurements, not an optimized
single-mode inference benchmark.

## Reproduce

From the repository root, fetch the five pinned source files and run:

```sh
mkdir -p /tmp/tern_fbauto_source
for name in train valid test entity relation; do curl -L --fail "https://raw.githubusercontent.com/liuyuaa/RAM/fb4de01ef1a8d26ce372e9c73b932b9928b6876b/data/FB-AUTO/$name.txt" -o "/tmp/tern_fbauto_source/$name.txt"; done
uv run python examples/prepare_fbauto_nary.py /tmp/tern_fbauto_source /tmp/tern_fbauto_nary
TERN_COMPILER=python uv run python -m tern.compiler examples/nary_adaptive_path_energy.tern --run -- /tmp/tern_fbauto_nary 3388 21 3388 > examples/fbauto_adaptive_path_energy_results.txt
uv run python examples/verify_nary_adaptive_path_ranks.py /tmp/tern_fbauto_nary examples/fbauto_adaptive_path_energy_results.txt
uv run python examples/summarize_nary_adaptive_paths.py /tmp/tern_fbauto_nary examples/fbauto_adaptive_path_energy_results.txt --output examples/fbauto_adaptive_path_energy_summary.json
```

The [raw Tern ranks](../examples/fbauto_adaptive_path_energy_results.txt),
[summary JSON](../examples/fbauto_adaptive_path_energy_summary.json), and
[plot](../examples/fbauto_adaptive_path_energy_summary.png) are committed.
