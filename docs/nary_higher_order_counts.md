# Sparse two- and three-cue factors

The [six-mode n-ary memory](nary_adaptive_path_energy.md) scores each cue
against a target separately and adds graph-path evidence. This experiment
asks whether a target also benefits from **joint evidence from two or three
supplied cues**. Training, validation selection, and global ranking run in
Tern with integer counts and scores.

## Method

The [pair model](../examples/nary_pair_path_energy.tern) stores one sparse
count for each observed `(target role, unordered cue pair, target entity)`.
For a query, it adds capped log buckets of matching pair counts. Its six
new candidate energies add pair evidence at weights 1, 2, or 4 to the
earlier other-cue score, with or without an untyped graph path. The first
six energies are identical to the preceding model.

The [triple model](../examples/nary_triple_path_energy.tern) similarly adds
observed unordered three-cue/target counts and nine further candidate
energies. It keeps the earlier 12 modes unchanged. Both programs use the
same validation-only global and per-role mode selection, requiring at
least 10 validation queries for a role-specific choice. The pair counts
use one flat Tern map with tuple keys; this avoids creating a separate map
for every cue pair.

These are **higher-order co-occurrence features**, not learned rules that
can infer an unseen cue combination from its pieces. Pair construction is
quadratic and triple construction cubic in the number of supplied cues.
For FB-AUTO, a fact has at most five positions; larger-arity datasets
therefore matter when judging cost and transfer.

## Results

| FB-AUTO model | Sparse joint count entries | Five-fold validation MRR | Exploratory test MRR | Peak process RSS | Total wall time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Six-mode count/path | 0 | 0.7442 | 0.7446 | 63.6 MB | 27.4 s |
| Two-cue factors | 60,642 | **0.7911** | **0.7910** | 84.8 MB | 52.8 s |
| Two- plus three-cue factors | 60,642 + 61,744 | **0.7964** | **0.7948** | 110.3 MB | 76.6 s |

The two-cue gain over the matched six-mode result is **0.0463 test MRR**,
with a statement-level paired 2,000-resample interval of
**0.0417–0.0511**. The three-cue increment is **0.0039 test MRR**, interval
**0.0029–0.0049**. Five-fold statement-grouped validation shows the same
direction. Most of the lift is on FB-AUTO's later entity positions: their
test MRR moves from 0.8286 to 0.9194 with pairs and 0.9267 with triples.
The first two positions barely improve. The three-cue model's small
increment costs another 25.5 MB peak process memory and 23.8 seconds;
the pair model is the more useful tradeoff here.

![FB-AUTO pair-factor result](../examples/fbauto_pair_path_energy_summary.png)
![FB-AUTO three-cue result](../examples/fbauto_triple_path_energy_summary.png)

The pair feature transfers less strongly elsewhere:

| Corpus | Six-mode five-fold MRR | With pairs | Six-mode exploratory test MRR | With pairs | Pair entries |
| --- | ---: | ---: | ---: | ---: | ---: |
| WikiPeople-n | 0.2658 | 0.2665 | 0.2599 | 0.2614 | 188,565 |
| WD50K_100 | 0.3336 | 0.3346 | 0.3231 | 0.3255 | 393,519 |

WD50K_100's Tern test loop grows from about 35.6 to 72.0 seconds after
adding pair modes. Thus the FB-AUTO result does not justify writing every
cue pair in a large-arity memory. A bounded or learned factorization of
cue interactions is the next useful direction, especially for the first
two entity positions.

On the pinned JF17K split (823 roles, 28,645 entities), the pair model
wrote 131,256 pair entries. Its five-fold validation MRR was 0.3977 versus
0.3939 for the same six-mode control. Exploratory filtered test MRR was
0.4718 versus 0.4652 for that control. The Tern test loop took 197.9
seconds. The [relation-aware sparse walk](nary_relation_walk.md) improved
further on both FB-AUTO and JF17K while using fewer extra entries.

The first six FB-AUTO test ranks match the prior Tern run exactly; the
first 12 triple-model ranks match the pair run exactly. The
[independent verifier](../examples/verify_nary_adaptive_path_ranks.py)
matched 36 sampled filtered all-entity test ranks in every mode (12 for
pairs, 21 for triples). A timed rerun of each model reproduced every
selected rank. Peak RSS is the whole Mac arm64 process, including source
facts, maps, validation/test data, filters, and runtime, so it is **not**
the packed count payload.

These models were developed after inspecting the FB-AUTO six-mode test
result. Their FB-AUTO, WikiPeople, and WD50K_100 test numbers are
**exploratory**, though selection of a mode within each run uses only
validation labels. The [RAM README](https://github.com/liuyuaa/RAM/blob/fb4de01ef1a8d26ce372e9c73b932b9928b6876b/README.md)
reports 0.830 MRR for its trained FB-AUTO model; our 0.795 is lower and
the tie rule differs. This is not a benchmark win.

## Reproduce

Prepare the pinned datasets as in the [adaptive path report](nary_adaptive_path_energy.md#reproduce)
and [FB-AUTO report](fbauto_frozen_nary_paths.md#reproduce). Then run:

```sh
TERN_COMPILER=python uv run python -m tern.compiler examples/nary_pair_path_energy.tern --run -- /tmp/tern_fbauto_nary 3388 21 3388 > examples/fbauto_pair_path_energy_results.txt
uv run python examples/verify_nary_adaptive_path_ranks.py /tmp/tern_fbauto_nary examples/fbauto_pair_path_energy_results.txt --pair
uv run python examples/summarize_nary_adaptive_paths.py /tmp/tern_fbauto_nary examples/fbauto_pair_path_energy_results.txt --pair --baseline-log examples/fbauto_adaptive_path_energy_results.txt --output examples/fbauto_pair_path_energy_summary.json
TERN_COMPILER=python uv run python -m tern.compiler examples/nary_triple_path_energy.tern --run -- /tmp/tern_fbauto_nary 3388 21 3388 > examples/fbauto_triple_path_energy_results.txt
uv run python examples/verify_nary_adaptive_path_ranks.py /tmp/tern_fbauto_nary examples/fbauto_triple_path_energy_results.txt --triple
uv run python examples/summarize_nary_adaptive_paths.py /tmp/tern_fbauto_nary examples/fbauto_triple_path_energy_results.txt --triple --baseline-log examples/fbauto_pair_path_energy_results.txt --output examples/fbauto_triple_path_energy_summary.json
```

The [FB-AUTO pair ranks](../examples/fbauto_pair_path_energy_results.txt),
[triple ranks](../examples/fbauto_triple_path_energy_results.txt), and their
summary JSON and plots are committed, as are the
[WikiPeople pair ranks](../examples/wikipeople_pair_path_energy_results.txt)
and [WD50K_100 pair ranks](../examples/wd50k100_pair_path_energy_results.txt).
