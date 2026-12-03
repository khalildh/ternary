# Widened rounding circuit: replay of excluded interventions

This experiment rebuilds the full d128/L4 recurrent actor toy with a 63-bit
`round32` input domain and reruns the five `qmax` substitutions excluded from
the original [interaction study](native_interaction_rescue.md). It uses the
same trained parameters and archived intervention values. It is not retraining.

## Numerical contract

The operation is `(a + 2**31) // 2**32`. The old circuit decomposed the padded
input into 40 bits; the new circuit decomposes it into 63 bits. Its contract is
`0 <= a <= INT64_MAX - 2**31`. The rounding offset is included in the bound.
The executor still uses checked signed-int64 arithmetic. A wider rounding
circuit does not remove bounds on other operations or make arbitrary
interventions safe.

The Tern exporter accepts an explicit width. Its default is now 63, including
the `n=0` convenience form; explicit `n=40` preserves the historical circuit.
The three default archives and their provenance are regenerated. Historical
artifacts remain available through `manifest-round40.json` and `--legacy40`.
The widened graph has 6,017,537 gates and 6,200,446 wires, versus
5,908,241 gates and 6,091,150 wires previously: 109,296 extra gates (1.85%).

The new packed program SHA-256 is
`9779e82bb445e8044f73a1c0cf1d993e006395b3889689b61ae7d3cd3ebc1d57`.
Provenance is regenerated and checked against the packed roundtrip and the new
default manifest. It does not match the historical manifest. Intervention wire addresses
are obtained from the new provenance, rather than copied from the old graph.

## Protocol

`tfs.round63_replay` selects precisely the five domain violations in the
versioned original summary. These are *reproduce* interventions: substitute a
maximum recorded after a book/context ablation into the intact run. They do
not also remove the book/context contribution during replay.

Four natural conversations serve as controls. Their complete output trajectory
and final-state hashes must match the archived 40-bit runs. Replays may reuse
only that verified unchanged prefix; they execute every subsequent tick to
completion, without the convergence shortcut.

At every executed tick the harness compares all 171,752 raw outputs between:

1. Independent structured tensor operations, with the same maximum substitution.
2. The widened packed ReGLU graph, evaluated with its wire-bank executor.
3. Generated native C with a completed-assignment value substitution.

Bounded internal captures are also checked against the ReGLU wire bank. The
native build uses `-O0` to reduce compile time; this is a correctness experiment,
not a speed comparison. All execution is on CPU.

## Reproduction

The original checkpoint, actor data, clock and phase build artifacts are
required. `REGLU_LENS_WORKTREES` selects their worktree parent; individual
`REGLU_LENS_CHECKPOINT`, `REGLU_LENS_DATA`, `REGLU_LENS_CLOCK`, and
`REGLU_LENS_PHASE` overrides are also supported by the existing rebuilder.

```sh
export REGLU_LENS_WORKTREES=/path/to/original/ternary/.claude/worktrees
export TERN_DEVICE=cpu TERN_NO_GPU=1 TERN_THREADS=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m tfs.round63_replay build --root build/round63
python -m tfs.round63_replay replay --root build/round63 --out build/round63/results
python -m pytest -n0 -q tests/test_round63.py tests/test_reglu_lens.py
```

`native` resumes the C compilation stage after a completed graph export.
The `n=0` circuit is tested for exact identity with explicit `n=63`; explicit
40-bit execution is checked on in-domain values. Boundary checks include the old cutoff, all five archived failing
inputs, 2,000 random inputs in the wider domain, the maximum supported input,
and rejection of overflow when adding the rounding offset.

## Results

All five interventions now lie within the rounding circuit's domain. All five
complete correctly without a fault or arithmetic error, and all three
representations agree exactly on every executed tick. Final answers are
unchanged from the original out-of-domain runs, but internal scores and all
five final-state hashes change. The original excluded runs should therefore
not be treated as numerically equivalent to these valid reruns.

| Case / substituted maximum source | Padded rounding input | Old score margin | New score margin | Final answer |
| --- | ---: | ---: | ---: | --- |
| Delegate 11 + 15, book A / BC | 1,632,229,668,182 | -766,472 | -788,713 | label1, unchanged and correct |
| Delegate 7 + 12, book A / BC | 1,618,820,664,444 | -791,093 | -817,456 | label14, unchanged and correct |
| Chain 2 + 4 then + 7, book A / BC | 1,621,049,404,445 | -704,975 | -752,186 | label11, unchanged and correct |
| Delegate 11 + 15, book B / BC | 1,378,626,548,330 | 723,079 | 726,475 | label27, unchanged and correct |
| Delegate 11 + 15, book B / C | 1,353,519,795,764 | 721,647 | 732,533 | label27, unchanged and correct |

The score margin is `BOOK_B logit - BOOK_A logit` at the delegated question
header. It is a raw integer logit difference, not a probability or a measure
of final-answer accuracy. `BC` denotes the joint book/context ablation donor;
`C` denotes the context-only donor. The recipient run remains intact apart
from the substituted maximum.

The four natural controls match the archived 40-bit output trajectory and
final-state hashes exactly. Verification covers 856 natural ticks plus 660
intervention-suffix ticks: **1,516 ticks and 260,376,032 raw scalar outputs**.
An additional 25,100 internal captured values are compared in the five
intervention cycles. The unchanged prefixes are verified by the natural
controls rather than rerun redundantly for each intervention.

The focused tests passed: six tests across the rounding/provenance checks,
the available lens tests, and the native arithmetic exporter regression.
Two existing trained-artifact lens tests were skipped because their default
artifact locations are absent in the isolated worktree; the full rebuilt
model is checked explicitly by this replay instead.

Evidence: [summary](results/round63_interventions/summary.json),
[full reruns](results/round63_interventions/runs.json.gz),
[natural controls](results/round63_interventions/baselines.json.gz), and
[archive checksums](results/round63_interventions/archives.json).

These results remove the numerical exclusion for these five interventions.
They do not establish safety for all possible interventions. The widened
artifact is now the default; the original five invalid records are preserved
as historical evidence, not rewritten to imply they were valid.

## Default release

`python -m tfs.reglu_release --out build/round63-release` rebuilds all three
variants and their provenance from the original checkpoint. The default inline
archive is byte-for-byte identical to the archive used for the five native C
reruns above. The token and zero variants have 6,016,050 and 6,016,804 gates.
`python -m tfs.reglu_release_validate --root build/round63-release` compares the
regenerated programs against independent structured execution and the pinned
40-bit programs on full CPU conversations. Release downloads use a versioned
remote path and immutable revision; older checkouts continue to fetch their
original artifacts. This changes compiled arithmetic, not trained parameters.

The release check passed **11 complete conversations, 2,765 ticks and
474,894,280 raw scalar outputs**: leaf, chain and sibling-actor tasks in each
mode, plus a changed skill result in inline and token modes. Every step matches
both structured execution and the historical program of the same mode. The
disabled-skill control preserves its original behavior; it is not promoted as
an accurate agent. [Release validation](results/round63_default/validation.json)
is separate from the five native-C intervention reruns above.

The three archives and six provenance files are available under
`releases/round63-9779e82bb445` at immutable Hugging Face revision
`16e57f53e695fd057025304083f511964eaa53b7`; the repository manifest pins every
file's size and SHA-256. [Publication receipt](results/round63_default/publication.json).
The source default, packed roundtrips, provenance, revision-aware downloads,
and native Tern exporter are covered by 32 passing focused tests, with no skips.
