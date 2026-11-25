# CLEVR-CoGenT relation memory: missing and wrong edges

This follow-up to the [nine-role relation-memory probe](clevr_cogent_relation_memory.md)
tests two limits of its learned spatial rules: increasing erasure and erroneous
stored evidence. The same trainA scenes and learned implications are used in
every run. The model learns four transitivity implications from training scenes;
it does not receive a handcrafted rule table. All learning, perturbation,
inference, and scoring run in [Tern](../examples/clevr_cogent_relation_memory.tern).
Python only prepares official scene annotations and summarizes Tern logs.

## Method

The [data adapter](../examples/prepare_clevr_cogent_memory.py) selects 1,024
trainA scenes and 128 scenes each from valA and valB. The official no-images
CLEVR-CoGenT archive and its pinned SHA-256 are described in the first probe.
Validation object attributes are supplied. Each scene remains a separate
query partition; there is no learning of a global object ID or new attribute.

For clean erasure, 25%, 50%, or 75% of unordered object pairs are selected
with a nested seeded mask. Both directions of a selected pair are withheld.
The learner's readout either makes one two-hop inference pass, or repeats
inference until no new relations appear (at most 16 rounds). The four learned
rules are identical in all 18 runs. Three seeds, 20261124–20261126, control
pair selection and query cues.

For the wrong-edge test, erasure is 25%. A separate seeded draw selects 5%
or 10% of *remaining observed unordered pairs* and reverses either their
horizontal or depth relation in both directions. This leaves one wrong
relation per directed pair and retains the other spatial axis. The clean
0% corruption case is included. Inference requires either one two-hop
intermediate object or at least two distinct intermediate objects supporting
the same directed relation. It then uses one pass or closure. Within each
corruption level and seed, these four readouts have identical observed facts
and cues. Corrupted runs use scene-specific random streams; the clean 0%
series comes from the earlier erasure sweep, so changes across corruption
levels are not paired scene by scene.

Ground truth is the full uncorrupted scene graph. A false relation fact is
any stored or inferred directed relation absent from that graph. “False facts
added by rules” subtracts the initially corrupted stored facts from the
final false-fact count. This subtraction does not claim that the remaining
inferences are statistically independent. Queries use all distinct compatible
nine-role tuples in the full scene as their answer set, including when four
roles are missing and one supplied role is wrong. `observed` means an exact
tuple is in the stored set; with corruption, that label certifies storage,
**not truth**. Query F1 is computed against uncorrupted ground truth.

## Clean erasure and closure

![Erasure and closure sweep](../examples/clevr_cogent_closure_summary.png)

| Erased pairs | valA facts recovered, one pass → closure | valB facts recovered, one pass → closure | valB noisy-cue F1, one pass → closure |
| --- | ---: | ---: | ---: |
| 25% | 57.6% → 59.0% | 57.6% → 58.6% | 0.914 → 0.916 |
| 50% | 36.7% → 39.7% | 38.2% → 40.8% | 0.785 → 0.794 |
| 75% | 11.6% → 13.7% | 10.5% → 12.3% | 0.464 → 0.480 |

These are pooled counts over three seeds, not the mean of seed percentages.
There were zero false inferred relation facts in the clean runs. Closure
converged within four rounds, so the 16-round limit did not truncate it.
At 75% erasure, most missing pairs have no usable supported path; further
rounds cannot recover them from these rules.

## Wrong observed relations

![Corruption and witness sweep](../examples/clevr_cogent_noise_summary.png)

The table gives pooled **valB** results over three seeds. All runs erase 25%
of pairs. “New false” excludes wrong facts already in the observed records.
F1 is the all-answer score on cues with four missing roles and one wrong role.

| Corrupted observed pairs | Readout | Erased facts recovered | New false facts | Noisy-cue F1 |
| --- | --- | ---: | ---: | ---: |
| 0% | one pass, 1 witness | 57.6% | 0 | 0.914 |
| 0% | closure, 1 witness | 58.6% | 0 | 0.916 |
| 0% | one pass, 2 witnesses | 30.7% | 0 | 0.854 |
| 0% | closure, 2 witnesses | 31.9% | 0 | 0.857 |
| 5% | one pass, 1 witness | 59.6% | 1,772 | 0.887 |
| 5% | closure, 1 witness | 63.7% | 3,324 | 0.878 |
| 5% | one pass, 2 witnesses | 30.3% | 46 | 0.838 |
| 5% | closure, 2 witnesses | 32.1% | 78 | 0.841 |
| 10% | one pass, 1 witness | 61.7% | 3,246 | 0.865 |
| 10% | closure, 1 witness | 69.0% | 6,038 | 0.852 |
| 10% | one pass, 2 witnesses | 30.1% | 170 | 0.823 |
| 10% | closure, 2 witnesses | 33.3% | 372 | 0.829 |

The rising true-fact recovery with corruption is misleading on its own:
wrong edges create extra paths, and many more **false** paths. At 10%,
closure with one witness added 6,038 false valB relation facts, on top of
1,200 wrong stored facts. Two witnesses cut the new false facts to 372 under
closure, but recovered only 33.3% of erased valB facts. Its lower F1 shows
that this simple reliability gate is too conservative for the current task.
With corruption, the best F1 belongs to one pass with one witness, despite
its much larger false-fact count. This is a task-dependent
precision–recall tradeoff, not an overall win for the stricter gate.

## Implications and limits

More closure rounds give limited help when edges are missing and propagate
errors when edges are wrong. Two intermediate objects provide a useful
confidence signal but can share an underlying bad edge; they are not a proof
of correctness. A stronger next test would learn a calibrated relation
confidence or detect inconsistent edges before closure, and score it on the
same paired seeds and answer sets. This probe still learns only spatial
composition over scene-local object indices. It does not demonstrate an
arbitrary nine-role learner or language generation.

## Reproduce

Prepare data as in the [original probe](clevr_cogent_relation_memory.md#reproduce).
Run from the repository root. The following reproduces one clean and one
corrupted configuration; the committed logs cover all seeds and settings.

```sh
TERN_COMPILER=python uv run python -m tern.compiler examples/clevr_cogent_relation_memory.tern --run -- /tmp/tern_clevr_cogent_probe 20261124 50 16 > examples/clevr_cogent_closure_seed20261124_p50_r16.txt
TERN_COMPILER=python uv run python -m tern.compiler examples/clevr_cogent_relation_memory.tern --run -- /tmp/tern_clevr_cogent_probe 20261124 25 16 10 2 > examples/clevr_cogent_noise_seed20261124_c10_r16_w2.txt
uv run --with matplotlib python examples/summarize_clevr_cogent_closure.py examples --output examples/clevr_cogent_closure_summary.json
uv run --with matplotlib python examples/summarize_clevr_cogent_noise.py examples --output examples/clevr_cogent_noise_summary.json
```

The [clean summary](../examples/clevr_cogent_closure_summary.json),
[corruption summary](../examples/clevr_cogent_noise_summary.json), and raw
Tern logs in `examples/clevr_cogent_{closure,noise}_seed*.txt` are committed.
The ZIP and prepared scene files are not.
