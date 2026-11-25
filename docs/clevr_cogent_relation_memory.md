# CLEVR-CoGenT nine-role relation memory

This first real-data probe tests whether a compact learned relation rule can
recover associations withheld from *new scenes*. It uses the official
[CLEVR-CoGenT scene annotations](https://cs.stanford.edu/people/jcjohns/clevr/),
without images or questions. The dataset supplies exact object attributes
and spatial relations; its Condition B changes color–shape combinations from
Condition A. The archive is CC BY 4.0. The
[data adapter](../examples/prepare_clevr_cogent_memory.py) pins the official
no-images ZIP by SHA-256 and selects the first 1,024 trainA scenes plus the
first 128 scenes each from valA and valB. It writes compact integer scene
facts. No dataset files are committed.

## Association and target

Each returned association has nine categorical roles:

`subject size, color, material, shape | relation | object size, color, material, shape`

The relation is one of left, right, front, or behind. Size, color, material,
shape, and relation have 2, 8, 2, 3, and 4 values respectively. The nine-role
tuple therefore fits in a 16-bit ID (36,864 possible IDs). A scene is a
**query partition**: the same description can occur in multiple scenes and
spatial position cannot be inferred from object attributes alone. Scene ID
is not one of the learned nine roles. Duplicate nine-role descriptions within
a scene collapse into one answer. Scene-local object indices are internal
graph addresses used to compose relations, not output roles; separate physical
object-pair fact recovery is measured as well.

Within each val scene, a seeded 25% sample of **unordered object pairs** is
withheld. All directed left/right/front/behind facts for a selected pair are
removed together. This prevents a trivial inverse-edge lookup from revealing
the held-out pair. All remaining facts are exact `observed` records.

The [Tern learner and evaluator](../examples/clevr_cogent_relation_memory.tern)
searches all 64 implications of the form
`r₁(i,j) AND r₂(j,k) => r₃(i,k)` across distinct training-scene objects.
It retains an implication only if every training antecedent supports it and
there are at least 64 antecedent instances. From trainA it learned four
rules: left+left=>left, right+right=>right, front+front=>front, and
behind+behind=>behind. Each had 42,366 supporting antecedents. The rules
are learned from training facts, with no validation truth or handcrafted
transitivity table. Validation inference makes **one pass** over two-hop
paths containing only observed edges; it never chains its own predictions.

For each new scene, the output memory is the union of exact observed facts
and facts inferred by those four rules, converted to nine-role tuples using
the scene's **given object attributes**. An output is labeled `observed` only
if its entire nine-role tuple is in that scene's exact observed set; otherwise
it is labeled `inferred`. Inference is a model claim, checked against the full
held-out scene graph only during evaluation.

Up to eight withheld facts per scene yield cues. Each cue has either two
missing roles, four missing roles, or four missing roles plus one changed
observed value. All nine role positions are eligible for masking or damage.
For a cue, the target answer set is **every distinct complete nine-role tuple
actually in that scene** whose known roles differ from the cue in at most
the specified error budget. Both the exact-record baseline and learned-rule
memory return all compatible tuples in their respective sets. The hidden
source tuple is only one member of the target set; source recovery and
answer-set F1 are reported separately. Three seeds control held-out pairs
and cues: 20261124, 20261125, 20261126.

## Results

![CLEVR-CoGenT answer-set F1 and source recovery](../examples/clevr_cogent_relation_memory_summary.png)

Pooled across the three seeds, the rule memory recovered **4,740/8,228
(57.6%)** withheld valA relation facts and **4,710/8,180 (57.6%)** withheld
valB facts. There were **zero false inferred relation facts** in these 256
scenes per seed. Of the valB withheld facts, 7,420 involve at least one
color–shape combination absent from the sampled trainA scenes; 4,286
(57.8%) of those were recovered. The similar rate across A and B shows the
learned spatial rule transfers when object appearances change. It does
**not** show learning to invent unseen object attributes: the attributes
of each validation scene are supplied to the memory.

| Cue condition | valA observed-only F1 → learned-rule F1 | valB observed-only F1 → learned-rule F1 | valB withheld source recovered |
| --- | ---: | ---: | ---: |
| 2 missing roles | 0.412 → **0.794** | 0.341 → **0.778** | 6.9% → **56.6%** |
| 4 missing roles | 0.637 → **0.860** | 0.615 → **0.855** | 6.9% → **56.6%** |
| 4 missing, 1 wrong | 0.801 → **0.918** | 0.789 → **0.914** | 6.9% → **56.6%** |

All returned answers in the measured conditions were in the full scene
graph: both methods had zero answer-set false positives. The learned memory
returned many additional true *inferred* tuples, but still missed about 42%
of withheld physical relation facts. Some source tuples are recovered by
the observed-only baseline even when their physical pair was withheld,
because another pair in the scene has the same nine-role description.

One valB cue from seed 20261124 contains a cyan sphere and a purple cube,
with four unknown roles and one wrong supplied material. Its withheld source
is “small cyan rubber sphere **left of** large purple rubber cube.” The
observed-only memory returned no compatible tuple; the learned-rule memory
returned that source as `inferred`. The full scene has two compatible
answers, so this example is a **partial** return-all recovery, not an exact
answer set. The raw cue and counts are in the saved log.

## Cost and limits

The implementation stores scene-local sets of nine-role tuple IDs and scans
those sets at query time. Mean distinct IDs per scene were about 60–62
observed and 70–72 after inference. A packed 16-bit tuple-ID *payload*
would be roughly 15–19 KiB per 128-scene validation split, depending on
which set is stored. This is **not measured resident memory**: Tern/Python
set overhead, scene identifiers, object attributes, relation graph, and
temporary candidate sets are excluded. The learned rule table has only
four accepted implications, but the memory still needs the scene-specific
objects and observed edges.

Saved Tern query timings include scanning both sets and exact-record
labeling, but exclude scene-memory construction. They are roughly
0.15–0.27 ms per cue per method in this small sample and are local
Python-backend timings. This implementation is not an indexed or
large-scene decoder benchmark.

The main scientific limit is that these are **three-edge spatial composition
rules**, not a learner of arbitrary nine-role categorical factors. It
recovers left/right/front/behind facts only when an observed two-hop path
supports them. CoGenT's changed colors and shapes do not make spatial
transitivity itself harder, because the new scene supplies the attributes.
This is a concrete transfer and noisy-cue retrieval result, with a clear
remaining test: learn richer factors involving categorical roles, then see
whether they improve held-out associations without rejecting legitimate
Condition B combinations.

A [follow-up experiment](clevr_cogent_closure_noise.md) measures increased
pair erasure, repeated rule closure, corrupted observed relations, and a
two-witness inference threshold.

## Reproduce

Download the official [CLEVR-CoGenT no-images ZIP](https://dl.fbaipublicfiles.com/clevr/CLEVR_CoGenT_v1.0_no_images.zip)
and run from the repository root:

```sh
uv run python examples/prepare_clevr_cogent_memory.py /path/to/CLEVR_CoGenT_v1.0_no_images.zip /tmp/tern_clevr_cogent_probe
TERN_COMPILER=python uv run python -m tern.compiler examples/clevr_cogent_relation_memory.tern --run -- /tmp/tern_clevr_cogent_probe 20261124 > examples/clevr_cogent_relation_memory_seed20261124.txt
TERN_COMPILER=python uv run python -m tern.compiler examples/clevr_cogent_relation_memory.tern --run -- /tmp/tern_clevr_cogent_probe 20261125 > examples/clevr_cogent_relation_memory_seed20261125.txt
TERN_COMPILER=python uv run python -m tern.compiler examples/clevr_cogent_relation_memory.tern --run -- /tmp/tern_clevr_cogent_probe 20261126 > examples/clevr_cogent_relation_memory_seed20261126.txt
uv run --with matplotlib python examples/summarize_clevr_cogent_memory.py /tmp/tern_clevr_cogent_probe/manifest.json examples/clevr_cogent_relation_memory_seed20261124.txt examples/clevr_cogent_relation_memory_seed20261125.txt examples/clevr_cogent_relation_memory_seed20261126.txt --output examples/clevr_cogent_relation_memory_summary.json
```

The [summary JSON](../examples/clevr_cogent_relation_memory_summary.json),
[plot](../examples/clevr_cogent_relation_memory_summary.png), and
[three raw Tern logs](../examples/clevr_cogent_relation_memory_seed20261124.txt)
are committed. The pinned archive and compact scene files stay local.
