# iKey concept activations as sparse distributed representations

The real-model test supports an SDR retrieval/memory interface, with limits on
what the code can decode or causally control. The strongest tested code has
8,192 possible positions and 160 active positions. Storing those positions at
13 bits each takes **260 bytes per vector**, compared with 512 bytes for 128
float32 ICA coordinates. Its held-out cross-model retrieval accuracy was
**93.99%**, versus **94.73%** for continuous coordinates.

Retrieving a stored full activation through that code also preserved most of
the measured cross-model factual-transfer performance: **22/65** donor first
answer tokens, versus **23/65** with continuous retrieval. Direct reconstruction
from the 128-coordinate code did not reproduce that effect. Simple permuted AND
was not a workable reversible binding operation.

The sparse-trit follow-up retains **93.80%** retrieval at **259 bytes** with
148 signed active positions. It improves approximate direction reconstruction
slightly, but does not consistently outperform binary retrieval.

A further full-activation test improves direct mapped-source factual transfer
from **2/65** with the ICA trit decoder to **12/65**, **14/65**, and **17/65**
with 160, 640, and 1,280 full-space trits. These patches decode the stored trits
and norm without a clean-activation lookup; the uncompressed reference is 23/65.

An e-means follow-up learns a 1,024-prototype codebook before coding residuals.
At 1,280 trits, native-model transfer rises from 25/65 to **29/65**, while mapped-
source transfer falls from 17/65 to **14/65**. Geometry improves, but behavioral
results are mixed; the codebook adds 20 MiB of shared learned state.

Fitting prototypes on both native and mapped-source training states reduces
mapped-source geometric error by 14%, but changes 1,280-trit mapped transfer by
**0/65** (still 14/65). Native transfer rises to **30/65**; self-reconstruction
preserves **60/65** recipient answers.

This is one experimental Qwen2.5 → Qwen3 pair, not a reproduction of the iKey
paper or a change to Tern's trained model. No LLM weights were trained.

## Models, extraction, and checks

- Qwen2.5-1.5B-Instruct, bfloat16, output of block 9/28.
- Existing local Qwen3-14B-MLX-4bit, group size 64, output of block 13/40.
- Both run through MLX/Metal on an Apple M4 Pro with 24 GiB RAM. The 14B's prefix
  and suffix weights are loaded separately; complete sequence residual states
  are preserved between them. All 40 blocks and the output head execute for
  the factual tests.
- Each model supplies 120,000 token states from 7,500 SQuAD Wikipedia passages:
  100,000 fit states and 20,000 internal held-out states. Different models get
  different articles. Separate sets of 24 articles each supply 2,048 paired
  calibration states and 2,048 paired test states. There is no article overlap
  among the four groups. Token samples within a passage are correlated.

The extraction follows [iKey's text-state convention](https://github.com/kunwuz/ikey/blob/65dc73683fa1624896ae1c03b03cb54b71b6598c/experiments/hybrid/states.py):
post-block residual output, before final model normalization; 48-token passages;
exclude the start position; shuffle rows independently. Differences from its
text defaults are MLX/checkpoint precision instead of PyTorch float32, these
model checkpoints, the article source, and 16 rather than 7 sampled positions
per passage. ICA axes are not assumed to be individually named semantic concepts.

The numerical checks passed:

| Check | Observed result |
|---|---|
| Saved activations vs normal MLX block hook, same batch size | Exact, both models |
| Manual prefix vs normal MLX block hook | Exact in all tested batches |
| Source-model split execution vs full forward logits | Exact in all four tested batches |
| Target suffix vs normal MLX suffix API | Same top token; max logit difference 0.0625 |
| Identity activation patches | Zero logit difference |
| Start tokens and factual subject offsets | Match iKey's rule for all 1,024 facts per model |
| Actual iKey PyTorch float32 hook vs saved MLX source states | Mean cosine 0.999885; relative L2 difference 1.545%, on 32 states |

Changing MLX batch size produced about 0.9–1.1% relative activation drift. The
14B check uses its normal prefix/suffix APIs; there is no float32 14B reference
or simultaneous full-weight 14B parity claim.

Unpaired alignment uses public iKey commit
`65dc73683fa1624896ae1c03b03cb54b71b6598c`, seed 20 and default refinement.
Memory adaptations preserve the formulas: chunked float64 covariance, float16
cloud storage matching the input arrays, 4,096-row state chunks, and 512-row
exhaustive nearest-neighbor tiles. A larger-tile attempt hit the GPU cap and was
discarded. The completed fit scored **0.3663**, above iKey's internal 0.25
threshold. That threshold is calibrated on name states; it is not the retrieval
accuracy below. A separate B-side 128-axis ICA basis is fitted with seed 20.

## Retrieval and storage

Queries are A states mapped into B's space, then projected into B's ICA basis.
The gallery contains the corresponding B states and 2,047 alternatives. The same
fixed projection is used for both models. Ties receive uniform expected credit.
Exact repeated causal prefixes make the same-model identity ceiling 98.73%.

| Representation | Stored bytes/vector | No-noise top-1 |
|---|---:|---:|
| 128 float32 ICA coordinates | 512 | 94.73% |
| 128 float16 ICA coordinates, decoded for cosine | 256 | 94.73% |
| 128-position SDR, 8 active indices | 7 | 67.42% |
| 2,048-position SDR, 40 active indices | 55 | 89.88% |
| **8,192-position SDR, 160 active indices** | **260** | **93.99%** |

The SDR byte counts use fixed-width packed indices: 7, 11, or 13 bits/index,
respectively, with width and sparsity stored once per table. Ordinary uint16
indices for the strongest SDR take 320 bytes; a dense bitset takes 1,024 bytes.
The actual 2,048-row strong-code file is **532,480 bytes**, plus **116 bytes** of
shared JSON metadata. All **4,194,304** packed-index overlap scores exactly
matched dense-bitset popcounts. Matching decodes one gallery tile into indices,
not a dense binary vector per record.

The float16 baseline matters: the strong SDR is nearly half the float32 payload,
but is not smaller than an equally dimensioned float16 vector. Its different
benefit is a discrete, sparse set representation usable by symbolic memory.
Shared transforms and any stored clean activations are additional storage. The
projection used here occupies 8 MiB in working memory and can be regenerated from
its seed; payload counts do not claim a reduction in total model memory.

| Added noise std. in ICA coordinates | Continuous | SDR 128/8 | SDR 2048/40 | SDR 8192/160 |
|---:|---:|---:|---:|---:|
| 0 | 94.73% | 67.42% | 89.88% | 93.99% |
| 0.1 | 94.78% | 67.04% | 89.77% | 94.21% |
| 0.25 | 94.53% | 65.33% | 88.64% | 94.06% |
| 0.5 | 93.96% | 57.34% | 85.91% | 91.95% |
| 1.0 | 91.45% | 36.59% | 68.83% | 86.29% |

Expansion greatly improves the binary code's robustness relative to direct
128/8 sparsification, but no tested SDR beats continuous matching here. The
no-noise difference for the strongest SDR is −0.74 percentage points; its paired
passage-bootstrap 95% interval is **[−1.28, −0.24]** points. This is a single
projection seed/noise realization per level, not a multi-seed performance claim.

Controls: full aligned residual cosine scores 92.19%; a separate supervised
paired linear reference scores 93.31%. Wrong label correspondences or independent
random projections collapse toward chance. Restricting alternatives to the same
token ID still gives 91.87% for continuous ICA and 91.07% for the strongest SDR.
Thus these results are not explained solely by token identity; they still do
not establish human-readable concept identities or equivalent circuits.

One CPU measurement of the NumPy all-pairs implementations took 5.57 s for
bitset overlap and 2.14 s for packed-index overlap. This is an implementation
measurement, not a claim of beating optimized continuous-vector search.

## Factual transfer and bit edits

CounterFact supplies 1,024 prompts; initial first-answer-token correctness is
155/1,024 in A and 132/1,024 in B, with 84 jointly correct facts. The test includes
128 uniformly sampled eligible swaps and a separately selected jointly-correct
subset: 191 distinct swaps total, with 65 jointly-correct swaps. The groups
partly overlap. Donor and recipient share a relation but have different first
answer tokens. This is a first-token intervention assay, not general QA accuracy.

Here the direction is B query → stored A activation, with noise std. 0.25.
Dictionary retrieval is 89.84% with continuous coordinates, 64.36% with SDR
2048/40, and **84.57% with SDR 8192/160**. The strong run uses packed indices.

| Patch method | Donor first token, jointly-correct swaps | Uniform swaps |
|---|---:|---:|
| No patch / identity patch | 0/65 | 0/128 |
| True donor activation from B | 32/65 | 10/128 |
| True donor activation mapped from A | 23/65 | 9/128 |
| Continuous retrieval → full stored activation | 23/65 | 9/128 |
| SDR 2048/40 retrieval → full stored activation | 17/65 | 8/128 |
| **SDR 8192/160 retrieval → full stored activation** | **22/65** | **9/128** |
| Random full-activation control, strong run | 2/65 | 1/128 |
| Exact 128-coordinate donor delta in the ICA subspace | 3/65 | 3/128 |
| Strong SDR heuristic backprojection into ICA subspace | 2/65 | 3/128 |

Retrieving a continuous activation via a discrete index works much better than
reconstructing an intervention from the 128-coordinate subspace with the tested
minimum-norm decoder. The latter retains the recipient's residual complement;
it cannot reproduce a full donor-state replacement. This does not prove that no
better decoder or specifically selected causal features could work.

Clearing 20% of active bits (8/40 or 32/160) under heuristic backprojection did
not change any of the 65 initially correct recipient first tokens. Its output
KL changes were similar to equal-norm random edits. The strong-code edit spreads
its energy over about **44.5 effective ICA coordinates**, rather than one named
concept. Original-state rescues restore zero KL difference. These controls
validate the patch path but do not establish precise semantic bit controls.

## Triadic memory

These tests use real activation codes in **128 synthetic associations**. They
are memory tests, not evidence of newly learned linguistic relations.

- Permuted triple AND is empty for **98.44%** of the 2048/40 bindings (92.19%
  for 8192/160). It loses information and has no general inverse.
- An explicit sparse counter tensor, using 2048/8 codes and three role indexes,
  recovers the exact missing code for **100%** of clean queries in all roles.
  At 25% independent dropout of the two query keys, exact recall remains 100%;
  at 50% dropout it is 98.44–100%, with empty query evidence recorded separately.
  Identical stored codes can still make record identity ambiguous.
- Centered real-valued circular convolution plus dictionary cleanup reaches
  98.44–100% when the correct bound record is already supplied. A **single shared
  superposition of all 128 records** reaches 84.38–88.28%, depending on the
  missing role. Cleanup memory and interference matter; this is not reversible
  binary AND.

## Sparse trits versus bits

The follow-up replaces binary top-k with **top-k by absolute projection value**,
retaining each selected sign in {-1, 0, +1}. Retrieval scores are exact signed
dot products: same-sign matches minus opposite-sign matches. This is a sparse
ternary code for extracted activations; it does not ternarize either LLM's
weights. It reuses the fitted alignment, ICA axes, projection seed, held-out
states, and exact Gaussian noise draws from the binary experiment.

A packed trit needs a 13-bit index plus one sign bit at width 8192. The equal-
activity comparison uses 160 trits (280 bytes); the storage-matched comparison
uses 148 trits (259 bytes), against 160 bits (260 bytes). Metadata, the shared
projection, and any clean-activation dictionary remain additional costs.

| Noise std. | Continuous ICA | Bits 8192/160 | Trits 8192/160 | Trits 8192/148 |
|---|---:|---:|---:|---:|
| 0 | 94.73% | 93.99% | 93.80% | 93.80% |
| 0.1 | 94.78% | 94.21% | 93.88% | 93.73% |
| 0.25 | 94.53% | 94.06% | 93.23% | 93.19% |
| 0.5 | 93.96% | 91.95% | 92.18% | 92.11% |
| 1.0 | 91.45% | 86.29% | 86.29% | 85.79% |

These are 2,048-way held-out state retrieval results, with expected credit for
uniform tie breaking. At zero noise, 160 trits minus 160 bits is -0.187 percentage
points, with a paired passage-bootstrap 95% interval of [-0.822, +0.423] points.
At noise 0.25, it is -0.834 points [-1.534, -0.110]. These single-seed intervals
are descriptive, not a multiple-comparison-corrected discovery claim. There is
**no consistent retrieval win from retaining signs** in this experiment.

Signed backprojection does improve average concept-direction cosine:
**0.9486** for 160 trits and **0.9457** for 148, versus **0.9388** for 160 bits.
The small versions improve too: 128/8 rises from 0.6089 to 0.6568, and 2048/40
from 0.8064 to 0.8322. Direction reconstruction and correct dictionary retrieval
are different metrics; neither establishes reliable causal steering.

All 20 repeated binary/continuous accuracy measurements exactly match the
previous sweep. Same-token hard-negative accuracy is 90.80% for 160 trits and
90.67% for 148, versus 91.07% for bits and 91.87% for continuous ICA.

Packed scoring matches all **4,194,304** dense-reference scores in each clean
configuration exactly. The reference uses float32 sums of at most 160 signed
unit products, which are exact integers, avoiding int8 overflow. Search itself
reads packed index/sign entries in tiles. Wrong-label, independent-projection,
same-model, sign-reversal, and same-token controls are recorded in
[`trit_retrieval.json`](../experiments/ikey_sdr/results/qwen25_15b_qwen3_14b/trit_retrieval.json).

The real-model factual assay repeats the same 191 swaps and noisy B queries
against 1,024 stored mapped-A activations. All eight shared continuous/oracle
and non-code-specific control methods match the prior binary run exactly.

| Code | Packed bytes | B→A dictionary retrieval | Donor token, jointly known | Donor token, uniform | Direct backprojection, jointly known |
|---|---:|---:|---:|---:|---:|
| Bits 8192/160 | 260 | 84.57% | 22/65 | 9/128 | 2/65 |
| Trits 8192/160 | 280 | 83.98% | 21/65 | 9/128 | 2/65 |
| Trits 8192/148 | 259 | 83.11% | 21/65 | 9/128 | 2/65 |

Continuous retrieval reaches 89.84% and transfers 23/65 jointly-known donor
first tokens. The signed codes preserve most of the retrieval-and-patching
result, but their improved direction cosine does not produce better direct
causal transfer. These small differences on 65 selected swaps do not establish
an advantage for either discrete code.

Clearing the strongest 32/160 trits leaves 64/65 recipient first tokens
correct (KL 0.001359, versus 0.001313 for equal-norm random edits).
Clearing the strongest 29/148 trits leaves 65/65 recipient first tokens
correct (KL 0.001156, versus 0.001303 for equal-norm random edits).
Both original-state rescues restore exactly zero KL. Edits still mix many ICA
coordinates; neither isolated bit nor trit edits have acquired a validated named
semantic meaning. Random controls are reproducible within each run, but differ
across code variants: retrieval tie breaking consumes different numbers of random
draws before the controls.

Signed triadic memory writes products of three signed code values into an
explicit counter tensor, and queries with products of the two known signed
values. On 128 synthetic associations of real 2048/8 activation codes, both
binary and signed versions recover **100%** of missing codes, including signs,
with clean keys and at 25% query dropout. At 50% dropout, both recover
99.22%, 100%, and 99.22% across the three missing roles. This follow-up uses a
separate fixed dropout seed and matched active-position removal masks in both
versions. Its dropout draws differ from the original binary-only memory test.
The tensor still stores associations explicitly; these results do not make
permuted AND invertible or establish learned linguistic relations.

## Compressing the full recipient-space activation

This follow-up encodes all **5,120 residual dimensions** at B's block 13, rather
than projecting through the 128 ICA coordinates. It tests 160, 640, and 1,280
active signed entries in a fixed 8,192-position Gaussian projection (seed 41).
There is **no storage-matched variant** in this follow-up.

The encoder subtracts the fixed B fitting-cloud mean, selects projections by
absolute magnitude, and stores packed indices/signs plus a float32 norm. The
decoder sums the corresponding signed projection columns, normalizes that sum,
multiplies by the stored norm, and adds the mean. It reads no clean-activation
dictionary. Projection and normalization arithmetic remain floating point;
this is a sparse-trit representation of activations, not a ternary LLM conversion.
Encoding and decoding use NumPy on CPU; model continuations use MLX on Metal.

The decoder uses the same heuristic direction estimator as the earlier trit
experiment, now across the full space. Native B donors and mapped A donors are
tested separately. Each decoded donor replaces the entire subject-position
state in B. Self-reconstruction patches instead compress and restore the
recipient's own state, to measure how much ordinary factual behavior survives.
The earlier ICA intervention retains the recipient's complementary residual
subspace and uses its ICA norm; it is a different patch construction, not a
purely dimension-controlled comparison. All six rerun baseline/ICA methods
match the previous experiment exactly.

The same 191 swaps are used: 65 jointly-known swaps and a partly overlapping
128-swap uniform group. As before, transfer measures the **first answer token**,
not complete factual answers. Direction metrics average all 1,024 fact states.
Only one subject-position activation is compressed; the other token states are
retained. No model or decoder weights are trained.

| Active trits | Native-B direction cosine | Mapped-A direction cosine | Mapped-A donor transfer | Native-B donor transfer | Recipient answer after self-reconstruction |
|---|---:|---:|---:|---:|---:|
| 160 | 0.4268 | 0.4275 | 12/65 | 6/65 | 59/65 |
| 640 | 0.6073 | 0.6079 | 14/65 | 22/65 | 60/65 |
| 1,280 | 0.6826 | 0.6832 | 17/65 | 25/65 | 62/65 |

Full-space coding improves direct transfer over the tested ICA-only decoder,
with a remaining gap to uncompressed patches. The uniform group matches the
uncompressed mapped-A count at 1,280 trits (9/128); that does not establish
complete behavioral equivalence.

References: uncompressed mapped A transfers **23/65**, uncompressed native B
**32/65**, the exact ICA donor delta **3/65**, and the earlier ICA trit
backprojection **2/65**. The uncompressed recipient preserves **65/65** answers.
The earlier trit **retrieval plus clean full-activation lookup** transfers 21/65;
that method retains a separate activation dictionary and is not compressed-only
decoding.

Uniform-group transfer and retention:

| Active trits | Mapped-A donor transfer | Native-B donor transfer | Recipient answer after self-reconstruction |
|---|---:|---:|---:|
| 160 | 5/128 | 5/128 | 18/128 |
| 640 | 7/128 | 10/128 | 19/128 |
| 1,280 | 9/128 | 9/128 | 20/128 |

The uncompressed uniform-group references are 9/128 mapped-A transfers,
10/128 native-B transfers, and 20/128 correct recipient answers.

For 160 active trits, equal-magnitude isotropic random corruption preserves 64/65
recipient answers (KL 0.0631); reconstruction preserves
59/65 (KL 0.1905).
For 1,280 active trits, equal-magnitude isotropic random corruption preserves 64/65
recipient answers (KL 0.0327); reconstruction preserves
62/65 (KL 0.1221).
Restoring the original recipient state restores zero KL. This is a patch-path
control, not evidence of a discovered semantic mechanism.

The actual code payloads plus one stored norm take **284, 1,124, and 2,244 bytes**
per activation. These figures exclude the shared 20 KiB mean and **320 MiB**
float64 Gaussian projection used by this implementation. The projection is
regenerable from its seed, but that does not remove its working-memory cost.
The uncompressed float32 state takes 20,480 bytes. A small dictionary may use
less total memory than this explicit large-projection implementation despite
its larger per-vector records; these are not end-to-end memory or speed wins.

[Full results, per-swap outcomes, payload hashes, and reconstruction metrics](../experiments/ikey_sdr/results/qwen25_15b_qwen3_14b/interventions_full_trits.json)
are recorded. Larger code widths, structured projections, fitted decoders,
and alternative amplitude quantization remain untested. One model pair, one
projection seed, and this selected factual assay do not establish a general
limit on ternary compression.

## E-means prototypes plus sparse-trit residuals

This follow-up uses the **official, unmodified Faiss 1.16.0 `NumpyEmeans`**
implementation from the [pinned release](https://github.com/facebookresearch/faiss/tree/6ccfd5f9be2283ebc037564bb45c6ba63b71e96a/contrib/e_means),
implementing [Bessa et al.'s e-means](https://arxiv.org/abs/2611.09501).
It is not the repo's older integer HTM adaptation or Lloyd's algorithm renamed.

The codebook is fitted on the first **100,000 existing B fitting states**, each
5,120-dimensional, with **1,024 centroids, three epochs, and seed 41**. No
CounterFact states, prompts, labels, or held-out article states enter fitting.
The library selects batch 4096 and initial EMA step 0.301341, with its cosine
schedule, mass-based revival, and last-pass mean finalization. LLM weights stay
fixed. This fits continuous prototypes, not ternary model weights.

Each activation gets a two-byte nearest-prototype index. The remaining residual
is encoded by the same 8192-wide, 160/640/1280-active signed projection as before,
plus its float32 norm. Decoding selects the learned prototype and adds the
reconstructed residual. **This adds a learned real-valued codebook.** It does not
look up a clean held-out activation, but it is not a trit-only decoder with no
shared learned state. Prototype-only patches measure what the codebook supplies
without any residual code. No storage-matched variant is added.

Fitting took **12.85 s** with four CPU threads; this excludes activation
extraction and model interventions. On 2,048 held-out states, prototype squared
error is **4369.22**, versus **5885.46** for the fitting mean
(**25.76% lower**). This is not a timing or quality comparison against Lloyd.

Native-B factual-state direction cosine, averaged over all 1,024 states:

| Active trits | Plain full-state code | E-means plus residual |
|---|---:|---:|
| 160 | 0.4268 | 0.5176 |
| 640 | 0.6073 | 0.6683 |
| 1,280 | 0.6826 | 0.7315 |

Factual transfer on the same **65 jointly-known swaps**:

| Active residual trits | Plain mapped-A transfer | E-means mapped-A transfer | Plain native-B transfer | E-means native-B transfer |
|---|---:|---:|---:|---:|
| 160 | 12/65 | 6/65 | 6/65 | 17/65 |
| 640 | 14/65 | 11/65 | 22/65 | 25/65 |
| 1,280 | 17/65 | 14/65 | 25/65 | 29/65 |

In this jointly-known group, e-means increases native-B transfer at all three
densities, but reduces mapped-A transfer. The uniform group below is mixed, and
self-reconstruction loses slightly more correct answers. Lower geometric error
therefore does not make this a consistent behavioral improvement.

Uncompressed references remain 23/65 for mapped A and 32/65 for native B.
These measure the donor first answer token, not a complete generated answer.

Prototype-only patches transfer **0/65** from mapped A and
**1/65** from native B; prototype-only self-reconstruction
preserves **42/65** recipient answers.

Uniform **128-swap** group (partly overlaps the jointly-known group):

| Active residual trits | Plain mapped-A transfer | E-means mapped-A transfer | Plain native-B transfer | E-means native-B transfer |
|---|---:|---:|---:|---:|
| 160 | 5/128 | 7/128 | 5/128 | 9/128 |
| 640 | 7/128 | 7/128 | 10/128 | 9/128 |
| 1,280 | 9/128 | 7/128 | 9/128 | 10/128 |

Self-reconstruction on the 65 initially correct recipient answers:

| Active trits | Plain codec retained | E-means codec retained |
|---|---:|---:|
| 160 | 59/65 | 55/65 |
| 640 | 60/65 | 59/65 |
| 1,280 | 62/65 | 61/65 |

All six repeated baseline/ICA methods reproduce exactly; the original-state
restoration has zero KL. The codebook is a **20 MiB shared cost**, in addition to
the existing 320 MiB explicit Gaussian projection. Per-activation records are
286, 1,126, or 2,246 bytes, including centroid ID and norm. These costs are not
hidden in the per-code storage figures. The learned codebook file remains in
local build artifacts; its SHA-256 is in the committed fit manifest.

The first combined test process encountered a native crash with Faiss and
PyTorch loaded together. Fitting now runs in a separate process; model execution
uses NumPy nearest-centroid assignment and never imports Faiss. Its centroid
indices match Faiss **exactly on all 4,096 checked held-out/native/mapped states**;
floating-point distance values are not bit-identical. All 17 targeted tests then
pass in the same process. This isolation is part of the rerun instructions.

[Fit recipe and source hashes](../experiments/ikey_sdr/results/qwen25_15b_qwen3_14b/emeans_fit.json),
[assignment parity](../experiments/ikey_sdr/results/qwen25_15b_qwen3_14b/emeans_assignment_validation.json),
and [full intervention results and per-swap outcomes](../experiments/ikey_sdr/results/qwen25_15b_qwen3_14b/interventions_emeans_trits.json)
are included. One codebook size and seed are tested; improved geometric error
does not by itself establish better causal transfer or semantic interpretability.

## Joint native and mapped-source e-means fitting

The joint variant trains the same 1,024-prototype codebook on **100,000 native B
fitting states plus 100,000 A fitting states mapped into B's full 5,120-dimensional
space**, using the existing fixed iKey alignment. The codebook still occupies
20 MiB. It uses the same seed 41 and three epochs, with no CounterFact or held-out
article states in fitting. Neither LLM is retrained.

The total training sample grows from 100,000 to 200,000. Faiss's automatic recipe
therefore changes batch size from 4096 to 8192 and initial step from 0.301341 to
0.411787. Both runs have 75 updates. This comparison changes training coverage
and amount, not just the input domain at an equal compute budget. Fitting takes
24.74 s versus 12.85 s for B-only fitting; extraction and model tests are excluded.

On the same 2,048 held-out states per domain, nearest-prototype squared error is:

| Domain | B-only codebook | Joint codebook |
|---|---:|---:|
| Native B | 4369.22 | 4455.56 |
| Mapped A | 4462.04 | 3830.64 |

Mapped-A error decreases about 14.15%; native-B error increases about 1.98%.
The model tests use the same swaps, decoder, norm storage, code densities and
unchanged checkpoints as the earlier runs. Joint prototype assignments match
Faiss exactly on the same 4,096 checked states.

Donor first-answer-token transfer on the **65 jointly-known swaps**:

| Active residual trits | Plain mapped A | B-only prototypes: mapped A | Joint prototypes: mapped A | Plain native B | B-only prototypes: native B | Joint prototypes: native B |
|---|---:|---:|---:|---:|---:|---:|
| 160 | 12/65 | 6/65 | 6/65 | 6/65 | 17/65 | 15/65 |
| 640 | 14/65 | 11/65 | 12/65 | 22/65 | 25/65 | 27/65 |
| 1,280 | 17/65 | 14/65 | 14/65 | 25/65 | 29/65 | 30/65 |

Joint fitting gives only a small mapped-source change in this group: 6/11/14
becomes 6/12/14 across the three densities. Native transfer becomes 15/27/30
versus 17/25/29 with B-only prototypes, and self-reconstruction remains lossy.
Better mapped-source geometric coverage has not closed the factual-transfer gap.

Uncompressed references are 23/65 for mapped A and 32/65 for native B. These
are first-token interventions at a single subject position, not complete QA
accuracy or a compression test of all model states at once.

Uniform **128-swap** group:

| Active residual trits | Plain mapped A | B-only prototypes: mapped A | Joint prototypes: mapped A | Plain native B | B-only prototypes: native B | Joint prototypes: native B |
|---|---:|---:|---:|---:|---:|---:|
| 160 | 5/128 | 7/128 | 5/128 | 5/128 | 9/128 | 5/128 |
| 640 | 7/128 | 7/128 | 8/128 | 10/128 | 9/128 | 9/128 |
| 1,280 | 9/128 | 7/128 | 8/128 | 9/128 | 10/128 | 10/128 |

Recipient self-reconstruction on the 65 initially correct answers:

| Active trits | Plain full-state code | B-only prototypes | Joint prototypes |
|---|---:|---:|---:|
| 160 | 59/65 | 55/65 | 56/65 |
| 640 | 60/65 | 59/65 | 58/65 |
| 1,280 | 62/65 | 61/65 | 60/65 |

Joint prototypes alone transfer 1/65 mapped-source and 1/65 native
donor first tokens; self-reconstruction preserves 41/65 answers.
All six baseline/ICA controls reproduce exactly and original-state restoration
has zero KL. Actual packed-code, norm, and prototype-index files match their
recorded hashes. There is no storage-matched variant: per-state sizes and shared
decoder/codebook sizes are unchanged from the B-only e-means variant.

[Joint fit manifest](../experiments/ikey_sdr/results/qwen25_15b_qwen3_14b/emeans_joint_fit.json),
[assignment parity](../experiments/ikey_sdr/results/qwen25_15b_qwen3_14b/emeans_joint_assignment_validation.json),
[held-out domain comparison](../experiments/ikey_sdr/results/qwen25_15b_qwen3_14b/emeans_domain_comparison.json),
and [full joint intervention results](../experiments/ikey_sdr/results/qwen25_15b_qwen3_14b/interventions_emeans_joint_trits.json)
are included. The runs use one seed and codebook size; differences on this
selected factual assay do not establish general superiority of either fitting
mixture or semantic interpretation of the centroids.

## Artifacts and limits

[Code and rerun commands](../experiments/ikey_sdr/README.md),
[recorded results and input/model hashes](../experiments/ikey_sdr/results/qwen25_15b_qwen3_14b/),
and [targeted tests](../tests/test_ikey_sdr.py), including
[full-state codec tests](../tests/test_ikey_full_trits.py) and
[e-means codec tests](../tests/test_ikey_emeans.py), are included. Seventeen tests
passed locally. CI was canceled at the user's request and was not rerun for the
sparse-trit, full-activation, and e-means extensions. Large model/data/activation files
remain outside Git. The token trace contains eight sampled positions per held-out passage at the selected
layer, not a full layer-by-layer circuit trace.

The evidence supports a compact discrete retrieval index and explicit
associative memory on this model pair. It does not establish superior noise
robustness over continuous vectors, lossless binary/ternary inversion, named-concept
editing, broad causal completeness of ICA, or Tern model integration.
