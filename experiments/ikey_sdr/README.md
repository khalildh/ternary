# iKey activations as sparse distributed representations

[Measured results](../../docs/ikey_sdr.md): binary 8192/160 retains 93.99%
cross-model retrieval at 260 bytes per vector; sparse ternary 8192/148 retains
93.80% at 259 bytes. Full 5,120-dimensional activation compression improves
direct mapped-source first-token transfer to 17/65 at 1,280 trits, versus 2/65
with the ICA-only decoder and 23/65 uncompressed. The report includes controls
and limits. The e-means follow-up improves native-model transfer while reducing
mapped-source transfer in the jointly-known group; its shared codebook is counted.

A real-model experiment, separate from Tern's training/runtime. Python is used
for the MLX model hooks, public iKey/PyTorch implementation, Hugging Face and
Arrow data interfaces. No language-model weights are trained.

## Protocol

- Model A: Qwen2.5-1.5B-Instruct, bfloat16, layer 9/28.
- Model B: an existing local Qwen3-14B-MLX-4bit, group size 64, layer 13/40.
- SQuAD Wikipedia contexts: 7,500 disjoint passages per model, 48 tokens each,
  16 sampled positions per passage, independently shuffled. There are 100,000
  fitting states and 20,000 internal held-out states per model. The two fitting
  sets use different articles. These are correlated token samples, not 120,000
  independent documents.
- Separate validation articles provide 2,048 paired calibration states and
  2,048 paired test states. Neither their pairs nor identities enter iKey.
  A **separate supervised linear reference** uses the calibration pairs.
- Unpaired alignment uses iKey commit
  `65dc73683fa1624896ae1c03b03cb54b71b6598c`, one seed (20), with its default
  refinement. A chunked float64 covariance calculation replaces the original
  full-matrix allocation, preserving the formula. The large clouds are stored
  in float16 (the source arrays already use float16); upstream arithmetic
  converts each chunk to float32. Exhaustive nearest-neighbor comparisons use
  512-row tiles and state operations use 4,096-row chunks to fit the GPU cap. This is not a reproduction
  of the published model pairs, datasets, seed sweep, or benchmark.
- A separate 128-axis iKey ICA basis is fitted on B's fitting data. A is first
  mapped into B's residual space; both are projected through the same basis.
  ICA axes here are **not manually validated named concepts**.
- Fixed shared Gaussian projections and exact top-k produce 128/8, 2048/40,
  and 8192/160 bit codes. Dense-bitset overlap uses packed AND + popcount;
  the stronger-version rerun uses exact intersections of packed active indices.
  Tied retrieval scores receive uniform expected credit, not first-index wins.
- The sparse-trit extension keeps the largest **absolute** projections and their
  signs. Scores are same-sign matches minus opposite-sign matches. It reuses
  the binary experiment's axes, projections, held-out states, and exact noise
  draws. Besides equal activity (8192/160), 8192/148 matches the binary storage
  budget: 259 versus 260 bytes. Each trit stores a 13-bit index and one sign bit.
  All 4,194,304 clean-query scores per configuration are checked against exact
  dense signed dot products; packed search does not expand the stored codes.
- Compare continuous cosine and binary overlap at Gaussian noise standard
  deviations 0, .1, .25, .5, and 1 in the whitened concept space. Include
  shuffled identities, independent-projection controls, same-model retrieval,
  a paired-alignment reference, and same-token hard negatives. Differences use
  paired bootstrap intervals resampling whole passages rather than tokens.
- CounterFact subject-state patches run the **complete** target model. Compare
  full continuous patches, ICA-subspace deltas, continuous and SDR dictionary
  retrieval, approximate binary backprojection, matched-norm random edits,
  ablations and restoration controls. Report a predetermined uniform subset
  and a separately labelled subset of facts for which both models predict the correct first answer token. This
  measures first-token transfer, not complete factual-answer accuracy.
- Associative-memory tests use real activation codes but synthetic triples.
  Compare permuted AND, real-valued circular convolution with dictionary
  cleanup, and an explicit sparse counter tensor indexed in all three roles.
  Tensor tests include missing bits in the two query keys.

The full-activation follow-up uses all 5,120 recipient residual coordinates,
a fixed fitting-cloud mean, and 8192/160, /640, and /1280 codes. It stores one
float32 norm per state and decodes directly from packed indices/signs; there is
no clean-state lookup or storage-matched variant. Native-B and mapped-A donors,
recipient self-reconstruction, matched-magnitude random errors, and original-state
restoration are tested on the same predetermined swaps. Per-swap outcomes and
actual compressed-file hashes are recorded. Shared projection working memory
is counted separately from per-vector storage in the report.

The e-means follow-up uses the official Faiss 1.16.0 `NumpyEmeans`: 1,024
prototypes fitted on B's first 100,000 fitting states, three epochs, seed 41.
It compares prototype-only decoding with prototype-plus-sparse-trit residuals.
The model's weights stay fixed, and factual states never enter codebook fitting.
The 20 MiB real-valued shared codebook and two-byte prototype IDs are counted.
Run fitting and model intervention as **separate Python processes**, as below:
loading Faiss and the installed PyTorch build together crashed in the initial
combined tests on this Mac. Runtime assignment uses NumPy instead; all 4,096
checked prototype indices match Faiss exactly. The joint variant adds the first
100,000 mapped-A fitting states to all 100,000 B states, keeps 1,024 prototypes
and three epochs, and saves separate `emeans_joint_*` artifacts. The automatic
batch/step recipe changes with the doubled training-set size.

## Extraction checks

Before alignment, the runner checks start tokens and all 1,024 CounterFact
subject offsets against iKey's rules. A temporary hook on the ordinary MLX
forward captures the same block output (the normal truncated model API for the
14B, plus a separate normal-suffix-API check); it is compared with the manual prefix,
custom intervention forward, and sampled states saved to disk. Several batch
sizes expose batch-dependent numerical drift. The original layer is restored
in a `finally` block.

A separate process loads the 1.5B checkpoint in PyTorch float32 and uses iKey's
actual `capture()` hook. This measures numerical differences against the MLX
bfloat16 execution; bit equality is not assumed. The quantized 14B is checked
against its normal MLX execution, not against nonexistent local float32 weights.
These implementation checks do not establish successful cross-model alignment.

## What the experiment cannot assume

Neither binarization nor sparse ternarization has an inverse. Positive scalar multiples get identical top-k
codes. `backproject()` sums active projection directions and normalizes; it is
an approximate direction estimator, not an inverse rotation. Exact clean-vector
retrieval requires a separate continuous-vector dictionary, whose storage must
be counted. ICA reconstruction affects only its 128-dimensional subspace.

An expanded bit does not correspond to a single ICA coordinate. Random expansion
can change the geometry and robustness of matching, but cannot create information.
An 8192-position dense bitset is 1024 bytes, but storing its 160 active indices
at 13 bits each takes **260 bytes**, nearly half of 128 float32 coordinates
(512 bytes). Ordinary uint16 indices take 320 bytes. A float16 coordinate
baseline takes 256 bytes. The codec stores fixed-width sorted indices and
compares them without expanding each record into a dense bitset. Width and k
are shared table metadata. Projection matrices and clean-vector dictionaries
are additional storage; the projection can be regenerated from its fixed seed.

Matching token states is not by itself semantic concept discovery. Same-token
hard negatives help distinguish lexical identity from contextual matching.
Similarity traces are descriptive, not causal circuit maps. Restoring an exact
original state tests the patch mechanism, not independent discovery of a mechanism.

## Run

Use a dedicated environment with NumPy, SciPy, PyTorch, MLX, mlx-lm,
Transformers, huggingface_hub, PyArrow and pytest. Install versions compatible
with your Mac. `versions.txt` in the result artifacts records the actual run.
The exact tested dependencies are in `requirements.txt`.
Large data, activations and checkpoints belong under ignored `build/` or `runs/`.

```sh
git clone https://github.com/kunwuz/ikey build/ikey-upstream
git -C build/ikey-upstream checkout 65dc73683fa1624896ae1c03b03cb54b71b6598c
python -m experiments.ikey_sdr.prepare --out build/ikey-sdr-run --stage data
python -m experiments.ikey_sdr.prepare --out build/ikey-sdr-run --stage a
python -m experiments.ikey_sdr.prepare --out build/ikey-sdr-run --stage b \
  --model-b /path/to/Qwen3-14B-MLX-4bit
python -m experiments.ikey_sdr.fit --out build/ikey-sdr-run \
  --upstream build/ikey-upstream --stage align
python -m experiments.ikey_sdr.fit --out build/ikey-sdr-run \
  --upstream build/ikey-upstream --stage axes
python -m experiments.ikey_sdr.evaluate --out build/ikey-sdr-run
python -m experiments.ikey_sdr.intervene --out build/ikey-sdr-run
python -m experiments.ikey_sdr.storage --out build/ikey-sdr-run
python -m experiments.ikey_sdr.intervene --out build/ikey-sdr-run \
  --bits 8192 --active 160 --packed-indices --tag 8192
python -m experiments.ikey_sdr.evaluate_trits --out build/ikey-sdr-run
python -m experiments.ikey_sdr.intervene --out build/ikey-sdr-run \
  --bits 8192 --active 160 --trits --tag trits_8192_160
python -m experiments.ikey_sdr.intervene --out build/ikey-sdr-run \
  --bits 8192 --active 148 --trits --tag trits_8192_148
python -m experiments.ikey_sdr.intervene_full_trits --out build/ikey-sdr-run
python -m experiments.ikey_sdr.fit_emeans --out build/ikey-sdr-run
python -m experiments.ikey_sdr.fit_emeans --out build/ikey-sdr-run --validate-assignment
python -m experiments.ikey_sdr.intervene_full_trits --out build/ikey-sdr-run --emeans
python -m experiments.ikey_sdr.fit_emeans --out build/ikey-sdr-run --joint
python -m experiments.ikey_sdr.fit_emeans --out build/ikey-sdr-run --joint --validate-assignment
python -m experiments.ikey_sdr.intervene_full_trits --out build/ikey-sdr-run --emeans-joint
python -m experiments.ikey_sdr.provenance --out build/ikey-sdr-run
python -m pytest -o addopts= -q tests/test_ikey_sdr.py tests/test_ikey_full_trits.py tests/test_ikey_emeans.py
```

Model loading is sequential. Activation extraction runs just the model prefix.
For the 14B answer tests, prefix and suffix weights are loaded separately; the
entire sequence's intermediate residual state is cached in float32. All 40
transformer layers and the output head still execute. Suffix attention retains
access to every token position. This avoids loading all 8.3 GB of weights at once. MLX has an explicit memory/cache limit, and model execution stops
if macOS reports less than 25% free memory. The 14B source is fingerprinted by
file content rather than assuming a repository revision for an LM Studio copy.

The extraction conventions and memory-bounded numerical adapters are derived
from iKey. Its MIT notice is retained in `IKEY_LICENSE.txt`.
