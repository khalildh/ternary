# Frozen-trunk alignment and complete workflow protocol

This follow-up addresses the failed language512 result: 5.12833 BPB exceeded the
same-data unigram's 4.95358, and learned chunks exceeded original BPE positions.
It is an experiment, not a replacement checkpoint or a reproduction of Cartesia's
unreleased 2026 architecture.

The public [H-Net Appendix F](https://arxiv.org/html/2507.07955v2#A6) keeps a
pretrained trunk frozen and adds next-byte CE, token-boundary BCE (weight1) and
shifted token-embedding L2 (weight0.02). Its encoder/decoder are four-layer Mamba2
stacks of width1536 with large MLP adapters; training used 189B bytes. Our bounded
experiment uses width128 tanh recurrent encoder/decoder, linear adapters and the
original 88.8M-parameter integer M5c trunk. It cannot establish paper-scale quality.
The prior experiment used width64 without normalization/alignment.

The encoder, trunk output and decoder output receive row RMS normalization with
epsilon1e-6. The residual projection starts at0.01 identity. Recurrent matrices
start at0.5 identity; the down projection starts near M5c's Q16-decoded embedding
scale. All nine outer matrices remain float32, and trunk execution is unpacked
int8 plus integer row scales. This does not measure packed ternary execution.

All raw bytes remain one729-valued symbol each. The known initial BOS0 frame is
collapsed to conditioning-only symbol515; it is never executable or emitted as a
native event. Original native BOS0 still initializes the compiled runtime. All
other legacy control and skill-data events retain exact five-symbol frames.
The byte targets, supervised masks and old-token window endpoints are unchanged.
The BOS collapse removes only four conditioning positions from each document.

A real token's first byte targets the previous token embedding; its interior
bytes target its own token embedding. The initial BOS has its own teacher target,
so the first real token's start does not request a duplicate BOS chunk. Boundary
labels and frozen teacher representations are losses only: they never choose a
student chunk, supply a forward vector or condition generation on future bytes.
BPE boundaries and interior-token teacher targets may depend on later bytes;
this is a prediction target, not a causal forward input.

M5c embeddings have RMS around0.02, so raw L2 at0.02 would have little effect.
Embedding loss is therefore divided by each target's mean-square energy plus
1e-6, then averaged across selected chunks/dimensions, with weight0.02. We also
add an analogous shifted raw-trunk-hidden alignment term at0.01. This hidden loss
and target-energy normalization are explicit departures from Appendix F. Boundary
BCE uses probabilities smoothed into[1e-5,1-1e-5]; ratio loss targets4 symbols per
chunk at weight0.03. Next-symbol CE preserves forced-result exclusions.

Three controls share initialization, width, document order and update counts:

- Learned chunking, frozen trunk and all alignment terms.
- Fixed period4 chunks, the same frozen trunk and embedding/hidden alignment;
  no boundary/ratio gradient can change the fixed schedule.
- Trunk disabled: zeros replace trunk output; byte CE, boundary BCE and ratio
  loss remain. Embedding/hidden matching are disabled because they cannot train
  an absent trunk. Unused trunk/adapter allocation is reported separately.

The initial comparison budget is256 language updates per control at SGD0.03,
global norm clip1, maximum2048 source symbols. A GPU scaling check at128/512/2048
must establish safe time/memory first. Development uses validation documents32..39;
the historical32-document comparison is reported explicitly as previously
inspected. No checkpoint is promoted from short-budget likelihood alone. Subsequent
skill adaptation uses one language replay update every four updates and records
per-domain counts. Exact continuation saves architecture and global backward RNG
iteration; uninterrupted versus resumed CPU tests compare every parameter/loss.
Saturated integer backwards are discarded and retried at a signed power-of-two
scale with the same seeds, then restored in wide arithmetic before update.

`tryte_hnet_aligned_score.tern` measures forward-only likelihood on matched spans.
`tryte_hnet_cached.tern` uses one causal outer step per symbol and advances the
existing private M5c KV cache only at chosen chunks. CPU tests check nonzero-trunk
cached/full equivalence, prefix causality, private interleaved actors, and unchanged
legacy token-entry layers. GPU equivalence/timing remains a separate required check.

Whole-workflow drivers use the pinned current24 Session2 package and binding
extension, whose supported local adapters and limitations are documented in
[the binding report](skill_session2_current_binding.md). A generated complete
frame becomes an exact native event; compiled forced results are fed back before
resuming model generation. Native completion, budget exhaustion, malformed frames,
blocked events and context exhaustion are distinct statuses. The original cached
M5c baseline uses the same raw-policy/blocked-event rule. No grammar repair or
teacher-selected tool call contributes model-selected success. Supplied-action
transport/FS/isolation conformance is reported separately from learned accuracy.

Run `experiments/tryte_hnet/run_aligned.py` only with an explicit current GPU
reservation. It records sources/binaries, caps process RSS at4GiB, stops below25%
free memory, and preserves separate64-update checkpoints. The historical original
model and language512 artifacts remain immutable. Full-system measurements must
include circuit files, adapters, weight copies, KV and actor state; dense scoring
workspace is not evidence of a serving RAM advantage.
