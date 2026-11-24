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
start at0.5 identity; query/key use independent seeded random projections, and
the down projection starts near M5c's Q16-decoded embedding scale. A training-only
three-step structural probe exposed identity-query/key collapse to BOS alone;
this initialization was corrected before the adaptation/control comparison. All nine outer matrices remain float32, and trunk execution is unpacked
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

The initial comparison budget is128 language updates per control at SGD0.03,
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


## Initial structural and memory results

The full original M5c GPU cache check passed with maximum learned-mode logit
error2.9802322387695312e-8 and fixed-mode error0 against the full causal forward.
After the router initialization correction, the first2044-symbol training window
selected821 chunks instead of1. Three2048-limit updates took0.42/1.24/1.39s and
peaked at1,147,072 KiB sampled process-group RSS, with45% minimum system free memory.
These are structural/scaling measurements, not aligned model-quality evidence.

The first intended128-update learned-control run stopped at the25% free-memory
guard after10 unsaved updates: minimum24%, sampled RSS1,425,552 KiB. A second
attempt with eight-update processes and GC256MiB stopped after three updates:
minimum22%, sampled RSS1,062,656 KiB. Both guards removed all owned children; no
aligned quality checkpoint was saved. The historical language512 checkpoint is
unchanged, and the matched control/skill-quality comparison is still incomplete.

A source audit identified a potential cause of RSS under-accounting: native Metal
retains512MiB no-copy heap windows at the default256MiB stride, while the GC keeps
swept pages for reuse. Overlapping resource lengths can exceed live tensor bytes.
The existing child-process setting `TERN_METAL_HEAP_WINDOW_MB=16` changes only
mapping granularity; `TERN_METAL_HEAP_TRACE=1` reports retained windows and sampled
`device.currentAllocatedSize`. The next pilot must verify identical numeric arrays
at both settings and record mapping intervals, RSS and system memory. No conclusion
about physical Metal peak follows from address lengths alone. Activation/attention
recomputation will be considered separately after this mapping-only comparison.


The mapping-only pilot subsequently passed exact equality for all nine saved
parameter arrays, architecture metadata and every non-timing metric after three
512-limit updates. Default256MiB versus16MiB stride retained2,147,483,648 versus
1,610,612,736 bytes of window resources; unique mapped address spans were
1,342,177,280 versus872,415,232 bytes. These overlap-aware mapping quantities are
not physical memory. The16-update2048 growth probe then completed in14.962s of
measured update time, with sampled RSS1,204,176 KiB, OS peak footprint1,373,734,568
bytes and57% minimum free memory. Its highest sampled device allocation at window
creation was3,413,704,704 bytes. This verifies numerical equivalence of the mapping
change and a bounded memory improvement, not an exact peak GPU-memory measurement.

Matched controls now use128 scheduled document windows each, in32-window processes.
Fully masked prefixes are skipped without an optimizer update while retaining the
global document/RNG iteration; actual updated windows and supervised bytes are
reported separately. An independent evaluation case receives a fresh Calls context:
a new epoch on an existing ledger intentionally does not reset its global budget.
The wrapper preserves shared budgets for actors within the same conversation.

Native supplied-action skill conformance previously labeled CPU-only was corrected:
explicit compiled GPU-kernel launches require Metal even with `TERN_DEVICE=cpu`.
The binding report records exact commands and corrects device/exclusivity claims;
its exact event results remain unchanged. CPU-only skill tests use the interpreter
with `TERN_NO_GPU=1`. This distinction does not affect the separate CPU H-Net math,
causality or numerical-gradient tests.
