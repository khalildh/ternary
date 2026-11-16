# Alignment controls, November16,2026

The aligned prototype has **no quality advantage at this budget**. The learned
trunk model is worse than both its trunk-disabled control and the same-data
unigram. Original M5c remains the recommended model. The new implementation fixes
normalization, causal representation alignment, cached inference and complete
compiled-workflow transport; these implementation results do not establish useful
model quality.

All three controls used128 scheduled training-document prefixes, **127 actual
optimizer updates**,146,507 supervised raw bytes and146,892 total supervised
symbols. Global iteration75 had a fully masked prefix and was skipped without
updating. Each used width128, SGD0.03, norm clip1, maximum2048 source symbols and
the same initialization/order. The learned/fixed controls retain the frozen
88,787,712-parameter trunk; the outer network has465,152 float32 parameters.
See the [alignment protocol](../../tryte_hnet_alignment.md) for losses, shifted
teacher targets, paper departures, exact resume, device correction and budgets.

| Historical32-document comparison | Original M5c | Learned chunks | Fixed period4 | Trunk disabled | Unigram128 |
|---|---:|---:|---:|---:|---:|
| Supervised raw bytes |34,735|34,735|34,735|34,735|34,735|
| Bits per byte, lower is better |0.974881|5.591994|5.536245|5.441957|4.971201|
| Trunk positions |9,402|5,748|9,530|0 executed|—|
| Measured update seconds |—|84.81|112.07|62.49|—|
| Teacher-forced scoring seconds |4.042 historical run|6.950|7.769|4.781|—|
| Exact graph teacher-forced frames |not scored here|0/1,184|0/1,184|0/1,184|—|

The learned model now uses38.9% fewer trunk positions than original BPE on these
windows, but that reduction accompanies a large quality loss. The trunk-disabled
router selected6,271 boundaries; it executed no trunk computation. Its current
control driver still loads unused trunk arrays, so its allocation is not a minimal
standalone recurrent-model deployment. The historical32 documents were previously
inspected; the separate eight-document development panel is recorded in the raw
summary. These scores are language-only: no aligned skill adaptation has run yet.
The original model's historical training compute is not matched.

The first128-window attempt stopped safely at the25% free-memory floor after10
unsaved updates. An eight-update-process retry also stopped after three updates.
The later run saved64 updates before a data assertion encountered the masked
prefix at iteration75; its11 subsequent unsaved updates were discarded. Exact
resume continued from64 after adding an explicit no-target skip. No aborted
partial state is presented as a checkpoint or included in the127 applied updates.
Structural/scaling experiments and discarded updates consumed additional compute;
the archived guard logs preserve their costs and outcomes.

## Memory mapping and cached inference

The existing Metal runtime retains overlapping no-copy views of the GC heap.
Changing the child-process heap-window stride from256MiB to16MiB preserved **all
nine saved parameter arrays and all non-timing metrics exactly** in a paired
three-update comparison. Window resource lengths fell2.147GB→1.611GB; unique
address spans fell1.342GB→0.872GB. Those quantities are not physical memory.
The16-update2048-symbol growth probe then passed with57% minimum free memory,
1,204,176KiB sampled process-group RSS and1,373,734,568-byte OS peak footprint.
No guard threshold was weakened and no activation recomputation was introduced.

On the actual full M5c trunk, cached H-Net logits match causal full-forward logits
within2.98e-8 for learned chunks and exactly for fixed chunks. CPU tests cover
nonzero trunks, prefix causality, interleaved private states, all nine gradient
families, exact continuation, masks, scoring denominators and case budgets.
Cached inference advances the trunk only at selected chunks.

## Actual compiled workflow integration

A single held-out arithmetic/VM workflow smoke used actual free model generation,
current pinned24-source artifacts, Session2, the safe binding_v2 adapter and Calls.
Original M5c generated32 caller events and consumed64 exact compiled forced events;
all96 continuation events matched and the model stopped correctly. Prefill took
2.277s and resumed generation/execution21.597s. This **1/1 integration smoke is not
a general task-accuracy estimate**. The language-only aligned H-Net proposed an
invalid first frame and executed zero events. Its early failure is not a throughput
advantage and says nothing about a future skill-adapted model.

An explicit chat-boundary audit confirms that this successful smoke used case0's
13-token user prompt only, with zero assistant/error tokens prefilled. However,
four cases in the earlier31-case first-event panel (indices4/8/14/22) had7/13/9/22
masked assistant/error tokens before the first loss-mask1. Those prefixes were
scaffolded: a loss mask is not source provenance. On the27 clean prefixes the
original first-event result is26/27 and H-Net0/27. The former30/31 figure includes
four scaffolded successes. Teacher-forced scores retain their original masks and
are unaffected. Fresh prompt-only retention data is unaffected.

The existing workflow smoke is a **framed legacy-mode transport experiment**:
even its English prompt BPE IDs were represented as five-symbol frames. Raw-byte
language adaptation therefore does not transfer through a coherent text frontend
in that driver. Planned framed-English skill continuation was cancelled. A separate
mixed frontend will preserve direct bytes for natural text/prose and exact framed
IDs for active tools, controls and forced results, with independent provenance
annotations and explicit chat boundaries. Its skill-quality experiment is pending.

The full-package smoke peaked at2,204,128KiB sampled process-group RSS for original
M5c and2,398,928KiB for H-Net; OS peak footprints were3,086,126,296 and2,692,565,920
bytes respectively. These include circuits, private contexts and two reserved4096
position/chunk caches. They provide **no serving-RAM advantage claim**. Subsequent
workflow drivers reserve the actual prompt/event budget and record capacity.
Dense likelihood-scoring memory remains a separate measurement.

Offline constructor/header accounting now includes the actual current package,
including disabled components that remain loaded. Its immutable circuit/codec
tensor payload is **2,272,269,392 bytes**, with **344,365,328 bytes** of private
Session2, binding and Calls payload per independent case. An additional actor
sharing the conversation's Calls ledger adds344,274,064 bytes. Explicit FS/frontend
aliases count once; duplicate binder/null loads count separately. Large guarded
component exports, including disabled provider graphs, are substantial costs.
The serialized circuits execute as int64 arrays; their scalar inventory includes
indices, constants and coefficient tables and is reported separately from learned
model parameters. This is not a packed ternary-circuit memory measurement.
The retained original compact24-source inventory is not the loaded Session2 size.
The pinned serving package's Session2/binding/Calls files total2,263,416,080 bytes
(2,263,415,800 after content deduplication), before model files or executables.
Provenance/export scratch copies elsewhere in the experiment directory are not
required by these serving entry points and are not included in that subtotal.

Original checkpoint parameter payload is456,531,936 bytes versus179,935,232 for
the retained trunk plus width128 outer. Streaming inference loads229,256,160 bytes
of original W8/scales/gains versus91,166,720 for the H-Net trunk/scales/gains/outer,
plus565,704 bytes of unused dummy embedding/scales. These are payload subtotals:
GPU execution adds derived matrix copies, rope tables, decoder/prefill scratch,
allocator pages and framework objects. Four-bit K/V entries plus int32 head scales
reserve9,984 bytes per position per actor in either trunk; H-Net also reserves
4,964 bytes of outer recurrent state. Root templates and active cases both reserve
private state/cache. The [reproducible inventory](../../../experiments/tryte_hnet/workflow_accounting.json)
pins constructor sources and loaded artifact identities; measured RSS and OS
footprint above remain the serving-memory evidence.

The budget-specific baseline cache also passed an exact CPU-native capacity
check on nonzero weights:16 versus2048 reserved positions produced identical
prefill/generation logits and greedy tokens, with plain RoPE and YaRN, global and
sliding attention, and qlevels4. RoPE phases/magnitude use the source training
window/YaRN length, not reserved cache size. Both paths explicitly use pbits15.
A separate full-M5c GPU parity probe is prepared before final workflow scoring.
That full-M5c probe subsequently passed:146 versus2048 reserved positions,
18-token prompt,16 greedy continuation tokens, with exact hidden states, group
logits and tokens. Guard wall time was3.177s, peak process-group RSS675,232KiB,
and minimum system free memory62%. It loaded no compiled-skill package.

The original24 components remain preserved, but the current execution package
supports11 local adapters and five binding destinations. Provider access, model
actor spawning and latent controls remain disabled. Native supplied-action skill
checks previously called CPU-only actually used explicit Metal kernels despite
`TERN_DEVICE=cpu`; the [corrected report](../../verification/session2_current24_binding_20261116.json)
records this. The new20-case filesystem/binding corpus was separately gold-checked
under `TERN_NO_GPU=1` with the CPU exact-artifact evaluator. Model-selected scoring
on that corpus, aligned skill adaptation with language replay, final budget-matched
serving measurements and full repository checks remain outstanding. PR420 stays draft.

[Raw summary, hashes and measurements](../../../experiments/tryte_hnet/results_alignment_20261116/summary.json)
include per-document and training rows, checkpoint hashes, native traces, memory
guards, timing scopes and failed-attempt evidence.
