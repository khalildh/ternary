# Larger coherent byte and skill adaptation

The127-update alignment trial supplied146,507 supervised raw bytes for465,152
trainable outer parameters while removing the original large BPE embedding/head
and retaining a frozen88,787,712-parameter trunk. Its negative result does not
separate insufficient adaptation data from an architectural limit. It remains
an insufficient-budget result, not evidence that more training will succeed.
The subsequent512-window language warmup improved development loss from5.5171
to4.9323 bits/byte but remains worse than the matched unigram4.8639 and original
M5c1.2974. See [measured warmup results](results/tryte_hnet/byte-warmup640-20261116.md).
The first384-window mixed block subsequently reached4.8956 BPB and757/1,508
teacher-forced symbols, but still0/276 exact frames and0 generated calls. See
[mixed-block results](results/tryte_hnet/byte-mixed1024-20261116.md). Its separate
language-only unigram remains better at4.8644 BPB.

The next experiment uses the corrected mixed frontend: natural prompts and idle
assistant prose are raw byte symbols; active tool arguments, controls and forced
results retain exact legacy-ID frames. Chunk decisions and forward vectors remain
student-selected and causal. Frozen-teacher boundary/shifted representation
targets are auxiliary losses only. Actual forced results retain zero direct
next-symbol loss. No English prompt is represented as a stream of BPE-ID frames.

## Pinned data and schedule

The fresh v3 skill corpus has2,048 unique training prompts and128 unique validation
prompts, explicitly excluding training prompts. Complete examples fit within
2,049 source symbols, so a training window includes the final assistant stop.
The supplied original six-circuit graph curriculum covers binding, calculator,
big integers, sorting, VM and echo. It does not train every local/provider/actor
capability. Zero-weight model-written error skeletons remain MODEL provenance.
Independent reference replay and the native converter's every-token piece/frame,
label, byte-flag and offset audit pass for all selected examples.

Training contains385,060 legacy IDs,1,732,665 symbols,356,209 supervised symbols,
and176,774 actual forced events. Validation contains24,139 IDs and107,948 symbols.
The language corpus contains1,482 unique training documents,4,536,383 total symbols
and4,419,075 supervised bytes;435 validation documents contain1,074,512 supervised
bytes. Every decoded piece/label/flag/offset passes an independent audit; there
are zero exact train/validation language-document duplicates. Existing smaller
corpora and negative experiment artifacts remain immutable.

The first exclusive10-minute GPU block starts from the saved learned128 outer
checkpoint. It runs a bounded supplied-action mixed/native transition gate,
then requests512 additional language windows with32-window durable checkpoints.
It preserves the existing SGD0.03, clipping, frozen trunk and global RNG/order.
The runtime uses16MiB Metal heap windows, a4GiB process-group RSS cap and25%
minimum system free memory. It closes at the lease boundary instead of
overlapping the ordinary M5c training process. The requested512 windows are a
budget; reports distinguish scheduled windows from applied optimizer updates.

The next byte block includes mixed skills. The initial longer schedule is4,096
joint windows with1:1 language replay after the512-window warmup, split into
alternating exclusive GPU leases. Fixed-period and trunk-disabled controls must
receive the same data/order/update budget before any architecture advantage is
claimed. Existing short-budget controls are not substitutes for those matches.
After1,024 mixed windows, failure to produce valid frames or meaningful language
improvement triggers investigation of gradients/alignment and data, not a claim
that the architecture is incapable or an automatic unchanged continuation.

## Gates and measurements

The mixed driver now requires actual assistant END4 with idle native/binder
state and no pending force. The earlier generic chat-marker stopping predicate
was unsuitable. CPU codec/isolation and exact split-versus-continuous resume
tests pass, including the1:1 replay schedule. A separate compiled transition
probe is prepared against the pinned83-event binding and104-event canonical-FS
traces, preserving private contexts, shared Calls, force priority and exact IDs.
Its raw-prose omission is compared on semantic state, not stale event scratch.
That live-runtime probe passed in the first exclusive lease on both fixtures;
it establishes supplied-action transport, not model-selected skill success.

Every block reports before/after byte likelihood on the same eight development
documents, original M5c on exactly matching byte spans, and an add-one729-symbol
unigram fit to exactly the cumulative supervised training windows. Training
counts, timings, guards, binaries, sources and input artifacts are pinned.
The progress milestones are: beat the matched unigram, emit valid native frames,
then complete actual model-selected calls with correct arguments, ordered
intermediates, exact forced results, final answer and stopping. Teacher-forced
frame exactness and supplied-action transport are reported separately.

Development uses validation documents32–63. Language and graph documents64–127
remain reserved for final selected-checkpoint evaluation. Earlier historical
panels remain labelled previously inspected. Full workflow evaluation also
retains the separate prompt-only filesystem/binding corpus with no assistant
prefill. Final speed/memory claims require matched cached and end-to-end serving
paths including circuits, caches and actors; dense scoring RSS is insufficient.

The first warmup has the limited development result linked above. No all-tools
learning claim or byte-model serving advantage follows. Original M5c is
unchanged. Provider fixture work is preserved separately and does not count as
byte-model training or learned tool success.
