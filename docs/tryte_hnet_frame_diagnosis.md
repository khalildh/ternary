# Mixed frame failure and optional grammar control

Checkpoint1024's unconstrained generated frame is `[257,261,258,257,261]`.
The wire format is `[tag,low,mid,high,258]`, with tag256/257 and ID digits259–514.
The first tag is a legal CONTROL tag in idle state. The first digit261 is in
range, but is not the reference low digit. At zero-based slot2 the model emits
END258 too early; slot3 is another tag, and slot4 lacks END258. No frame is
decoded and no native event, ticket or skill executes. The reference first
action is BIND178609, encoded `[257,436,444,261,258]`.

The CPU audit checks all256,537 training and16,119 validation native frames
against the runtime's three little-endian base256 digits and exact control/data
tag. They agree. All176,774 /10,929 forced-result frames remain direct-loss
masked. The collapsed BOS515 plus complete natural-prompt byte/frame prefix
also agrees between training windows and inference for every2,048 /128 example.
The production decoder accepts the reference BIND frame and rejects the actual
malformed output in compiled CPU tests. Thus no wire-layout or prompt-prefix
mismatch was found; this does not prove the model's learned representations or
all train/inference numerical behavior are correct.

`examples/tryte_frame_grammar.tern` supplies a **separate, opt-in candidate filter**.
It projects the current native deny mask into the set of legal next codec
symbols. It enumerates every eligible native ID and returns every continuation
consistent with the prefix, tag, vocabulary and compiled ownership. It does not
rank candidates, select a skill, select arguments, change a ticket or execute
anything. Raw prose is eligible only in idle state. Every nonzero native deny,
including additive value2, remains denied. Pending compiled force returns an
empty model-action set; forced results must come from arbitration instead.
An invalid prefix or empty action set must fail closed, never fall back to an
argmax over an all-masked distribution.

The filter is compiled Tern codec logic reading the native compiled mask; it is
not an additional learned tool or a substitute for native admission. Its cost
is bounded by the vocabulary per prefix step (179,334 candidates here), but no
model-serving latency has been measured. The CPU test compares every returned
729-symbol mask against independent enumeration over the full native vocabulary,
using synthetic control/deny configurations including real BIND/CALC IDs,
nonbinary denies, active/idle/binder states, invalid prefixes, high ID bytes,
and force priority. Production codec round trips are tested independently.

This filter is **not enabled in the measured workflow driver**, and no new GPU
or constrained-generation experiment has run. The raw results remain0/276 exact
teacher frames and0 generated calls. A future constrained experiment must retain
that control and report constraints explicitly: syntax validity by construction
is not learned tool use. It must still measure model-selected operation,
arguments, ordered intermediate results, final answer and stopping. If used for
policy learning, its masked distribution would also require matching loss
normalization; the current ordinary-M5c raw-policy RL contract is unchanged.

Evidence: `docs/results/tryte_hnet/mixed-frame-audit-20261116.json` and
`tests/test_tryte_frame_grammar.py`; latest CPU suite: six tests passed with
`TERN_NO_GPU=1`, no model or native GPU launch.
