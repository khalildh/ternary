# Current24 workflow coverage and five-call gaps

The pinned inventory is `docs/verification/workflow_coverage_current24_20261116.json`.
Regenerate with `python -m tfs.workflow_coverage PACKAGE STEP FRESH_OUTPUT`.
It validates every component identity/order, actual loaded artifact hash, token
range and embedding availability. It reports no model-selected success rate.

All 24 artifacts are retained. Eleven native capabilities are enabled, covering
32 declared operations: FS, calc, JSON regions, spell, big, sort, VM, echo, SHA,
FIND and dictionary. The separate binder extension supports five destinations
(calc, spell, big, sort, VM) using their tickets. Copy/mask companions and the
fetch2 continuation are not independent skills. Provider/DNS/ASK/MSG graphs are
loaded but disabled; actor and latent namespaces are masked. The checkpoint has
179,334 embedding rows, ACT and actor metadata, but no latent parameters.

The current graph C executor and graph training annotations cover only bind,
calc, big, sort, VM and echo. Local teacher/oracle helpers for FS, JSON, SHA,
spell and dictionary already exist in `native_cases.Factory` and `native_trace`.
The full-skill curriculum helper pins an older package and needs explicit
rebinding. Its existence is not five-call training or heldout evidence. JSON is
a masking region ending on a MODEL token, so extending the annotation rules must
handle that boundary rather than waiting for a forced result. The current live
mixed runtime uses persistent ownership and can distinguish that handback.

FIND searches an existing compact fetch3 page; merely enabling FIND cannot
supply one. Reuse the legacy fetch3 Pager, fetch2 Pipe/Pager and DNS Pager/DnsPipe
contracts, or native actor external/provider ingress with pinned fixtures and
exact actor/epoch/ticket correlation. Install the Session2 lifecycle and source
routes explicitly. No network effects or provider activation were performed.

SHA has a concrete capacity blocker. One empty request costs 852 native events;
five plus BOS need 4,261 private positions. Five 55-byte messages need 4,536.
The original SHA graph proves positions below 16,384, while the current exported
artifact allocates only 1,024. Its algorithmic position encoding can support a
new 8,192-capacity export without changing arithmetic weights. A safe repack must
update every head's K/V/score/query cache offsets and total cache size as well as
the capacity; changing just the header is unsafe. Echo, FIND and find_mask observe SHA returns and
also need capacity extension. SHA cache at 8,192 is 62,526,176 bytes; echo is
21,038,624 bytes. Allocate LM/training context by actual case length, not uniform
8k padding. The existing workflow driver also has a 512-native-event cap.

The intended acceptance target is at least 95% exact heldout five-call success
per requested callable skill, plus shorter-chain and language retention. This
inventory does not satisfy that target. Operations, arguments/order, consumed
results, budgets and clean stops need capability-specific scoring. Actor
coordination and no-token reason_more steps need their own execution contracts;
they are not five independent native calls. The manifest lists existing hooks,
oracles, per-capability gaps and source hashes for that implementation work.
