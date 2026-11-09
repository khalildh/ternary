# Mixed v4 browser staging and replay intake

`crowd.agent_mixed_browser.stage_job` wraps a validated native mechanics job in
`tern-agent-mixed-browser-mechanics-job-v1`. The native job keeps its original
format, ABI, byte pins, source continuation and producer receipt. The wrapper
binds three separately pinned WASM64 build files: `latent_mixed_train.js`,
`latent_mixed_train.wasm`, and `kernels.wgsl`. A trusted coordinator supplies the
expected native job, source package and browser artifact identities.

`AgentMixedBrowser.prepare` authenticates every staged byte against the expected
identities. It stages the existing trainer worker's `env`, `files`, `args` and
`job` fields with `/mixed/source`, `/mixed/inputs` and `/run/mixed` as the
separate MEMFS roots. The native argument serializer carries both decimal i64
seeds, the learning rate, the fixed gradient profile, and the exact logical
schedule and mapping. It leaves ordinary K0 and dense actor K1/K2 visits to the
same Tern trainer. The legacy worker still uses its fixed `hybrid_int_train.js`
entry point. Mixed execution stays unregistered until browser qualification.

`collectUpdate` checks a worker reply for its bound training telemetry and
verifies that every returned source and input file retains its initial bytes.
It extracts the cumulative final checkpoint and creates a content-addressed
submission. Browser telemetry is an observation from the worker. It supplies
no replay or admission authority.

`verify_with_native` takes the immutable upload and its submission, validates
its protected files and exact expected counters, and runs the pinned native job
in a fresh directory on the operator's CPU lease. The schedule independently
determines class visits and bucket cursors. Each actor visit advances latent U
once, including K2. An all-K0 run must retain all eight latent files byte for
byte. Embedding U advances independently from the unused E SRM clock. Native
replay then compares every serialized learned, optimizer, continuation and
protected state file. The two physical provenance locators are checked against
known mount locations, excluded from equality, and never opened.

`compare_update` compares supplied directories and reports that it performed no
replay execution. A successful `verify_with_native` records actual native
replay and byte agreement. Browser qualification and donor admission remain
closed in both receipts. The current fixtures use synthetic bytes to exercise
K0/K1/K2 serialization and intake. A leased actual WASM64 build and WebGPU
update with independent protected native replay are the next qualification test.

## Release selection

`crowd.agent_mixed_release` manages an operator-owned directory. Place the
initial package under its verified package ID and call `initialize` once.
Keep version directories immutable and resolve `active_package` once per
decoder instance so a promotion leaves existing readers on their original
version. New readers resolve the newly selected version.

`verify_and_stage` runs the protected replay and makes a portable candidate
from the replayed learned, optimizer and continuation state. The parent
supplies the fixed tokenizer and circuit assets. The candidate retains the
validated schedule mapping and stores the resulting package ID and replay
record in the release store. Staging leaves the active version selected.

An independent judge can evaluate the staged candidate against the current
package. Its receipt must include `approved`, `source_package_id`,
`candidate_package_id`, `evaluation_pins` and the returned
`staging_sha256`. Pass the externally trusted receipt digest to `promote`.
A stale source, changed candidate, different judge pins or rejected evaluation
leaves the selection unchanged. `rollback` takes the expected active ID and
restores the previous validated selection. The store keeps both complete
versions so readers can finish after either switch.
