# Same-host agent lifecycle harness

`tfs.lifecycle_network` is a CPU-only process/protocol test harness for the agent
network. It uses independent spawned processes on **one physical Mac**, private
runtime signing keys, separate files/contexts and TLS endpoints on `127.0.0.1`.
This establishes a same-host distributed-workflow simulation. It provides no
physical second host, WAN, public-internet or independent-machine evidence.
No virtual machine, container, public deployment or system network changes are
needed. Faults belong to this harness's userspace transport calls.

Production skill execution belongs to `tfs.native_ttl`. The process harness must
call that adapter and preserve its descriptor/artifact bindings. It must not
relabel the earlier NumPy TTL demos as native full-model execution.

The smallest scenario is the natural request:

> Sort [9,2,5], add the two smallest, multiply by 7

A advertises calculator; B advertises sorting. A delegates sorting over signed
TTL, receives `[2,5,9]`, adds `2+5`, and multiplies `7*7` to return `49`.
The fixture router supplies these steps explicitly. Its host-language fixture
operators and teacher-supplied traces are development tools. They do not prove
model-selected routing, compiled skill execution or learning. Those claims need
a separate run in which a native full-model actor chooses the actions and a
compiled calculator/sorter executes them. A transport receipt proves signed
envelope links; `msg_rt.certify` is still required for an actual decoder's token
transcript and quoting.

Evidence fields remain separate: process isolation, TLS, physical host count,
native full-model GPU execution, learned actions, browser WebGPU execution and
verified native merge. The fixture evidence constructor fixes the latter four
to false; `require_evidence` rejects stronger claims, even if a fixture's flags
are subsequently renamed. Nothing in this harness schedules GPU work. Native
jobs must use the operator-approved mechanical GPU execution queue, one heavy
process at a time, with the existing 25% free-memory floor.

The lifecycle after serving is: select verified traces, construct one explicit
opt-in browser donor job, verify its update against pinned base/dataset/ABI and
protected artifacts, replay and merge, run the frozen judge, then promote or
restore the entire prior package and serve again. `crowd.agent_package` owns
those package/job/update/snapshot contracts; this harness must not implement a
second merger or accept fixture replay as browser execution evidence.

The experiment scaffold prints its pinned plan without a model:

```sh
TERN_NO_GPU=1 uv run python -m tfs.lifecycle_network --plan
TERN_NO_GPU=1 uv run pytest -q -n0 tests/test_lifecycle_network.py
TERN_NO_GPU=1 uv run python -m tfs.lifecycle_network --fixture build/lifecycle-fixture
TERN_NO_GPU=1 uv run python -m tfs.lifecycle_network \
  --verify build/lifecycle-fixture/receipt.json --trusted-cards build/lifecycle-fixture/cards.json
TERN_NO_GPU=1 TERN_LIFECYCLE_RECEIPTS=build/lifecycle-faults \
  uv run pytest -q -n0 tests/test_lifecycle_network.py
```

Output directories must be new: old keys/logs are preserved rather than replaced.
The `cards.json` file is the operator's independent trust input; obtain it through
a trusted channel and do not derive trust pins from an untrusted receipt's cards.
The verifier binds externally pinned card hashes, request/reply signatures,
the exact action/result chain, natural request, descriptor versions, and both
peer logs through the caller's signed summary. It rejects changed result/log/card
chains. This remains a development-fixture verifier, not an attestation of
model-origin actions. `require_evidence` only checks fixture claims and always
rejects stronger claims after evidence flags are relabeled.

The failure run keeps signed expiry, replay, budget, unsupported-version and
unavailable-capability replies, unsigned HTTP forgery refusals, retry evidence
and quoted remote content in `failure_receipts.json` alongside both private peer
logs. It tests a stopped peer's bounded deadline separately. An exact retry must
reuse its signed request and response and execute once. A changed signed request
with the same ID cannot consume an old cached success: signed success binds the
complete request hash. All faults are bounded userspace injections.

The local-tools and scripted-network arms share cases, seed, budget and exact
integer judge. A third learned-delegation arm remains explicitly pending. Both
fixture arms record exact success, calls, model tokens/compute, peak
memory, latency, application bytes, retries/failure cost and verification/donation
cost. Missing measurements stay `null`, so absent work is not reported as a
free improvement. A scripted router never establishes learned specialization,
and these measurements make no frontier-equivalence claim.

Per-peer and operator high-water RSS are reported separately. The sum of peer
RSS peaks is neither a concurrent aggregate host peak nor a GPU allocation
measurement; shared pages may overlap and maxima may occur at different times.
Both aggregate host and GPU peaks remain `null` until measured. TLS application
bytes exclude handshake/record/TCP overhead. Fixture model tokens and compute
are zero because no model runs; donation cost stays `null` because no job runs.

The native full-model learned workflow, real opted-in browser job, independently
verified merge, frozen evaluation, actual promotion and served rollback remain
pending upstream artifacts and the approved execution queue. The harness does
not turn signed fixture envelopes into token SFT material: token origins,
loss masks, split provenance and independent verification are separate gates.
