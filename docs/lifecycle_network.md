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

The passive `TrialRecorder` snapshots its pinned workload and each verified
measurement row. Verifiers receive detached case/row copies, and report
construction rechecks the recorded row hashes. Returned reports and comparison
inputs are detached as well, so later caller or callback mutations cannot change
previously authenticated costs. This preserves receipt integrity; the independent
verifier must still establish the actual measurements and action origins.

`tfs.lifecycle_runner` dispatches the frozen workload through caller-supplied
execution adapters. Each arm pins the package and descriptor IDs, verifier,
deployment, and, for the learned arm, both actor ABI hashes. The adapter gets
the natural question, fixed seed and budgets; the expected answer is kept with
the independent judge. A witnessed no-answer case is recorded as a failure
with `answer: null`, distinct from the integer zero. An answered learned case
still requires correlated actor ticket, request and TTL envelope IDs, and each
learned case requires its own RunContext nonce.

The comparison authenticates complete reports, checks their rows and totals,
and reports paired gains/losses and cost differences under the same declared
deployment. Missing measurements stay `null`. Fixture results cannot enter
the learned arm. Real observed reports require the native adapters and an
independent verifier; this module supplies neither model execution nor a lease.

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

The next adapter boundary is `tfs.lifecycle_boundary.ExternalCallSeam`. It passes
the main-owned codec's emission unchanged to an injected transport, requires an
authenticated origin and independently verified package/result completion, then
delegates result insertion to the main-owned compiled codec. It does not select
targets, services, actors or arguments, convert call values, interpret transport
OK as application success, or implement wait/wake. `load_actor_abi` checks the
authoritative schema's externally pinned hash without reading or narrowing raw
tensor cells. The current main schema is Intent32/Result24, hash
`7e5bb3bad20db560170289a8f89761ee4bc7632d2f4a0c3f32684fbc6f6d4555`;
its presence alone establishes no compiled correlation/suspend/wake execution.
The native int64 ingress guard must run before any runtime cell access.
The separate byte-file pin for main's JSON is
`72a7c00366f5f66d66ee88b02f10b2e84417592bf688f354d69766e1bc4a957f`.
`load_actor_abi(..., expected_file_sha256=...)` can check that independent pin;
it is distinct from the semantic hash excluding the JSON's `sha256` field.

Physical TTL retries and logical tickets are tested separately. An exact signed
envelope retries with its existing ID. `NativeService.retry` creates a fresh
physical ID with the original four-uint32 **run nonce**, separate uint32 logical
ticket ID, deadline and logical intent;
the bounded typed-RPC transport cache executes it once and binds a fresh signed
response to the new request. A changed payload under that same ticket is refused.
This is in-process transport deduplication. It establishes neither the compiled
actor ticket ledger nor restart exactly-once behavior.
Two different ticket IDs under the same run nonce execute independently.

`verify_result_binding` binds caller/responder package IDs, exact signed cards and
descriptors, the complete request hash, signed raw result, safe projection ABI,
and consumed page. A protected projection additionally requires a separately
pinned replay/authentication callback binding raw and projected output hashes.
The old fixture quotation may be lossy and is explicitly refused by the actor
consumption seam. No unsigned result-projection flag grants this gate.
The main-owned codec receives opaque signed payload bytes. Quoted tokens in a
verification receipt are a witness, not a host-formatted actor Result tensor;
runtime consumption still belongs to compiled ingress/projectors/wake logic.

`tfs.lifecycle_development.local_package_cycle` exercises the real package
operations under `TERN_NO_GPU=1`, limited to packages below1MiB and at most two
steps of eight tokens. It performs explicit-consent job preflight, a tiny native
CPU donor step, deterministic native replay, existing lambda-space merge,
rehashed corrupt-update rejection, full package restoration in disposable
staging, and another fixture serve. No evaluator is installed, so the candidate
is unpromoted. Its token curriculum consists of separately authenticated fixture
records; the network envelopes are provenance links, never inferred token SFT.
`verify_cycle_links` independently verifies signatures and all file/package/job/
dataset/result/rollback bindings and explicitly leaves numerical replay separate.

```sh
TERN_NO_GPU=1 TERN_LIFECYCLE_CYCLE_RECEIPTS=build/local-cycle \
  TERN_LIFECYCLE_RECEIPTS=build/logical-retries \
  uv run pytest -q -n0 tests/test_lifecycle_network.py tests/test_lifecycle_boundary.py
TERN_NO_GPU=1 uv run pytest -q -n0 tests/test_lifecycle_measure.py
```

The development cycle retains replay executables and all intermediate package,
dataset, update, candidate, corruption, restored-package and serve receipts.
Fresh fixture identities serve after rollback; no native agent/model behavior or
approved deployment is inferred from that fixture serve.

`tfs.lifecycle_measure` defines eight fixed development tasks, three comparison
arms, fixed budgets and passive receipt recording. It executes no router or
model. Plans, run verifiers and actor ABI are externally pinned. Learned-arm
records require authenticated native-model actor origin; a typed RPC or supplied
action tape cannot enter that arm. Missing timings/costs remain `null`, incomplete
workloads and budget overruns fail, and report authentication is required beyond
an unkeyed content hash. Integer operation estimates, observed circuit steps,
microsecond wall timings and aggregate host memory are labeled separately.
These public development cases do not replace a sealed held-out quality judge.
Learned-arm authentication records the semantic and file-byte ABI pins separately,
plus run nonce, actor logical ticket IDs, actor physical request IDs and TTL
envelope IDs without equating those namespaces or counts.
