# PR312 entry-point and default-path audit

The existing `crowd.llm` CLI still constructs `LLMCoordinator`. It does not
instantiate `AgentCoordinator`, discover peers, load actor circuits, register
signed-stream callbacks or start model inference. The new guarded coordinator
is a separate `python -m crowd.agent_donor` entry point and binds loopback only.

| Entry point | Existing default | Explicit protected path |
| --- | --- | --- |
| `/train-llm` | Existing Start/`?auto=1`, page-selected threads and ordinary coordinator jobs | Cannot consent through the hidden unchecked agent box |
| `/train-agent` | Unchecked donation box; `?auto=1` cannot create a worker without consent | Checked Start sends both consent and `requireProtectedAgent=true` |
| Node worker | Existing CLI/trainer path; no new validator dependency | `--agent-opt-in` loads the validator and requires a protected job contract |
| Headless driver | `/train-llm?auto=1`, existing page thread default, no new timeout or renderer cap | `--agent-opt-in` selects `/train-agent`, checks consent and uses defaults of one thread, 600 seconds and two renderers |
| Staged verification | Protected coordinator still defaults to inline verification | Programmatic `verification_schedule="staged"`; separate private operator call, no HTTP verifier route |

Legacy headless callers can explicitly choose new `--threads` or `--timeout`
options. Protected GPU evidence is required by default unless the caller selects
CPU. `--stage-only` additionally requires protected mode and never marks a
submitted update as verified.

The protected browser fetches the required contract and manifest before loading
or probing its WebAssembly trainer. It verifies metadata identity, relative asset
names, roles, declared size/hash formats and supported training profile before
asset materialization. Complete asset/data byte checks remain mandatory before
training. A missing protected contract fails before setup, model/data downloads
or trainer execution. First assignment can therefore describe the device as
unknown; actual device claims are filled after setup and remain descriptive,
while separately observed job-bound dispatches provide browser evidence.

The ordinary browser keeps its existing initialization order. The validator is
loaded lazily only for explicit protected consent. Full-v1 training rejects
latent and LoRA files in both the Python coordinator and browser preflight,
including protected copies; portable archival metadata does not grant training
admission. A separately versioned joint-state profile is still required.

## Shared API changes

- `apply_delta(data, old, out, metadata=None)` keeps its three-argument behavior
  and return tuple. Only a caller supplying a metadata dictionary accepts the
  new provenance record; duplicate provenance is rejected.
- The existing handler adds `/train-agent` and the validator asset. Extra agent
  asset/job routes are consulted only when its coordinator supplies `agent_get`.
  Explicit job consent is forwarded only when `protected_agent` is true; the
  ordinary `next_job` signature is unchanged. Existing training and state routes
  retain their coordinator and job formats.
- The shared client recognizes protected jobs only by their pinned contract.
  It adds optional `requireProtectedAgent` and `io.prepare` hooks; existing hosts
  provide neither. Nested protected assets are written only after manifest path
  validation; legacy bundles still reject nested filenames.
- Job/result events add nullable job/update identities. `io.train` receives an
  optional second metadata argument for protected jobs; ordinary calls pass
  `undefined`. Existing training arguments and uploads are unchanged for legacy
  jobs.
- GPU statistics now count deltas after device initialization/self-tests, rather
  than including startup dispatches. This changes telemetry, including legacy
  telemetry, and does not change training computation.
- The page counts only exact accepted verified replies. Dashboard object events
  render as JSON through `textContent`. Headless error status is preserved when
  a result/done event occurs in the same batch; success can no longer erase an
  earlier error. These are intentional reporting/error-handling corrections.

## Donation and serving boundaries

The new coordinator requires externally pinned package, trainer, merger and
evaluator inputs. Its default package limit is 64 MiB, adjustable explicitly;
that default does not admit the full model. One job/round is supported. A pending
staged upload blocks new work and reports unverified state. Native replay,
existing merge and the external judge decide the candidate before any local
promotion. Complete-package rollback is retained.

Promotion replaces only this coordinator's local `current/` package. It does not
switch an inference server, issue a capability advertisement or bind a peer.
The one-job download routes retain the original immutable saved package; changed
weights cannot appear under its original identity. Serving, new descriptor
verification and signed advertisement reissue remain an explicit later handoff.

The signed driver is unregistered and performs no connection, TLS handshake,
peer/key selection, message-body interpretation, retry or actor wake. No current
Result24 uncertainty/taint mapping is activated without the exact committed and
adopted owner profile. Separate native conformance and approved bootstrap remain
necessary for live model-agent capabilities.

Focused evidence is recorded in `agent_network_evidence.json`; browser reports
pin their actual tested commit and distinguish fixture gates from model quality.
No full pre-merge check is part of this audit.
