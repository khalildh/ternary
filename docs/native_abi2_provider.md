# Guarded Session2 service and full-model provider replay

This opt-in path runs the preserved RAW896 model on Metal, suspends an actor for
signed external calls, and resumes its private decoder with protected projected
results. The supplied workflow returns `2,5,9`, `7`, then `49`. Later requests are
built by a compiled graph from the prior protected result bank. This supplied
program accepts one-digit dependent operands and checks the prior result length; Python does not
sort, calculate, or translate results into later operands.

This is supplied-action integration evidence. The model executes forward passes
while replaying its prompt and returned result frames; it does not choose these
calls or generate the final answer. The default actor entry remains unbound.
No checkpoint, curriculum, optimizer, or whole-problem trainer was changed.

## Versioned boundaries

- `native_abi2.build_descriptor` creates native-skill descriptor **version 2** for
  `guarded-session2-rpc-v1`. It binds the full checkpoint inventory, the exact
  checkpoint-pinned Session2 and call manifests, all their artifacts, the full
  tokenizer, selected component identities, safe projections, runtime source,
  and native executable. The original version 1 service path remains available.
- Calc is component 5 / capability 1; sort is component 9 / capability 5. Both
  graphs require two input cells and 20 core output cells. The second input is
  exactly 0 or 1. The native entry requires explicit `abi2-permission-v1` mode;
  version 2 `NativeRunner.run` refuses calls without explicit admission.
- `NativeService` grants that permission only after its existing signed TTL
  admission checks. It also requires its runner and advertised descriptor to
  agree. Its existing `quoted_page` path accepts the projected ordinary tokens.
- `SignedNumericService` is a separate, explicitly prebound signed-byte service.
  It checks Ed25519 peer/recipient/schema identity, a fixed run nonce, bounded
  request count, replay identity, skill ID, and input bounds before granting the
  selected component permission. It is not discovery or an open network daemon.
- `SignedProviderBoundary(..., numeric_v1=True)` binds only SIGNED_SEND/RECV with
  NATIVE_TTL_NUMERIC/1/U32_LE and the exact numeric body-schema hash. The default
  RAW/1/OPAQUE_BYTES fixture binding is unchanged.
- The numeric actor profile admits sort op 0, calc add op 0, and calc multiply
  op 2. Live actor/epoch/ticket/capability/operation/nonce correlation precedes
  protected copy, logical-ticket closure, and wake. SEND acknowledgement alone
  never wakes the actor. The remote body carries skill ID and native token IDs,
  **not a separate operation field**: operation authorization is in the caller's
  compiled scope and request graph; the peer circuit interprets the operator
  token. The harness checks the exact exported request bytes.
- Numeric replies are restricted to ordinary digit/comma tokens representing
  nonnegative decimal lists, with at most three digits per number and bounded
  total length. Other results, including negative/error lexemes, are application
  errors in this narrow actor profile. The separate TTL projection supports the
  broader calc/sort result alphabet.

## Deployment versus request verification

Deployment hashes the complete package and rejects changes during verification.
It creates private verified copies of the executable and selected graph and
projection operands. Every request checks inventory/file metadata for mutation,
rehashes the executed operands and their original sources, and executes those
private copies. It does not reread all model tensors or unrelated circuit bytes
for every call. Replacing or modifying an inactive checkpoint tensor fails closed,
including same-size modification with a restored mtime (ctime is checked).

The verified model-forward inputs are RAW896’s actual inputs: no latent module
and no optional codegate file were present. This service inventory is a flat
checkpoint profile, not a generic recursive model-forward attestation. Adding
optional model modules requires a separately bound forward profile.

The owning OS user remains trusted: this is not isolation against an adversary
controlling that user or the kernel. File identity is separate from executing the
full model: the RPC process loads only the admitted skill. The actor peer loads
and advances the full model independently.

## Verified run, 2026-11-09

The committed [receipt](verification/native_abi2_provider_20261109/result.json)
records the identities, phases, exact request checks, resource limits and results.
It also includes the six signed frames and public keys; all bodies were independently
rechecked against the native exports/quarantines, and altered signatures were rejected.
Raw local artifacts are under
`build/stage1/native_abi2_provider_v1/proof_v12`.

| Check | Result |
| --- | --- |
| Preserved checkpoint | `runs/stage1-local-native-20261108-v3/step_00896` |
| Full vocabulary | 179,334 |
| Compiled workflow | sort(9,2,5) → add(first two) → multiply(sum,sum) |
| Outputs | `2,5,9` → `7` → `49` |
| Original actor decoder positions | 2 → 9 → 12 → 16 |
| Other actor | remained suspended at decoder position 3 |
| GPU ordering | shared exclusive lock; no model/service execution overlap |
| Main guarded run | 9.62 s, peak process-tree RSS 2.25 GiB, minimum free memory 38% |
| Cleanup | no owned process left running |
| Native denied permission | calc and sort emitted zero forced tokens |
| Signed TTL compatibility | projected and quoted `7` |
| CPU projection faults on captured live state | 18 control-token injections copied zero tokens; 3 wrong-nonce cases did not wake |

The transport in this combined native replay is an authenticated Ed25519
socketpair between same-host peer processes, with native executable children.
It is not a two-physical-host or combined Metal/TLS result. The timing includes
startup, verification and diagnostic logging; it is not a throughput benchmark.
The resource guard's top-level log does not contain child Metal logs. The receipt
therefore records actual Metal readiness and kernel counts from the model's
stderr and the service subprocess records separately.

## Reproduction

Use an isolated output directory. With the repository Python environment and
`TERN_PATH=examples`, compile `examples/native_skill_rpc.tern` and
`examples/actor_provider_model_run.tern`. Export standalone projections with
`native_abi2.export_projections(package, service_directory)`; this does not mutate
the canonical package manifest.

Run `python -m scripts.native_abi2_provider_prepare --step STEP --package PACKAGE --out
PROOF` under `TERN_DEVICE=cpu TERN_NO_GPU=1`. It exports/pins the numeric actor
profile and validates five byte-exact requests, including changed prior operands.

Run `python -m scripts.native_abi2_provider_proof --step STEP --package PACKAGE --service
SERVICE --proof PROOF --lock SHARED_GPU_LOCK --model-binary MODEL_BINARY
--service-binary SERVICE_BINARY` with Metal enabled, inside the operator's memory
and process-tree guard. The client yields only after completing its GPU batch;
the service independently acquires the same lock. The supplied record scope,
wire bytes, private result banks, decoder positions and execution leases are
saved under PROOF.

`python -m scripts.native_abi2_provider_audit` takes the same STEP/PACKAGE/SERVICE/PROOF/
LOCK arguments and verifies denied native calls, signed TTL compatibility and
CPU reference faults against the exact captured live projection inputs.

Remaining work: model-selected request production/routing, broader operation and
result profiles, and combined native execution across physical hosts. This path
makes no claim that those are complete.
