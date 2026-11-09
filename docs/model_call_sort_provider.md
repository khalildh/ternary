# Versioned model-origin sort CALL binding

The version 2 opt-in producer accepts the compiled common schema
`sort(a:int,b:int,c:int)` for exactly three integers in 0–999 and the existing
`calc(a:int,b:int,op:add|mul)` profile with inputs in 0–31. Typed JSON parsing,
range checks, operation selection, decimal token construction, packet bytes,
ticket binding and physical phase decisions execute through compiled circuits.
The host bridge transports admitted bytes to the prebound signed service.

The calculator-only producer, its exported artifacts and its learning receipts
remain unchanged. Version 2 uses separate runtime/export entry points and
requires producer config version 2. The shared native service already supports
both calc and sort; this profile uses that combined deployment. It does not
establish capability-separated discovery or separate per-capability services.

## Binding and bounds

The six-cell private phase stores route 16 for calc/add, 18 for calc/multiply,
and 80 for sort/ascending. The compiled phase derives capability and operation
from this closed route set and binds both through the live logical ledger,
outbound Intent and failure close. Changing the route while retaining another
capability's live ticket cannot issue. Cancellation, deadline expiry and refused
handoff retain the same capability-specific close semantics.

The versioned admission and scope graphs explicitly recognize capabilities
1 and 5. They do not inherit the legacy common profile's filesystem/calculator
known set. Parser/schema errors and invalid ranges fail before an executable
request can be produced. The existing ledger still controls permissions and
call budgets.

The packet circuit selects at most 20 U32 request words, then converts each
selected word to little-endian bytes once. This avoids duplicating decomposition
across every decimal-width branch. It produces the same calculator bytes and
exact sort bytes for all supported operand widths.

The stream binding permits outbound bodies up to 256 bytes, matching the signed
service. Every admitted operation must retain `reply_byte_limit=64` and
`transport_byte_budget=512`; receive uses the minimum of the stream and compiled
reply limits. Three one-digit sort inputs need 56 request bytes, three two-digit
inputs need 68, and three three-digit inputs need 80. The latter cases exceed
the old 64-byte outbound cap. The largest supported reply is exactly 64 bytes.

## Full-model supplied conformance

RAW896's full D768/L12/V179334 model ran on Apple M4 Pro Metal under the exclusive
GPU lease. Signed service execution shared the same lease and never overlapped
the full model. Two separately guarded episodes completed:

| Supplied calls | Compiled replies | Request bytes | Reply bytes |
| --- | --- | --- | --- |
| sort(9,2,5), add(2,5), multiply(7,9) | 2,5,9; 7; 63 | 56; 48; 48 | 40; 24; 28 |
| sort(10,20,31), sort(999,100,555) | 10,20,31; 100,555,999 | 68; 80 | 52; 64 |

All five calls used distinct logical tickets within their episode, closed once,
projected authenticated ordinary-text replies into the original actor's
protected decoder input, and resumed that actor. Twenty-six focused tests passed:
19 compiled adapter/packet/admission/scope/phase checks and seven stream-bound
checks. Independent sparse-integer replay of captured Metal inputs, signed
frames, exact request semantics and protected result spans passed 110 checks.

These are supplied-token conformance tests. CALL tokens and inter-call tokens
were fixed fixtures. The later arithmetic inputs were specified in advance;
neither the host nor the model derived them from the earlier reply in this
test. There is no autonomous sort-routing or learned multi-step-coordination
claim. The separate calculator learning checkpoint remains unpromoted because
its native retention gates failed; these runtime tests do not change that.

## Reproduction and retained evidence

`scripts/model_call_provider_prepare_v2.py` exports the versioned profile.
`examples/actor_model_call_provider_run_v2.tern` is the supplied full-model entry,
`scripts/model_call_provider_episode_v2.py` is the bounded stream driver, and
`scripts/model_call_sort_proof.py` prepares, runs and audits the fixtures.

The successful artifacts are under
`build/stage1/model_call_sort_provider_v2_retry2`; the portable receipt is
`docs/verification/model_call_sort_provider_20261109.json`. The initial export
timeout and the earlier full-model admission rejection are retained in the
preceding artifact directories. Neither failed attempt is counted as success.
