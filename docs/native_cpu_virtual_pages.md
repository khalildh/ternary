# CPU virtual-page verification

`native_cpu_stream.Stream(..., virtual_pages=True)` enables private virtual K/V
pages for a pinned normalized artifact. Existing callers remain opt-out and
virtual artifacts require this explicit option. Both the external-token and
explicit device-token artifact forms are supported; additional inputs must be
fixed, and explicit dynamic position/projector inputs still require the existing
exact `Circuit` evaluator or production Tern CPU interpreter.

Use `stream.page_commit(desc, projected)` with int64 vectors. `desc` has the same
five cells as production `S.page_commit`: head, slot, key offset, value offset,
and clear. `page_counts()` returns counts in original artifact head order.
Capacity comes from the pinned artifact's virtual-capacity table. Clear requires
slot zero; append cannot skip a slot; every head/slot/offset is validated before
mutation. Replacing a page hides stale tail rows. Projected K/V stay int64,
including values outside int32. Contexts own their pages independently.

The existing CPU C evaluator adds opt-in page storage without changing its blob
format or ordinary no-page path. Attention reads the causal history followed by
the installed page rows, matching the native kernel. The bridge accounts for
padded key widths and maps original head indices to C's depth-sorted order.
Paged contexts cannot attach transition memoization: its existing keys do not
include provider pages. Libraries are cached by C source hash.

Regression tests cover zero-page parity, actual production-kernel interpreter
parity for both token-port forms, mid-history page insertion, overwrite and
clear, stale-row exclusion, invalid-write atomicity, padded/head-order mapping,
large int64 values, context isolation, and memoization rejection. The original
integer attention and nonpaged context/reuse tests also pass: 21 tests passed,
40 unrelated rollout tests deselected, under `TERN_NO_GPU=1`.

`stage1_verify_cpu_http_pages.py FIXTURE FRESH_OUTPUT [--native-parity]` reuses the
actual compiled HTTP source and exact compiled-projector payload produced by the
provider agent (the bounded 186-token fixture vocabulary, not the current24
full-vocabulary package). Its deterministic offline HTTP trace has 217 positions and 194
forced next tokens. It installs 42 virtual rows before consuming h_SEND at
position 175 and compares every next token with the independent HTTP protocol
specification. A private context with no installed pages is a negative control.
The optional flag additionally runs all positions through production kernels in
the Python Tern CPU interpreter, with a bounded 180-second timeout.

This is circuit/page verification. It does not enable any package capability,
perform network effects, or certify Session2 admission, Calls, actor epochs,
provider correlation, or learned invocation. Those integration layers must be
checked independently before an enabled provider package can claim coverage.

Committed-source C proof: `/Volumes/PRO-G40/Code/ternary/build/stage1/native_cpu_http_page_proof_committed_20261116/report.json`, SHA256 `c13edf8cfc0c7e63f00d7a0314a51e6ffd7d442c498545656c05a9578d7c5851`.
The optional full 217-position production-interpreter run reached its
180-second CPU timeout and was terminated; full HTTP interpreter parity is
therefore unverified. The bounded production-interpreter paging tests passed.

Full output maps use `tn_read_outputs` to read arbitrary normalized wire IDs;
they do not repurpose or expand the C token-code channels. Consequently masks
with 54 or 130 outputs retain their complete readout while `feed()` and the
existing default `outputs()` keep their original token-code behavior. Every
requested wire is validated before any output destination is changed. A
138-output regression checks exact values, unchanged code width/forced IDs,
and atomic rejection of an invalid readout wire. The focused paging/history/
attention suite passes 17 tests after this readout extension.

Wide non-code features use the opt-in self-contained `toolnet2` blob format.
Only feature defaults and exception rows change from signed int8 to int64;
code-column descriptors and all other arrays retain their layout. The original
`toolnet1` format remains the default and its serialization is unchanged. Old
readers reject the new magic instead of misreading a wider payload. Stream
chooses the wide format only when the pinned normalized feature table requires
it. No value is clipped, reinterpreted as a signed byte, or supplied by a semantic
callback.

The wide-format regression checks 128–255, negative values, large signed int64
values, defaults and exception rows against the exact normalized evaluator and
production Tern CPU interpreter. The combined feature/page/history/attention/
context/reuse suite passes 24 tests. The actual full-vocabulary DNS fixture's
column23 values 0,127,128,129,200,254,255 were also replayed at BOS/idle and matched
the exact CPU artifact evaluator. That bounded fixture proof is archived in
`verification/native_cpu_wide_dns_20261116.json`; it does not claim a completed
DNS request or provider workflow.

For repeated CPU proofs, `PreparedStream(path, artifact_sha256, code_bits,
fixed_inputs, work, all_outputs=False, virtual_pages=False)` checks and serializes
one graph once. Call `prepared.new_context(actual_positions)` for each teacher,
then close that context. The existing `Stream(...)` constructor remains
compatible and prepares its own graph. The actual length must be a positive
integer no larger than the pinned artifact capacity; no blanket history padding
is required.

Prepared graphs retain read-only-by-contract blob/library data and read-only
NumPy maps. Each context gets fresh C values, causal K/V, virtual pages, force/
error state, clocks, scratch space, and output storage. No transition cache is
attached. Cache prepared objects only for an immutable package and include the
artifact hash, code width, fixed inputs, output mode, and virtual-page option in
the cache identity. Context selection plus evaluation must be serialized; this
API does not make the C evaluator thread-safe. Independent worker processes are
supported. Tests interleave contexts, close a sibling, replay long→short, check
zero fresh state and page isolation, and confirm normalization/serialization run
only once. The feature/page/history/prepared-context suite passes 12 CPU tests.
