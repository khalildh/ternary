# Gold-input component and mask diagnostic

All ten supplied gold paths passed on the actual native GPU Session2+Calls
runtime, without loading a language model. This isolates the fixed component,
source-routing and per-tool mask path from learned action selection. It supports
underlearning as an explanation for observed wrong spelling/VM/SHA invocations;
it does not independently certify the full model's grouped decoder or every
adverse runtime path.

The cases are fixed VALID records from the frozen50fc corpus:31(spelling dz),
0(dictionary),21(calc),25(sort),36(big),44(VM gcd),46(FS write/read),51(JSON),
53(calc→Echo),55(SHA). The actual prefix and body token/source/outer/admissible
columns come from the verified record inventory and original valid.bin spans.
Their canonical document IDs and body/prefix equality are checked before staging.
No question, action, forced continuation, target mask or gold answer is changed.
Spelling's supplied input is exactly `[177331,177341,177363,177337]`.

Before each input the native probe records the actual force bit/token and the
mask cell for the supplied token. All410 supervised MODEL targets are allowed;
all1,006 forced tokens match the independent prior force state. After each of
1,759 positions, force/token/winner,12 event fields,5 owner-state fields,
current owner, actor enable, resolved operation, all23 source routes, all23
component clocks,27 global ledger-state cells and4 admission fields match the
independent offline protocol reference. Every final ledger matches and closes
its supplied calls. Quiet force-token payloads and mask cells for forced/opaque
tokens are intentionally excluded from equality. This checks the gold-relevant
mask cells, not every vocabulary cell at every position.

The original package4e7036/runtime7bd117/calls400716 identities remain intact.
The probe loads all23 original component assets, including unavailable ones;
no graph is pruned or replaced. One immutable Q template supplies fresh private
contexts for the separate documents. The independent Python protocol reference
is an offline research oracle only; production execution remains integer Tern
and Metal. It reads no model and does not rehash all large circuit assets.
Source sizes/mtime/inodes remain unchanged; the recorded artifact hashes inherit
the previously verified package identity rather than claiming a new full rehash.

The oracle passed in1.833s (peak140,144KiB), compilation in0.525s
(peak170,016KiB), and native GPU execution in59.030s (peak2,442,192KiB/about
2.33GiB, minimum free48%). The faithful engine-owned static allocation is about
2,106.73MiB before codec/private clone overhead, so the GPU guard uses3GiB,
60s, a25% free-memory floor,512MiB Tern heap and four threads. All phases were
separately authorized and guarded. The ten documents execute spelling first
and the1,093-position SHA document last; completed case outputs are retained.

Machine-readable source/binary/input/expected/actual pins, per-case results and
all three terminal telemetry reports are in
`docs/verification/native_gold_component_20261108.json`. Tested source commit:
`b5722f5e82a11546ed2a53eaa7cba6dd270b60ed`. Native binary SHA256:
`111f94bea6cbf00d7fcffa9053c316926b1f99b3baf8cfaa152596a4e62b01c9`.
Input plan raw SHA256:
`70c021459cfe3cac138ad519e317ca1af37a732770c20749373b9b20430e26ac`.
Retained raw artifacts are under ignored `build/gold_diagnostic`.

The small metadata staging command is:

```sh
python3 scripts/stage1_native_gold_diagnostic.py stage build/gold_diagnostic \
  --repo /Volumes/PRO-G40/Code/ternary
```

It refuses existing output. Subsequent separately leased phases use:

```sh
python3 scripts/run_stage1_native_gold_guard.py oracle build/gold_diagnostic \
  --plan-sha256 70c021459cfe3cac138ad519e317ca1af37a732770c20749373b9b20430e26ac
```

Replace `oracle` with `compile`, then `gpu` only under their own leases; GPU
also requires the pinned `--binary-sha256`. `check` on the diagnostic script
compares actual/expected arrays after execution. No model training, ordinary
archive admission, actor coordination or learned tool choice is established.
