# Self-contained local native checkpoint binding

`scripts/stage1_native_binding.py` prepares a fresh checkpoint from an explicitly
pinned operator profile. Python performs offline filesystem packaging and hash
verification; model inference, source routing and circuit execution remain in
native Tern. This command performs no training or weight conversion.

The package preserves every root learned/optimizer/configuration/tokenizer file
byte for byte, plus auxiliary descriptors. It replaces only tool binding
metadata and the raw filesystem circuit with the canonical64-byte UTF-8
profile. Token IDs, vocabulary padding and all other raw tool sources remain
unchanged. The filesystem raw graph is re-exported and its normalized native
graph must exactly match the already-pinned GPU artifact before sealing.

The checkpoint includes relative `tool_sources/`, `native_session/`,
`native_calls/`, `operator_profile.json` and `canonical_fs_profile.json` assets.
`native_bundle.json` resolves the raw sources locally; both copies of
`tools.json` carry the same versioned Session2 binding. The ordinary legacy
tool loader continues to reject this execution profile. Use the native
Session2 byte/routing/call pipeline, not a legacy graph-only decoder.

The caller must supply the reviewed raw operator-file SHA-256. Its logical
identity binds tokenizer, model configuration, interfaces, registry, runtime,
call profile, capability bounds and evaluation exclusions. All declared assets
are individually checked. Paths reject traversal and symlinks, input/output
trees must be separate, and existing output directories are refused.
`native_binding.json` inventories every packaged file; `BOUND.sha256` is written
last. Failure leaves an unsealed partial directory for inspection. Assets may
be hardlinked; treat packaged tensors as immutable and write training output to
a fresh directory. Never modify files in place through a shared hardlink.

Verify an existing package without loading model tensors:

```sh
uv run python scripts/stage1_native_binding.py --verify CHECKPOINT
```

The local prepared checkpoint at
`build/stage1/local_native_prepared_v2/step_00224` has1,066 inventoried files and
454 preserved checkpoint/auxiliary files. Its binding SHA-256 is
`4e70361267162dc6ef0759f7df054c3e1d9c9488705d2d900da592a57e06e3d6`.
Runtime/call/operator logical pins remain respectively
`7bd117c132596e3921e867d4d23aed459e112ff17a8983b41d334c5208814a76`,
`400716e3bbaf7360c24761a13f1165e3412d747c6dc32d67725204e1589501ea`,
`4ba50f2c770026d762997af8a71bfff759af77f8a3871f2b60e54467117be25f`.
Preparation including actual FS re-export took9.15 seconds, peak683MiB RSS,
minimum57% free system memory. Independent full-inventory verification took
1.77 seconds and33MiB RSS. Resource receipts are under
`build/stage1/native_binding_v2/` (preparation) and
`build/stage1/native_binding_v1/` (the earlier independent inventory verifier
resource receipt). The final v2 inventory was also independently verified.

This is an unpromoted ten-capability local runtime candidate. Actors, latent
serving, common-call adapters, page search, providers and live I/O stay disabled.
The23 compiled components are assets, not23 advertised or learned capabilities.
Packaging does not establish new policy competence; positive/failure operation
coverage, held-out free generation, language retention and assistant validation
remain required. Historical descriptors/source paths are provenance, not an
execution fallback or an advertisement.

Focused fixtures check state preservation, relative relocation after deleting
original inputs, tamper detection, missing/mismatched pins, unsafe paths,
symlink/duplicate-key rejection, overwrite refusal and unsealed failure. The
full pre-merge check was skipped at the user's instruction.
