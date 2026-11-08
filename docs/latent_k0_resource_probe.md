# Full-model ordinary K0 resource probe

This unbound diagnostic measures the existing ordinary update path at D768,
12 layers, V179334, B1 and N256 before attempting N512. It does not create a
model view, copy BOUND authority, admit ordinary training data or establish
quality. The source is the immutable initial self-contained checkpoint at
`build/stage1/local_native_prepared_v2/step_00224`, not a latest trained candidate.
No latent donor is used and no base checkpoint is written.

The raw `native_binding.json` pin is
`4e70361267162dc6ef0759f7df054c3e1d9c9488705d2d900da592a57e06e3d6`.
The metadata staging script inherits its 1,066 previously authenticated file
hashes and stat sizes, adding hashes of the two small binding/BOUND headers.
The resulting complete 1,068-file canonical source inventory pin is
`16c1879a1e2dd89ae6b8ee7c590ead10f7713b8530f999dda0b6eba80665ea27`.
This is explicitly inherited verification, without a new full-model rehash.
Source file sizes/mtime/inode are checked before/after each bounded phase.

The source clocks are independent: grouped/base SRM313701, embedding U313701,
embedding SRM0. The native initializer verifies every flat clock header against
the authenticated table. Its delta uses fresh zero latent layer6/kmax2/seed0,
fixed scale1<<24/gain1<<16, new global/class/U counters0 and base seed20261108.
The request sets ordinary base learning rate67109. The source's carried
embedding update settings/state are loaded, without ternarizing the embedding
or replacing its clock. Joint backward counter65 is a declared new objective
counter, not the source's next ordinary-SFT quantization counter.

Inputs come from the first accepted TRAIN document in assistant replay manifest
`6f02d9c96748c4f80fe9f354741c63677bd73508d0bd25e45f92cf8773ad3921`.
Its complete 1,419-token u32LE document hash is
`447f296dddc7713a4b9382c94c5e4a801a96e5b922c3797e9563afe0914d9068`.
The first257 tokens provide N256 inputs plus their independently read next
targets. Targets use stored source mask at index i+1, giving243 supervised
positions. The complete small document/mask and source-row/framing witness
are preserved. The original role-marked framing is retained, with no inserted
BOS or padding and no encoded latent THINK178363. No document boundary is
crossed. These checks do not certify the mask producer or admit a mixed archive.

Initializer schedule/profile declarations bind the actual resource-input files.
Those files deliberately use the standalone diagnostic's one-dimensional input
ABI and a `resource-only-ordinary-window` witness. They are **not** strict
ordinary-producer buckets; no mixed runner is invoked. The profile's renderer
hash names the baseline rendering reference; the witness separately states the
actual original role-marked source framing. A later ordinary archive still
requires its own compatible renderer profile and independent producer receipt.

Stage metadata with Python standard library only:

```sh
python3 scripts/stage1_k0_resource_inputs.py --repo-root /Volumes/PRO-G40/Code/ternary \
  --out /Volumes/PRO-G40/Code/ternary/.claude/worktrees/codex-stage1-k0-resource/build/resource_N256 --N 256
```

Each subsequent phase requires a separate compute lease and guard invocation:

```sh
python3 scripts/run_stage1_k0_resource_probe.py --stage init \
  --plan build/resource_N256/plan.json \
  --plan-sha256 1a9f5695560cf0575d95182cee1789113f1dbdc373529fc70b28011da5a633e1
```

Then the same guard with `--stage compile`. Both phases have60s/1GiB caps,
heap512MiB/four threads and a25% free-memory floor. The initializer reuses the
unchanged native binary pin
`c259d001aaca9fb9108858c14eeee06b55a3efb77f77885678be1f75ec47ed9f`.
It only emits the fresh delta. The resource binary must be compiled separately.
After inspecting those terminal results, a new GPU lease can run `--stage gpu`
with the produced `--binary-sha256`, a60s/8GiB group cap and the same free floor.
The pinned GPU command includes `etrit=1 attn=recompute attn_chunk=128
layer_recompute=1`; HT reads these global options before constructing contexts.

The probe retains one model context with existing trainable parameters,
optimizer buffers and the policy's aggregate gradients. The rough expected
process allocation is6–8GiB; the free-memory floor, rather than that estimate,
is authoritative. The controls compare every final hidden row and loss against
the zero latent module using matched targets, then perform one genuine direct
ordinary backward/base update. It requires a nonzero grouped-head gradient and
changed head master, unchanged unused latent numeric/U state, base/group clock
increment, embedding U increment and unchanged embedding SRM clock. Only small
loss/metrics/scope outputs are saved. N512 remains unlaunched until N256's
terminal telemetry is reviewed.

The separately leased native initializer passed in0.274s, peak34,400KiB and
minimum free60%. It emitted23 inventoried files/1,786,789 bytes plus the separate
receipt. Output inventory SHA
`b2acc3e721e5dfa0910a1b3a1c9f4bae2964407145985d2a4e6337679864e3f8`;
receipt raw SHA
`e5b894ad1e5d263a2caf6de0251ce73dcf24c4fe7be675ee1f69ac63f2720b25`.
All emitted hashes/sizes and77 authenticated clock headers passed. A small
independent Python standard-library inspection also verifies all7 typed latent
NPY arrays, including their shapes, zero matrix/U state and fixed gains/scales.
All1,068 source files retained their sizes/mtime/inode; no full rehash is claimed.

The separately leased compilation passed in5.128s, peak950,832KiB and minimum
free62%, without model execution. Resource source SHA
`4f56386eabd796a0313ea0ac20173a4d7229ac37f9912cb7a1acd4f628cad275`;
compiled binary SHA
`68358d7b8b716cd65b5a41d04eef32b61b2c23650529c55739739a91917edc14`.
The subsequent separately leased N256 native Metal probe passed in8.0186s,
peak process-group5,122,576KiB (about4.89GiB), minimum free36%, exit0/no cap.
All final hidden rows and per-position losses match the zero-module control
exactly. The genuine ordinary update has188,912 nonzero grouped-head gradient
entries and23,732 changed head master entries. This count concerns master
weights; effective quantized changes were not separately measured here.
Grouped-head SRM increments313701→313702, embedding U313701→313702, embedding
SRM remains0 and latent U remains0. The complete unused latent numeric state
matches its initial files after the update. Source sizes/mtime/inode remain
unchanged; no source-content rehash or saved model checkpoint is claimed.

Retained command/input pins are in `build/resource_N256/plan.json`; guard
logs/telemetry and `gpu_result/metrics.npy` refuse overwrite. This is one
unbound ordinary-resource update, with no learned actor/THINK selection,
quality, serving or producer-admission claim.

N512 then passed under two new separate leases, with its own logical/request
and fresh delta. Its source513-token window has465 supervised targets and uses
the same complete TRAIN document witness. Plan raw SHA
`396625ecfb033760a4d8b3194bceac0cf565728ca987321afbfd21a85afaab5e`;
fresh receipt raw SHA
`69845a7a9bd56ca21933affa73b216c5c6106eade6efc475278fea5938bcbaec`;
delta inventory SHA
`b96c69d83b6e1abfb8a1d73ebf0f8289d38603765e4130671d620943b4c11d20`.
The initializer took0.2723s, peak34,432KiB, minimum free58%. The same pinned
resource binary then passed N512 in6.0941s, peak4,879,232KiB (about4.65GiB),
minimum free32%, exit0/no cap. Every hidden row and loss matches its zero-module
control;188,912 nonzero head gradients and24,137 changed head master entries
prove an actual update. Grouped-head SRM and embedding U313701→313702,
embedding SRM0→0 and latent U0 are exact. All unused latent numeric state and
source stat identities remain unchanged. N256/N512 timings and sampled RSS
reflect separate cache/system conditions, not a throughput comparison.
Neither run saves a model, modifies the source, or admits a training bucket.
