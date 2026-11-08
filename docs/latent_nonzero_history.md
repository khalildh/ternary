# Nonzero committed latent-history proof

The existing tiny native test covers reason/commit/cache restore for one actor,
and reference BPTT tests use injected nonuniform ledgers. The eight certified
full-model actor phase records start at zero ledger/initial_z. They establish
first-THINK behavior but not later reasoning after nonzero steering was committed.
Those records remain unchanged.

The targeted numeric proof uses two private decoders sharing immutable model
parameters. Both acquire nonzero z through native reason_step. Commits are actual
greedy model choices, copied into history and checked to exclude the added
latent-THINK/control namespace. They can include legacy base-vocabulary
delimiters. Actor A commits at two new positions under distinct
nonzero steering, then re-encodes again. Actor B is parked with nonzero state
and later resumes at its own new committed position. Each direction checks
all latent buffers, readout/proposal buffers, per-layer activations, full K/V
including unused slots, and private attention scratch against before snapshots.
A later full cache/numeric snapshot is restored into a fresh private decoder;
its continuation must equal the live decoder's semantic state and readout.

The source-faithful profile is explicit: querylevels4, integer RoPE, trained
T01024/YaRN8192, Q15 probabilities, decoder capacity64. A separate process
replays LT.forward with the **actual device-captured** nonzero ledger and
initial_z, comparing every h/z phase. A deliberately flattened history is built
with tensor copies and must change h0. Positive state values are never generated
or substituted on the host. No backward or parameter update is part of this
numeric proof.

Files are `examples/latent_history_probe.tern` (runtime capture),
`examples/latent_history_reference.tern` (separate readonly LT pass), and
`tests/test_hybrid_latent_history.py` (array comparisons/orchestration).
The toy CPU native proof passes in8.58s. Actual full-model Metal execution also
passed at9775d49, with D768/L12/V179334 and the explicit profile above. The
runtime capture, separate readonly LT process and verification completed in
12.62s, minimum free memory36%, peak child RSS about3.74GiB; no guard fired.
The actual greedy committed token IDs were A[237,6,237], B[237]. Token6 is the
legacy `<|/think|>` closing delimiter: these are committable base-vocabulary
tokens, not all ordinary text. The added latent-THINK token178363 and appended
control namespace were excluded. The legacy closing token is a real commit;
successful numeric reason steps still append no token/KV position.

The four captured records are N23/K2, N31/K1, N24/K1 and restored N24/K1.
Each initial_z has623 nonzero coordinates. They contain3/2/4/4 nonzero committed
ledger rows and2/2/3/3 distinct nonzero steering rows, respectively. All h/z
phases match LT.forward exactly. Flattening history changes every one of the768
h0 coordinates for all four records (maximum absolute deltas196502,539688,
1502756,1502756). The fixture therefore detects silently applying current z
across prior positions.

Four parked-OTHER comparisons match205 files each (820 total), including
nonzero latent state, readout, activations, full caches and attention scratch.
Live/restored continuation matches203 semantic files. Sampler OUT scratch and
cumulative saturation diagnostics are excluded from restore equivalence; they
remain included in unchanged-OTHER comparisons.

Reproduction uses a fresh output directory and four input .npy files:
tokens_A/tokens_B int64 committed prefixes, think int64[1], ordinary_upper
int64[1] (historically named ordinary_upper, it only bounds the appended
namespace and permits legacy delimiters). Compile and run:

```text
latent_history_probe BASE LATENT INPUT_DIR NEW_CAPTURE
latent_history_reference history-reference BASE LATENT CAPTURE
```

Set TERN_DEVICE=gpu, TERN_GC_MAX_MB=512 and four threads under an exclusive
lease. `tests.test_hybrid_latent_history.verify` compares all artifacts; its
Python code only reads/compares saved values and does not generate positive
numeric states. Full inputs copy the preserved certified N21 and N30 prefixes;
the structural donor and its hashes are recorded separately as unreviewed.

This is manual harness scheduling and numeric/private-history coverage.
Compiled actor-controller authorization, learned THINK selection and learned
coordination are not claimed. The nonzero structural module donor is explicitly
unreviewed; these artifacts are not automatically a quality-training dataset.
