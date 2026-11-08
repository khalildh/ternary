# Nonzero committed latent-history proof

The existing tiny native test covers reason/commit/cache restore for one actor,
and reference BPTT tests use injected nonuniform ledgers. The eight certified
full-model actor phase records start at zero ledger/initial_z. They establish
first-THINK behavior but not later reasoning after nonzero steering was committed.
Those records remain unchanged.

The targeted numeric proof uses two private decoders sharing immutable model
parameters. Both acquire nonzero z through native reason_step. Commits are actual
greedy model choices, copied into history and explicitly checked to exclude
THINK/control markers. Actor A commits at two new positions under distinct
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
The toy CPU native proof passes; actual full-model GPU execution is staged and
requires the shared exclusive lease.

This is manual harness scheduling and numeric/private-history coverage.
Compiled actor-controller authorization, learned THINK selection and learned
coordination are not claimed. The nonzero structural module donor is explicitly
unreviewed; these artifacts are not automatically a quality-training dataset.
