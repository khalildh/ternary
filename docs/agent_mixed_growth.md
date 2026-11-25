# Selective mixed-checkpoint growth

`crowd.agent_mixed_growth` prepares an append-only depth candidate from a
complete mixed-v4 source package. The externally pinned plan names one agent,
the baseline package, the frozen workload and probe identities, the extra layer
count, and a matched continuation budget. A trusted capacity verifier checks
independent routing, data coverage and invocation controls. Those controls
support a capacity hypothesis; they do not establish a benefit before training.

The candidate keeps all old parameter and optimizer bytes, the eight latent
files, schedule and class counts, cursors, seeds, token IDs, compiled circuits,
runtime assets, and evaluation pins. It changes only the depth field of cfg and,
when present, appends window rows from the previous final layer. New layers
reuse the repository's zero-residual initializer, with copied input weights,
zero output projections and fresh per-layer optimizer clocks. Global visits,
embedding U and latent U keep their original values. No existing layer is
reindexed, including the latent insertion layer.

An independent structure check authenticates both complete package IDs and
rejects changed old bytes, interfaces, clocks, cursors or new-layer templates.
The reference probe check compares full word/group scores, incremental scores,
supplied latent steps and old-layer caches for the same frozen inputs. The
receipt is for those reference probes. A native executable must still be
qualified for the new depth and rebound to the exact package before serving.
In particular, a launcher that requires the old layer count is not promoted by
this check.

`validate_matched_jobs` checks both native mechanics jobs against their trusted
IDs and the growth plan. It requires the same data, trainer, verifier scope,
checkpoint cadence and update count, and computes the exact sequence of bucket
records visited from the saved cursors. Input positions and target cells are
matched; target-cell counts include masked cells. Actual compute, latency,
memory and held-out quality must be measured on the two resulting candidates.
The check never treats a shape increase or an exact initial probe as improved
capacity. Growth, hashing and real-model probes require the resource owner's
explicit lease and byte budgets. Tests use only tiny reference fixtures.
