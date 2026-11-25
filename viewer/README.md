# Computation Atlas

A working browser application for the **same real toy-agent computation** in its
structured integer neural model, lowered recurrent ReGLU network, and exported C.
No publishing is performed by the preparation scripts.

## Run the bundled replay

From the repository root:

```sh
python3 viewer/server.py --port 7860
```

Open `http://127.0.0.1:7860`. No third-party Python packages, native libraries,
weights, or build step are needed for replay. Alternatively serve `viewer/public`
from any static HTTPS host (or a localhost HTTP server). Use relative asset URLs
when deploying under a subpath. `file://` is not supported because traces use
fetch and SHA-256 verification. Browser JavaScript never converts int64 values
to floating-point numbers: all tensor and operand values are decimal strings.

The default selection is the causal site at tick 50, attention head 3, key
position 8: flattened tensor element `3 * 160 + 8 = 488`. Change the component,
tensor operation or element; use the range, timeline, next/previous, phase filter
or first-divergence button to move all three representations together. The
catalogue includes **878 operations and their actual gate counts**. Replay
includes **13 representative output gates and 65 native SSA cells**, including
affine operands, rather than downloading all 5,908,241 gates. Unrecorded elements
are labeled unavailable, never synthesized. In live mode, request any retained
tensor element or select a gate offset within its operation to inspect lowering
intermediates. Eliminated/aliased outputs may have no retained assignment.

The real conversation `delegate, 11, 15, book B` completes in 181 ticks. Its child
receives the question, computes addition in the inline skill after block 2, and
returns `label27`; the parent publishes that answer. The matched intervention
zeros one head-3 weighted-value contribution during the root-question BOS at
block 1. It changes internal/output state at tick 50 and the subsequent codebook
logit margin, while preserving tokens, actor coordination, the skill result 26,
and the final answer. This is an observed behavioral null, not global component
dispensability. The full discovery study remains in
[`docs/native_agent_discovery.md`](../docs/native_agent_discovery.md).

## What was verified

Both baseline and intervention independently execute the structured `Graph`,
`LensNetwork` and native C on each tick. They match **171,752 raw state/observer
scalars per tick**, totaling **62,174,224 scalars across 362 ticks**. Because all
outputs agree before feedback narrowing, this establishes recurrent trajectory
parity by induction. Natural capture also matches the uninstrumented plain
export on all 181 ticks. All selected native values equal the lowered wire bank;
retained source tensor boundaries are separately compared with the structured
node outputs. Native affine sums shown in the UI are calculated from the captured
native operands; they are not separate reads of the C stack accumulators.

`native_value_capture.py` adds a separate bounded ABI to `entry.c`; normal
`reglu_step` stays intact. The successful native execution copies at most 1,024
selected immutable SSA cells before freeing its workspace. It does not execute
a graph, patch values, expose the whole bank, or change checked overflow order.
Both shared and explicit generated arithmetic are tested, including overflow,
negative/zero factors, int64 precision, capture bounds, and survey cleanup.

All source snippets are actual executed generated C with file/line/hash identity;
shared arithmetic helpers show `survey_factor`. Component and source labels come
from the verified exporter provenance. The UI calls these **provenance**, not
hypothesized learned semantics. High-level operations expand to many arithmetic
nodes/gates; intermediate wires without a corresponding structured boundary are
shown as such. The matched intervention is specifically equivalent at its known
boundary; arbitrary predicate replay is not claimed equivalent to a structured
model intervention.

## Versioned trace format

`public/traces/delegate/manifest.json` has format `synchronized-computation-v1`:

- `identity`: archive, program, provenance, graph-file, native-manifest and native
  library SHA-256 identities, tool-file hashes, plus the preparation base commit.
- `files`: SHA-256 for the lazy catalogue and every per-variant/tick shard.
- `timeline`: tick, input phase/position/latched actor, and variant equality.
- `summaries`: complete actor transcripts, control records, skill events, answer,
  fault and halt state for both runs.
- `coverage`, `intervention`, `first_divergence_tick`,
  `first_behavior_divergence_at`, and `propagation`: scope and measured outcomes.

`catalogue.json` contains provenance operation metadata, gate counts, and the
bounded sample's exact signed affine edges and C/source locations. Each
`baseline/NNNN.json` or `intervention/NNNN.json` contains context, output digest,
full-output verification counts, selected port values, and selected internal
values. Structured inputs retain their shapes and first eight values, with a
`total` count indicating truncation. Inputs are **before** the tick; values and
port outputs are **after** it. Phase 0 context still holds the previous latch.
The browser lazily fetches the two current tick shards, verifies their hashes,
and retains a small cache. The manifest identifies content but is not a digital
signature: trust the deployed repository/version as the root of trust.

## Reproduce traces (CPU only)

Use the artifact locations described in the exporter/lens documentation. Large
artifacts deliberately remain outside Git and outside the frontend. The source
export must include its generated C, not just the five-file inference package.
Set these shell variables to administrator-owned absolute paths:

```sh
export TERN_DEVICE=cpu TERN_NO_GPU=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
# PLAIN: complete exact C export, ARCHIVE: its packed inline.npz
# PROVENANCE: matching nodes.json/provenance.npz, GRAPH: structured graph directory
# SURVEY: prepared native survey export, CAPTURE: new value-capture export directory
python -m tfs.native_agent_survey "$PLAIN" "$SURVEY" --archive "$ARCHIVE" --provenance "$PROVENANCE"
python -m tfs.native_value_capture "$SURVEY" "$CAPTURE" --objects
python "$CAPTURE/build.py" --jobs 2
python -m tfs.computation_viewer --graph "$GRAPH" --archive "$ARCHIVE" \
  --native "$CAPTURE" --plain "$PLAIN" --provenance "$PROVENANCE" \
  --out build/new-replay --states build/viewer-states
```

To reconstruct the structured graph using the existing local checkpoint and
arithmetic/clock artifacts:

```sh
python -c "from tfs.reglu_lens import rebuild; base, _, _ = rebuild(); base.save('build/viewer-graph')"
```

Use the `REGLU_LENS_*` overrides documented in `tfs/reglu_lens.py` when artifacts
are elsewhere. The native survey binds archive and provenance digests; the
viewer checks those identities, graph ABI/initial state, full run parity, and
selected internal boundaries. A mismatched graph fails rather than creating a
plausible trace. Copy a successfully validated new replay into the public trace
directory only after reviewing the changed identities and expected results.
The current case and intervention are intentionally allowlisted in code; changing
families requires generating and reviewing another trace, not arbitrary public
prompt input.

## Bounded live CPU mode

The server launches one disposable worker per request with a 35-second wall limit,
25 CPU-second limit, at most 1,024 captured values, one concurrent computation,
and (on Linux) a 3 GiB address-space ceiling. The worker recomputes the selected
tick in all three backends from a pinned input-state cache and checks the output
hash against the replay. This is actual live computation of that tick, not a
fresh arbitrary conversation. Request bodies are at most 512 bytes; only tick,
variant, provenance-node ID, tensor element and optional node-relative gate
offset are accepted. No paths, code, weights or prompts are accepted by HTTP.
Use the hosting platform/reverse proxy for production TLS and request-rate limits.

Create a private config outside `viewer/public`:

```json
{
  "graph": "/artifacts/graph",
  "archive": "/artifacts/inline.npz",
  "native": "/artifacts/capture",
  "plain": "/artifacts/plain",
  "provenance": "/artifacts/provenance",
  "states": "/artifacts/states"
}
```

```sh
python viewer/server.py --write-lock /artifacts/config.json
python viewer/server.py --config /artifacts/config.json --port 7860
```

The lock records file hashes, including generated sources, native libraries,
structured graph and both state caches. It is checked at startup; the configured
artifact storage must remain immutable while the server runs. Native `Program`
also verifies its library and manifest per worker. The lock verifies integrity,
not the trustworthiness of supplied native code: only install bundles built from
the reviewed exporter and pinned archive. The live/replay archive and structured
graph must match. Source provenance and library/manifest checks remain mandatory.
Do not place full artifacts under the static root or bundle them into frontend JS.

## Website and Hugging Face Docker Space

A static website needs only the contents of `viewer/public` (about 4 MiB).
A Docker Space uses the same frontend and Python server:

```sh
# Run from repository root; no public deployment occurs.
docker build -f viewer/Dockerfile -t ternary-computation-atlas .
docker run --rm -p 7860:7860 ternary-computation-atlas
python viewer/prepare_space.py /absolute/path/to/new-space-package
```

The last command writes a self-contained directory with a root `Dockerfile`,
HF `README.md` metadata (`sdk: docker`, `app_port: 7860`), and the required source.
Review and publish that directory using the normal Space repository workflow.
The container defaults to replay, runs as UID1000, pins Python and NumPy versions,
and includes Clang for optional trusted artifact builds. It has no automatic
artifact download and no floating model revision. To enable live mode, mount an
immutable artifact directory and set `VIEWER_CONFIG=/artifacts/config.json`.
Configure this through the Space's trusted storage/build process; never upload
macOS binaries and expect Linux to load them.

### Linux native rebuild

`program.so` here was built on macOS/arm64. **Linux Docker/Space execution has not
been verified in this session: the installed Docker daemon did not respond.**
The static replay and full macOS CPU live path are verified. Linux deployment is
prepared, not a claimed portability result.

On the target Linux architecture, rebuild both full native source packages:

```sh
python /artifacts/plain/build.py --compiler clang --jobs 2
python /artifacts/capture/build.py --compiler clang --jobs 2
python viewer/server.py --write-lock /artifacts/config.json
python -m pytest -n0 -q tests/test_native_value_capture.py tests/test_reglu_export.py
python viewer/server.py --config /artifacts/config.json --host 0.0.0.0
```

The existing builder selects `-shared` on Linux and invalidates cached objects
when the compiler signature changes. Do not reuse a macOS `.so` or binary hash.
Review new platform-specific library/build hashes; packed program and graph
identities must stay fixed. Check a natural tick, intervention tick50 and a later
skill tick through `/api/tick` before enabling public live service. For a local
Docker validation, mount the source/artifact bundles at their configured paths;
compile in a writable preparation directory first, then mount it read-only.

## Scope and remaining limits

One complete delegated conversation and one matched intervention are shipped.
The full provenance catalogue is browsable; exhaustive internal traces and other
conversation families are not bundled. Live capture can inspect retained tensor
elements and individual lowered gates with bounded operands. Inputs/outputs that
were folded or aliased may not have their own gate. High-level source values are
shown only where a verified output-boundary mapping exists. These limits are
visible in the application rather than represented by illustrative graphs.
