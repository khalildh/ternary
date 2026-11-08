# Native opcode training data: verification foundation

The frozen local-native-v3 candidate uses the real D768/L12/V179334 model and
the explicit runtime/operator profile from PR299. This followup prepares offline
training data; it does not replace production Tern/Metal execution with Python.
No new corpus or policy-training result is claimed by this initial milestone.

`tfs.native_verify.Circuit` reads the actual normalized artifact, including its
materialized feature weights, explicit input/output maps, position definitions,
trit ReGLUs and attention weights. It evaluates selected output cells so a
large-vocabulary composition check can inspect the next supervised target's mask
without allocating a V-by-T result. Native head scaling cancels exactly; optional
SciPy sparse **int64** multiplication avoids padded zeros, with exact integer
softmax/rounding shared with the existing compiled-net reference. There is no
semantic feature callback. `uv run --extra native-data ...` enables this offline
acceleration; the dense integer path preserves the same semantics.

ReGLU terms accumulate in bounded chunks. Preflight estimates include values,
layer temporaries, heads and score matrices. Actual process memory and the25%
system free floor remain separately guarded. A first real-profile benchmark
stopped at its600MiB RSS ceiling while beginning SHA; only its completed FS/calc
checks passed. That telemetry and partial results remain preserved.

The corrected benchmark passed in3.359 seconds, peak group RSS445.3MiB,
minimum free memory63%, no model or GPU. Calculator17 physical positions/340
core fields, canonical FS64107 positions/2140 fields and complete SHA abc856
positions/17120 fields matched independent definitions exactly. SHA's digest also
equals hashlib. Compute throughput was3954/1092/740 positions per second for
these particular histories. These are component measurements, not a fresh
composite-routing proof or a corpus-scale performance claim. Private extra
outputs were not checked in this benchmark. See the pinned report in
`native_data_verification_benchmark.json`.

The data ledger now pins retention_v3 and the separate assistant-only validation
suite, excludes all245 evaluation documents from every mixture split, and checks
original source identities before reframing. Whole-document identity uses original
uint32 little-endian bytes including EOT0; generated BOS-led chat documents rotate
that one separator before hashing. Reframing cannot bypass an exclusion.

Primitive operations may share a topology across splits only under an explicit
disjoint-argument axis. Composed DAG holdouts remain mandatory across auxiliary
sources; dictionary aliases/compositions follow canonical body ownership. Every
supervised MODEL next target must pass its actual selected composition deny wire.
Forced responses, opaque prompts and supplied adversarial controls are separate
from supervised invocation/argument/grounded-answer targets. Raw disabled actor
or THINK IDs from conformance tapes are never positive policy labels: literal
text in FS fields uses ordinary byte/BPE IDs.

Next is a representative real-tokenizer native-opcode corpus under the fresh
canonical package binding, with source-isolated router/frontend/composition
verification and per-operation counts. Broad generation or GPU jobs require a
new shared resource lease. Common/actor/provider/latent sources remain excluded.
