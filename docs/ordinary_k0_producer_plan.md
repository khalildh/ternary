# Ordinary implicit-zero producer staging

Implementation and one selected-document native diagnostic pass. Corpus-scale
production conversion, full original-source audit, model loading and trusted
producer admission remain outside this result.

The exact merged PR321 sidecars remain unchanged: ordinary K0 int64 tokens[S,N],
targets[S,1,N], no dense state/actor files, TRAIN only. Initial skill buckets
use N64/128 and language buckets N256/512; all are within the existing ABI.
Preserve the 82e81ac0ca0bd53b6d1dc856fdd450056e82f8a23e7474ec14f27dfdcf4930a0
eight-slot content-pin golden. Scalars bind raw renderer/tokenizer/baseline
native-binding/runtime hashes, semantic operator identity and actual THINK ID 178363.
Source decoder profile is q4/RoPEint1/T01024/YaRN8192/Q15/KVQ4, B1 per record.

A native Tern converter reads source whole documents, roles and masks;
selects deterministic eligible source-rendered N+1 spans without crossing a
document, padding or all-masked records; and emits exact manifests/metadata.
Independent reference/process glue reopens the pinned source, verifying full
canonical uint32-LE whole-document IDs, exclusions/dedup, every target origin,
mask and next-token value including source[start+N]. Whole-doc no-THINK and
static ordinary-source construction establish the declared zero latent history;
this is not a certificate for arbitrary model rollouts, hidden states or actors.

Proposed separate receipt version1/kind `verified-ordinary-k0-producer-audit` binds
five scalar identities and decoder profile, original source manifests and raw
token/mask/lineage inventories, native writer source/binary, independent verifier
source identity, selected source-window witness inventory, every output eight-slot
bucket pin and explicit check counts. An independent root/external verifier must
pin that receipt and verifier identity before admission. Manifest booleans or an
unsigned self-asserted receipt do not authorize external training.

Most short native task documents cannot provide N256/512 windows. Skill N64/128
reduce that selection bias; families still shorter than N+1 remain explicitly
uncovered. Further N1..512 choices fit the existing ABI, without padding or
cross-document concatenation. Coverage must come from emitted windows, not from
the upstream catalogue size or loaded components.

The staged implementation is `examples/build_ordinary_k0.tern`, with lightweight
frozen-format helpers in `ordinary_k0_format.tern`. The writer reads whole raw
source documents, compares their canonical hashes, derives skill policy/tool
origins from original verified body rows or derives assistant masks from strict
original chat roles, and checks stored masks. It rejects the added THINK ID
anywhere in each checked document, including outside a selected window. It then
selects source-order nonoverlapping target spans of width N+1, skipping all-masked
windows and tails, and emits the exact PR321 arrays/sidecars. No hidden state is
read or fabricated. Bounded initial real profiles are skill N64/128 and language
N256/512, at most 32 records per bucket. Source-stage metadata enumerates TRAIN
descriptors only.

`scripts/stage1_ordinary_k0.py stage` enumerates bounded source metadata without
scanning/hashing token files. It accepts only the sealed skill `50fc` and assistant
`6f02` source identities and the fixed `4e` capture profile. Tern performs document
validation, mask derivation, window acceptance and all output array assembly.
`audit` is an independent reference: it validates sealed parent token/mask and
auxiliary inventories and reopens every complete checked document, reconstructs
the exact window selection, and compares every token and next target, including
the last source token. Its receipt inventories every raw N+1 window hash, source
and output identities, masks/origins, exclusions, reference sources and the exact
eight-slot content pin. `selected-audit` deliberately omits full-source hashing
and labels its output selected-document-only diagnostic evidence. Neither mode
grants admission; a separate independent gate must authenticate the source,
baseline/profile and verifier/receipt identities. The selected native diagnostic
below does not replace the full source-inventory or admission gates.

Source framing is explicit: skill documents use `chat-v1-bos`, assistant replay
uses original role-marked `uint32-le-eot0-v1`. Both preserve their actual source
tokens and index spans in that original sequence. Plain general-pretraining
documents are rejected by this implementation: the frozen PR321 shared chat-renderer
profile cannot silently be relabeled as plaintext. A general source would require
a separately approved renderer/profile contract; none is added here.

Twelve small interpreter/reference fixtures pass, covering both source recipes,
the unchanged `82e81` pin golden, every masked/unmasked target and role, last-target
tampering, forbidden THINK outside the chosen window, source-mask and origin
tampering, exclusion/duplicate/unsupported-source rejection, and sealed-parent
whole-TRAIN-document membership. Their synthetic manifests are not eligible
production sources. No model/trainer is imported by the native writer or pin
helper.

The first selected actual assistant diagnostic stopped at its ten-second inner
interpreter timeout while hashing the 3,823-document exclusion metadata. It emitted
no bucket or receipt. Whole guarded elapsed time was 10.128 seconds, sampled
process-group peak 65,404,928 bytes and minimum 62% free memory. The failed output
directory and metadata plan remain at ignored
`build/stage1/ordinary_k0_selected_assistant_v1`; its plan pin is
`4defee34747eb395daab218a126cb4f14ba84b99d2f8bdaf6e33754c83ba72ce`.
The strict exclusion check was not weakened.

A separately leased `stage1_ordinary_k0_diagnostic.py --native` run passed on
source commit `3aa1249`, preserving the failed interpreter output. Metadata
staging, compilation, native emission and independent selected-document audit
all completed in 1.058 seconds total, sampled peak 171,704,320 bytes and minimum
60% free memory. Individual numeric phase durations were not sampled. It used no
model, GPU or full-source hashing.

Output is ignored `build/stage1/ordinary_k0_selected_assistant_native_v1`. The
original complete 1,419-token assistant document has canonical SHA
`447f296dddc7713a4b9382c94c5e4a801a96e5b922c3797e9563afe0914d9068`.
Its source span `[0,257]` supplied one N256 record, 243 supervised targets and
13 masked targets. All 257 source tokens, the complete document hash, every
origin/mask, all input tokens, and every target including the actual final
source target matched the independent reference. The plan pin remained `4defee...`.
The strict frozen eight-slot bucket pin is
`7fbcd4b5dd99d2c53d539d020e5c26695bad964fefe77ee5662c110ebd8924ff`.
The source-window raw-u32 SHA is
`2a4d7513fd289d0982e98bc455896d6aa4c41613d6803dbcb830162925c5806f`;
the separate model resource probe independently confirmed identical token/target
values, with deliberately different array headers/shapes. That resource result
does not transfer producer authority or establish trained quality.

The selected-only receipt SHA is
`ef43d005cf04646ac67f001da68cc45fd2f7e8aab3a8a9b8fcedbd01669b9d61`;
native writer binary SHA is
`07ab4103f856bf2cbddd0bb1ea1711670f4eb8df2fa4190d53a26c1e2f386157`.
Both execution and audit records declare `full_source_inventory=false` and
`trusted_admission=false`. Full original-source hashing and independent
authenticated producer admission remain separate later gates.

## Staged full-source audit

`stage1_ordinary_k0_bundle.py` is sequential process glue. It compiles once,
stages up to 512 source-order TRAIN descriptors per bucket, invokes the native
writer for at most 32 records, and invokes full independent parent-source and
window audits for skill N64/128 and language N256/512. Every audit verifies the
original token/mask and auxiliary byte inventories against the sealed50fc/6f02
manifests, and checks descriptor membership in original complete TRAIN documents.
The output reports prepared/checked/selected documents, shortfalls, emitted
windows, policy/masked targets, all-masked skips, incomplete remainders and
unvisited windows left by the record limit, grouped by validated source family.
It does not infer catalogue-wide coverage from those bounded prefixes.

This full-source command is staged, **not executed**. It hashes original source
files and needs a separate explicit CPU lease; preserve all earlier outputs:

```sh
PYTHONPATH=. /Volumes/PRO-G40/Code/ternary/.venv/bin/python \
  scripts/stage1_data_guard.py --seconds 30 --mib 256 \
  --report /Volumes/PRO-G40/Code/ternary/build/stage1/ordinary_k0_source_buckets_v1.guard.json -- \
  /Volumes/PRO-G40/Code/ternary/.venv/bin/python scripts/stage1_ordinary_k0_bundle.py \
  /Volumes/PRO-G40/Code/ternary/build/stage1/native_corpus_250k_v1 \
  /Volumes/PRO-G40/Code/ternary/build/stage1/assistant_replay_v1 \
  /Volumes/PRO-G40/Code/ternary/build/stage1/ordinary_k0_selected_assistant_native_v1/profile.json \
  /Volumes/PRO-G40/Code/ternary/build/stage1/ordinary_k0_selected_assistant_native_v1/decoder.json \
  /Volumes/PRO-G40/Code/ternary/build/stage1/ordinary_k0_source_buckets_v1
```

The converter never chooses or loads the learner. Dataset package/capability
profile pins remain the fixed4e capture identities. The later job must separately
authenticate the immediate model-source byte inventory, including any selected
trained checkpoint; it must not mistake4e for a required learned-weight donor.
An output content seal or complete independent source audit still does not grant
trusted external admission. No actor records, runtime/training schedule, general
plaintext profile or model parameters are emitted.
