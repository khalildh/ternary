# Ordinary implicit-zero producer staging

Implementation staged, with small interpreter/reference fixtures. No actual
corpus conversion, native-compiled run, model load, or trusted admission has run.

The exact merged321 sidecars remain unchanged: ordinary K0 int64 tokens[S,N],
targets[S,1,N], no dense state/actor files, N256/512 initially, TRAIN only.
Preserve the82e81ac0ca0bd53b6d1dc856fdd450056e82f8a23e7474ec14f27dfdcf4930a0
eight-slot content-pin golden. Scalars bind raw renderer/tokenizer/baseline
native-binding/runtime hashes, semantic operator identity and actual THINK178363.
Source decoder profile is q4/RoPEint1/T01024/YaRN8192/Q15/KVQ4, B1 per record.

A native Tern converter will read source whole documents, roles and masks;
select deterministic eligible source-rendered N+1 spans without crossing a
document, padding or all-masked records; and emit exact manifests/metadata.
Independent reference/process glue will reopen the pinned source, verify full
canonical uint32-LE whole-document IDs, exclusions/dedup, every target origin,
mask and next-token value including source[start+N]. Whole-doc no-THINK and
static ordinary-source construction establish the declared zero latent history;
this is not a certificate for arbitrary model rollouts, hidden states or actors.

Proposed separate receipt version1/kind verified-ordinary-k0-producer-audit binds
five scalar identities and decoder profile, original source manifests and raw
token/mask/lineage inventories, native writer source/binary, independent verifier
source identity, selected source-window witness inventory, every output eight-slot
bucket pin and explicit check counts. An independent root/external verifier must
pin that receipt and verifier identity before admission. Manifest booleans or an
unsigned self-asserted receipt do not authorize external training.

Most short native task documents cannot provide N256/512 windows. Initial buckets
will report eligible/selected families honestly, likely dominated by SHA and a
few long VM documents. Additional shorter profiles would need an explicit later
plan; no silent cross-document concatenation or padding is allowed.

The staged implementation is `examples/build_ordinary_k0.tern`, with lightweight
frozen-format helpers in `ordinary_k0_format.tern`. The writer reads whole raw
source documents, compares their canonical hashes, derives skill policy/tool
origins from original verified body rows or derives assistant masks from strict
original chat roles, and checks stored masks. It rejects the added THINK ID
anywhere in each checked document, including outside a selected window. It then
selects source-order nonoverlapping target spans of width N+1, skipping all-masked
windows and tails, and emits the exact321 arrays/sidecars. No hidden state is
read or fabricated. Bounded initial real profiles are N256/512 and at most32
records per bucket. Source-stage metadata enumerates TRAIN descriptors only.

`scripts/stage1_ordinary_k0.py stage` enumerates bounded source metadata without
scanning/hashing token files. It accepts only the sealed skill50fc and assistant
6f02 source identities and the fixed4e capture profile. Tern performs document
validation, mask derivation, window acceptance and all output array assembly.
`audit` is an independent reference: it validates sealed parent token/mask and
auxiliary inventories and reopens every complete checked document, reconstructs
the exact window selection, and compares every token and next target, including
the last source token. Its receipt inventories every raw N+1 window hash, source
and output identities, masks/origins, exclusions, reference sources and the exact
eight-slot content pin. `selected-audit` deliberately omits full-source hashing
and labels its output selected-document-only diagnostic evidence. Neither mode
grants admission; a separate independent gate must authenticate the source,
baseline/profile and verifier/receipt identities. Native execution still needs
a leased compiled parity run before it can be claimed.

Source framing is explicit: skill documents use `chat-v1-bos`, assistant replay
uses original role-marked `uint32-le-eot0-v1`. Both preserve their actual source
tokens and index spans in that original sequence. Plain general-pretraining
documents are rejected by this implementation: the frozen321 shared chat-renderer
profile cannot silently be relabeled as plaintext. A general source would require
a separately approved renderer/profile contract; none is added here.

Eleven small interpreter/reference fixtures pass, covering both source recipes,
the unchanged82e81 pin golden, every masked/unmasked target and role, last-target
tampering, forbidden THINK outside the chosen window, source-mask and origin
tampering, exclusion/duplicate/unsupported-source rejection, and sealed-parent
whole-TRAIN-document membership. Their synthetic manifests are not eligible
production sources. No model/trainer is imported by the native writer or pin
helper.

The first selected actual assistant diagnostic stopped at its10-second inner
interpreter timeout while hashing the3823-document exclusion metadata. It emitted
no bucket or receipt. Whole guarded elapsed time was10.128 seconds, sampled
process-group peak65,404,928 bytes and minimum62% free memory. The failed output
directory and metadata plan remain at ignored
`build/stage1/ordinary_k0_selected_assistant_v1`; its plan pin is
`4defee34747eb395daab218a126cb4f14ba84b99d2f8bdaf6e33754c83ba72ce`.
The strict exclusion check was not weakened. A separately leased
`stage1_ordinary_k0_diagnostic.py --native` run will compile the Tern writer and
verify the same first complete assistant document plus one N256 window, emitting
explicit selected-document-only evidence. Full original-source hashing and
independent authenticated producer admission remain separate later gates.
