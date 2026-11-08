# Frozen TRAIN curriculum audit

The current native source has correct, supervised call encodings; it is not
balanced by algorithm or serialization difficulty. This read-only audit checks
the frozen `50fc` TRAIN source, not the model's entire historical training corpus.
It reads metadata, verified body rows and masks, stops before decoding VALID/TEST
records, and generates no new training data. All 3,000 source documents pass
independent invocation/answer segmentation and mask checks. Their 49,760 call
targets and 46,719 answer targets exactly match the recorded annotations. Every
model-written call opener, argument and close is supervised; spell/VM/SHA inputs
match the versioned reference encoders. No missing close mask or corrupted
token mapping was found. This does not measure model logits or prove causality.

The final audit took 0.765 seconds, peak 73,383,936 bytes, minimum 55% free, with no model,
compiler, GPU or full source-array hash. The complete per-family invocation,
answer, failure and marker counts are in `curriculum_audit_v3.json`.

| Legacy VM algorithm | Unique TRAIN inputs | Call targets | Answer targets | Structural templates |
|---|---:|---:|---:|---:|
| gcd | 90 pairs | 2,610 | 635 | 1 |
| sum | 13: n1..13 | 221 | 101 | 1 |
| fib | 13: n1..13 | 377 | 100 | 1 |
| fact | 6: n1..6 | 120 | 47 | 1 |
| divzero | 6: n1..6 | 48 | 72 | 1 |

GCD accounts for 77.3% of VM assembly labels. `vm_mul` has only six positive
targets in this source, against 180 `vm_mod` targets. The first register target
is A 96 times and B 32 times. All algorithms share the same RUN/GO markers: the
model must choose and serialize the program, not merely choose an algorithm
token. There are 128 GO targets, of which only six belong to factorial. Generic
VM `jgt`/`jlt` programs are absent; division is taught only by division-by-zero
cases. This is four positive fixed algorithm templates and one error template,
not broad arbitrary-program supervision or the newer wire-VM backend.

Spelling already has 85–91 documents per operation, so equalizing its five
operation counts would change little. Its 442 calls supply 442 EQ targets,
176 IN separators, 2,168 own-letter targets and 87 own-digit targets. All 26
letters appear, but words are lowercase length 1..8 and all inputs use the new
dedicated letter alphabet. Ordinary BPE word inputs have zero examples. Forced
output letters instead use base IDs 81..106, with loss 0. Count-argument letters
`i`, `o` and `q` occur once each; positional arguments 1..9 have 19/17/15/9/4/6/5/8/4
examples. The task requires translating ordinary BPE text in the question into
the new alphabet and then producing EQ. That mapping/closure burden remains even
though the compiled speller executes correctly. A runtime failure is not needed
to explain the lack of learned calls, but this audit cannot rule out optimizer
or readout problems.

SHA has 60 calls, 60 GO targets and 383 supervised payload-byte targets. Only 199 of
256 byte IDs have any positive payload target; 57 have none. Message lengths
are 0..12 bytes. Its 51,000 forced trace tokens are masked; the source spends 21.0%
of native raw tokens on SHA, while SHA supplies only 503 invocation labels versus
4,029 answer labels. More repeats cannot create positive supervision for the
missing byte IDs. Native runtime support is broader than this policy curriculum.

Composition has exactly two TRAIN DAGs: 90 add→echo and 90 add→add episodes,
with 1,002/2,000 invocation labels and 935/975 answer labels. All second-call
dependencies are present. The frozen family-disjoint composition holdouts must
remain separate: adding their DAGs to TRAIN would destroy that test. Failure on
new compositions is not evidence that many distinct TRAIN DAGs were learned.

Actual v3 source counters show only 204,800 native tokens through step 512,
0.750 raw-source equivalent passes, and 417,792 through step 1024, 1.529 passes.
Under uniform window starts, this corresponds to roughly 4.50 and 9.18 factorial
GO target exposures across all six examples. These are expectations, not exact
per-record window replay or gradient counts. Random 512-token windows can begin
inside a document; most short spell/VM calls still retain their prompt, so whole
context alone is not a sufficient explanation. The new exact-N full-source
collection removes that avoidable context uncertainty and preserves all answers.

The immediate proposal is a separately versioned **TRAIN-only invocation bridge**,
not a new source corpus or heldout-derived examples. Reuse the original source
span from BOS through each existing supervised native close, with identical
tokens/masks. The weak-family subset yields 990 prefix windows across 45 exact Ns
N12..60: 12,078 invocation-target exposures from 10,196 unique source positions,
including 1,882 repeated prior-call positions in second-call prefixes. No such
dataset was generated here. Full episodes remain in the complete corpus, retaining
all final answers; a prefix bridge must never claim complete answer coverage.
It teaches argument serialization and EQ/GO without repeatedly paying SHA's 850
masked trace positions. The normal PR321 window schema can represent these spans;
the private recipe, source receipt and any immutable curriculum transition still
need explicit versioning and verification.

A concrete first weighted bridge cycle could visit each positive VM algorithm
90 times, with 18 divzero visits: existing fact examples get weight 15, sum/fib 90/13,
gcd 1 and divzero 3. These are 378 visits to 128 unique TRAIN examples, not 378 new
programs. Four visits per spelling prefix add 1,768 visits; two per existing
composition prefix add 720, equally split between the two TRAIN DAGs; four per
SHA prefix add 240. Total: 3,106 weighted visits to 990 existing prefix spans,
not new semantic examples. Count-argument weighting can be balanced separately,
with its one-example support disclosed. The full episodes still need regular
replay; prefixes intentionally omit final answers. Preserve the overall skill/replay budget and frozen
language-retention guard; increasing the total skill fraction is not justified
by this audit. A job sampler or explicit visit ledger must implement weighting;
the current sequential per-bucket cursors do not automatically provide arbitrary
family/row weighting. Do not casually append this bridge to the 237-bucket
curriculum or silently rewrite a same-meta4 schedule.

That visit cycle defines sampling weights, not a recommendation for 3,106
optimizer updates. Shorter N changes updates per processed token and the masked
loss normalizer. A bounded full-model pilot must record raw tokens, unmasked
targets, call visits and optimizer updates, preserve counters, and evaluate the
sealed language/tool validation guards before promotion. A fixed raw source
percentage alone does not guarantee preserved gradient balance or language.

The bridge has only 45 exact Ns, so a separate bridge phase fits the existing
shape budget. Alternatively, merging compatible same-N native rows in a new
explicitly audited derivative would add nine native shapes; using N256 plus
exact-short assistant replay would yield a metadata bound near 228 buckets,
leaving actor reserve. That is a packaging proposal, not a generated or admitted
collection. General plaintext remains on its existing ordinary-training path;
it cannot silently enter the frozen shared-chat-renderer mixed profile. Backend,
visit ledger, profile and immutable-curriculum transitions must be resolved before
running this proposal.

If source-only reweighting does not suffice, two later directions are justified,
but neither is implemented or advertised:

- Teach verified native BPE aliases for the **same TRAIN spelling tuples**. The
  spec accepts suitable base word pieces, reducing new-alphabet serialization.
  Every alias needs actual graph/mask parity and semantic leaf canonicalization
  across encodings; raw token-tuple identity alone cannot prevent alias leakage.
- A future typed string/named-program adapter can perform letter/hex conversion
  or fixed VM-template assembly in compiled weights. This avoids asking the LM
  to learn large new alphabets or full assembly from a few examples. Actor owner
  acknowledged the design; its active common profile remains FS64 plus calc.
  Unsupported spell/VM/SHA adapters remain unbound. Generic codec exercises would
  need a feasible sampler/profile and independent split/leaf checks; do not teach
  otherwise-forbidden high IDs as free prose or introduce heldout SHA payloads.

The next useful model diagnostic is teacher-forced token accuracy/loss for
spell letters/EQ and VM template/register/GO positions under gold prefixes,
separate from testing the compiled tool response. That can distinguish exposure
and serialization failures from optimization/readout issues. This audit runs no
such model test and makes no quality-promotion claim.
