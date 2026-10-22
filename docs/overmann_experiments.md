# Overmann's memory in the integer hybrid: gates, fact keys, embeddings and the prediction step

Peter Overmann's "Creating Intelligence" (arXiv:2606.31819; manuscript at creatingintelligence.org, code: the
`creating-intelligence` package, MIT) builds everything on one kernel, the Topological Associative Memory: sparse
binary sets, a write ORs B into the row of every pair of A's elements, a read sums the query's pair rows, keeps the
top-k (kWTA) and drops query elements that do not support the result; it returns **nothing** for an unknown input or
a tie. `triadic/README.md` sections 41-50 and 63 ported and varied that memory; this note asks what it can do for the
integer hybrid itself:

1. **When to trust trimem's in-context memory** (docs/trimem.md): does Overmann's "no answer on a tie" make a better
   gate than trimem's fixed or fitted ones?
2. **Writing facts with sparse keys** (docs/fact_editing.md): can a side memory keyed by sparse codes store facts
   without the collisions and bleed of writing into the FFN cube?
3. **Embeddings as codes**: are the embedding rows Overmann SDRs (meaning as overlap)?
4. **The prediction step as a triadic read**: can the head's argmax be an Overmann-style nearest-neighbour read?

Everything ran in a cloud container (4 x86 cores, no GPU): a small float proxy model trained there, and the real
checkpoints from the Hugging Face repo `loveofdoing/tern-int-hybrid-114m-mix`: `base-v3/step_268556` (the d768
model of docs/trimem.md and edit/) and `next6-slim` step 47616 (the next pretraining at 15 %, docs/next_pretraining.md:
3^11 tokens, two-level head, trit E).

## Summary

| question | answer |
|---|---|
| 1. unique-read gate | **only a small gain**: on d768 it keeps the fixed gate's perfect recall and cuts its book cost by ~18 % (+0.0060 vs +0.0073 nats); most of the memory's answers on text are unique too (83 % at order >= 3 on the proxy) |
| 2. sparse fact keys | **yes, with the right key.** Keys from the hidden state alone collide (every neighbor bleeds, d768 too). Keys that join the recent **tokens' identities** (random SHRs, frequent tokens skipped) with the state recall every fact, transfer to paraphrases and leave unrelated text bit-for-bit unchanged. d768, 200 facts against real-name neighbors (T 20): exact 1.00, paraphrase 0.54, no neighbor or book change; 50 facts against syllable-sharing neighbors: exact 1.00, paraphrase 0.36, bleed 0.08; `edit/`'s published writes at 50 facts: exact 0.18 (grad) or every neighbor changed (ROME) |
| 3. embeddings as SDRs | **no, they are dense codes.** next6's trit E rows are ~68 % nonzero, their support overlaps at chance; the meaning is in the signs (trit dot products: excellent neighbors). Sparse codes of them keep the similarity only when large (rank correlation 0.3 at 24 of 2048 elements, 0.85 at 256) |
| 4. triadic prediction | **as the whole prediction no, as candidate selection yes.** next6: the 128 tokens whose codes overlap the state's most contain the dense pick 96 % of the time; at the two-level head's own budget (729) 99.2 % vs its top group's 78.5 %. But fixed groups built from the trained E rows make the trained head 0.66 nats worse (the within-group choice gets harder): per-query candidates help, a fixed E-based partition does not |
| 2b. deleting facts | **exact with counters.** A counter memory (counts per cell, read as > 0) deletes a fact without touching the others: d768, 50 facts, half deleted: kept 1.00 (OR memory: 0.88); all deleted: the model's log-probs bit-identical to the unedited model's |

## The memory (`examples/tam.tern`, `overmann/tam.py`)

Overmann's hetero-associative TAM on integer tensors: rows only for written pairs (a map from the pair to a row of a
growing int8 table), his retrieve with the threshold T. `overmann/tam.py` is the Python port, checked against his own
backend (`creating_intelligence/memory_python.py`, package 0.1.0a7): 600 / 600 reads identical (clean, noisy, unknown
queries). The tern version equals the Python one read for read, interpreted and compiled (`tests/test_overmann.py`).
`examples/ctxmem.tern` is trimem's in-context n-gram memory in tern (its own codes from tern's PRNG; agreement with the
exact-dict oracle 1.000).

## The models

- **Proxy** (`overmann/lm.py`): a float LM with the hybrid's triadic FFN (d256, 6 layers, F 32, window 512, 5.3M
  parameters), trained 21.4M tokens on 24 Gutenberg novels (GITenberg's git repos; Hugging Face was not reachable at
  first), 3 more held out (Treasure Island, Dorian Gray, Frankenstein); valid loss 4.22. `overmann/books.py`.
- **d768** (`base-v3/step_268556`), run by the tern drivers (`examples/overmann_model.tern`: inference parameters,
  sliding-window log-probs, the FFN input at a layer; short sequences in contexts of their own length) on the same
  held-out novels in its tokenizer: 3.72 nats / token.
- **next6** (`next6-slim`, unpacked by `scripts/slim_ckpt.py`): the run files (qlevels, YaRN, groups) applied as
  `hybrid_int_gen` does.

## 1. A unique-read gate for trimem's memory (`overmann/gate.py`, `examples/overmann_gate.tern`)

trimem mixes its exact n-gram memory into the logits: p = (1 - lam) p_model + lam p_mem. Gates: `fixed0.5` (lam 0.5 at
every answer of order >= 3: "trust any non-empty read"), `unique0.5` / `unique0.9` (only where the read has one
candidate: Overmann's read gives nothing on a tie), `bookfit` / `mixfit` (lam per bucket fitted by least NLL on book
text / book text and recall documents; trimem's). Tasks: passkeys at depths 0.1 / 0.5 / 0.9 and MQAR (16 pairs, 8
asked) in held-out book filler; exact match = every answer token the argmax.

Proxy (passkey n = 12, MQAR n = 32 per length; window 512, sliding past it):

| T | task | model | memory | fixed0.5 | unique0.5 | unique0.9 | bookfit | mixfit |
|---|---|---|---|---|---|---|---|---|
| 384 | passkey | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 | 1.00 |
| 384 | MQAR | 0.00 | 0.91 | 0.91 | 0.84 | 0.84 | 0.72 | 0.88 |
| 1024 | passkey | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.33 | 1.00 |
| 1024 | MQAR | 0.00 | 0.91 | 0.91 | 0.91 | 0.91 | 0.78 | 0.91 |
| 2048 | passkey | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.25 | 1.00 |
| 2048 | MQAR | 0.00 | 0.94 | 0.97 | 0.88 | 0.88 | 0.72 | 0.97 |

Held-out book NLL: model 4.2477, fixed0.5 4.2478, unique0.5 4.2472, bookfit 4.2376, unique0.9 4.2707.

- The prediction failed: at order >= 3, 83 % of the memory's answers on book text are unique already, so "unique only"
  removes few of the answers that cost NLL, and it loses MQAR answers whose context had several continuations.
- The book-fitted gate reproduces trimem's finding (best NLL, recall falls to 0.25-0.50).
- The proxy cannot measure the cost question: it never recalls from context on its own, and trusting the memory costs
  it nothing on books (+0.0001 nats; the d768 model: +0.017 in docs/trimem.md).

**d768** (base-v3; window 1024, sliding past it with stride 512; trimem's settings: gates fitted on 6 book windows,
the NLL on 4 held-out ones; passkey n = 6, MQAR n = 16 per length):

| T | task | model | memory | fixed0.5 | unique0.5 | unique0.9 | bookfit | mixfit |
|---|---|---|---|---|---|---|---|---|
| 512 | passkey | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| 512 | MQAR | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.88 |
| 1024 | passkey | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| 1024 | MQAR | 0.06 | 1.00 | 1.00 | 1.00 | 1.00 | 0.06 | 1.00 |
| 2048 | passkey | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| 2048 | MQAR | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.94 |

Held-out book NLL: model 3.8061; bookfit +0.0021, mixfit +0.0010, fixed0.5 +0.0073, **unique0.5 +0.0060**,
unique0.9 +0.031 (the memory answers at 13 % of the positions).

- The unique gate keeps fixed0.5's perfect recall (identical answer log-probs: passkeys and codes have one
  continuation) and saves only ~18 % of its book cost (+0.0060 vs +0.0073 nats): most of the memory's answers on books
  are unique too.
- bookfit recalls nothing on the real model (trimem: 0-0.33) and is slightly worse than the model on these held-out
  windows (fitted on 6).
- Verdict: Overmann's tie rule is a small improvement, not the fix; telling a fact from a phrase needs content (trimem's
  trained read-in).

## 2. Writing facts with sparse keys (`overmann/facts.py`, `examples/overmann_facts.tern`)

Made-up facts ("The capital of Zorbania is Quellport", "Marta Velik lives in Oranbury"), each with 3 paraphrases;
24 unedited neighbors with the same templates; book windows. Teacher-forced: a query succeeds when every target token
is the argmax. Methods:

- **cube**: edit/'s grad write on the proxy: Adam on one layer's cube only, target cross-entropy + 4 KL to the original
  on preservation prompts (step size tuned to exact 1.00 at 10 facts with the least book drift).
  `scripts/overmann_facts.sh` does the integer version with the tern trainer (`lr_layers=` all but `L.C` at 0, the
  loss on the targets, book replay); not run on d768 here (hours on the CPU).
- **tam (state key)**: Overmann's memory beside the model, which is not changed: at the answer positions the FFN input
  at the layer, FlyHash-coded (centred, sparse random projection, 24 of 2048), written as key -> the next token's
  random code; read at every position, a hit puts 0.9 on its token, an empty read leaves the model's distribution
  exactly as it was. `raw`: without the centring.
- **shr+sdr (identity + state key)**: three blocks as one set (Overmann's block coding): the random SHRs (4 of 2048)
  of the 8 tokens before the position, skipping the 200 most frequent token ids; the current token's SHR in its own
  block (without it the key at one answer token is nearly a subset of the next one's and the read pulls in the next
  value: the paper's subset absorption, p. 67; exact recall fell to 0.7); the state's FlyHash SDR (8 of 1024).
  `nostop`: without skipping frequent tokens.

The made-up neighbors are built from the facts' syllables: 83 % of them share a subword token with an edited subject at
10 facts, 100 % at 200. A control (`--disjoint`) uses real places and people that share no non-frequent token with
the facts (24 at 10 facts, 19 at 50).

**d768**, layer 8, syllable-sharing neighbors:

| facts | method | exact | paraphrase | neighbors same | bleed | book KL |
|---|---|---|---|---|---|---|
| 10 | tam, T 9 (default) | 1.00 | 0.07 | 0.00 | 1.00 | 0 |
| 10 | tam, T 16 | 1.00 | 0.00 | 0.42 | 0.58 | 0 |
| 10 | shr+sdr, T 8 (default) | 1.00 | 0.83 | 0.00 | 1.00 | 0.006 |
| 10 | shr+sdr, T 16 | 1.00 | 0.73 | 0.38 | 0.62 | 0 |
| 10 | shr+sdr, T 20 | 1.00 | 0.60 | 0.92 | 0.08 | 0 |
| 10 | shr+sdr, T 24 | 1.00 | 0.43 | 1.00 | 0.00 | 0 |
| 50 | tam, T 16 | 1.00 | 0.00 | 0.46 | 0.54 | 0 |
| 50 | shr+sdr, T 20 | 1.00 | 0.53 | 0.71 | 0.29 | 0 |
| 50 | shr+sdr, T 24 | 1.00 | 0.36 | 0.92 | 0.08 | 0 |

For reference, docs/fact_editing.md on the SFT checkpoint (another model and fact set: a cross-check, not like for
like), layer 8, grad + kl 4: 10 facts exact 1.00, paraphrase 0.07, neighbors same 0.62, bleed 0.12; 50 facts at once:
grad exact 0.18 (paraphrase 0.01), ROME exact 1.00 with every neighbor changed and the held-out loss +0.12 nats.

**Proxy**, layer 3 (cube = edit/'s write):

| facts | neighbors | method | exact | paraphrase | neighbors same | bleed | book KL |
|---|---|---|---|---|---|---|---|
| 10 | syllable | cube | 1.00 | 0.17 | 0.46 | 0.38 | 0.044 |
| 10 | syllable | shr+sdr T 20 | 1.00 | 0.27 | 0.88 | 0.12 | 0 |
| 10 | syllable | shr+sdr T 24 | 1.00 | 0.13 | 1.00 | 0.00 | 0 |
| 10 | real | cube | 1.00 | 0.17 | 0.58 | 0.42 | 0.044 |
| 10 | real | shr+sdr T 16 | 1.00 | 0.47 | 0.83 | 0.17 | 0 |
| 50 | syllable | cube | 1.00 | 0.13 | 0.21 | 0.67 | 0.089 |
| 50 | syllable | shr+sdr T 24 | 0.98 | 0.17 | 0.88 | 0.12 | 0 |
| 50 | real | cube | 1.00 | 0.13 | 0.32 | 0.58 | 0.089 |
| 50 | real | **shr+sdr T 16** | 1.00 | **0.50** | **1.00** | **0.00** | **0** |
| 50 | real | shr+sdr T 20 | 1.00 | 0.32 | 1.00 | 0.00 | 0 |
| 200 | syllable | cube | 0.31 | 0.01 | 0.21 | 0.79 | 0.128 |
| 200 | syllable | shr+sdr T 8 | 0.99 | 0.55 | 0.00 | 1.00 | 0.041 |

(The 200-fact runs of the proxy's stricter thresholds and of its real-name control were cut by container restarts.)

d768, layer 8, **200 facts**, neighbors with real names that share no tokens with the edited subjects except
frequent ones (`disjoint=1`; 24 prompts; 16 book windows):

| method | exact | paraphrase | neighbor unchanged | bleed | book KL | answers on book text |
|---|---|---|---|---|---|---|
| state key, T default (9) | 0.995 | 0.01 | 0.00 | 1.00 | 0 | 0 |
| state key, T 16 | 0.995 | 0.00 | 0.71 | 0.29 | 0 | 0 |
| shr+sdr, T default (8) | 1.00 | 0.76 | 0.00 | 1.00 | 0.038 | 1.7 % |
| shr+sdr, T 16 | 1.00 | 0.70 | 0.88 | 0.13 | 0 | 0 |
| **shr+sdr, T 20** | **1.00** | **0.54** | **1.00** | **0.00** | **0** | **0** |
| shr+sdr, T 24 | 1.00 | 0.33 | 1.00 | 0.00 | 0 | 0 |
| shr+sdr, no stop list | 1.00 | 0.63 | 0.00 | 1.00 | 0.116 | 5.0 % |

At four times the facts of the 50-fact run the memory still recalls every fact, and at T 20 it changes no neighbor
and no book position while half the paraphrases transfer. The state-only key still bleeds into every neighbor at the
default threshold, and the frequent-token stop list is what keeps the bag key off ordinary text.

The same at 50 facts (real-name neighbors): T 20 exact 1.00, paraphrase 0.53, no neighbor or book change; T 16
paraphrase 0.71, bleed 0.04. Against the **syllable-sharing** neighbors (made-up names built from the same pieces as
the edited ones) 200 facts are harder: shr+sdr T 20 bleeds into 38 % of them, T 24 into 13 % (paraphrase 0.33), the
state-only key into 79-92 %. Shared subword pieces are shared token identities, so the key cannot tell such names
apart; real names that differ in their tokens are separated cleanly.


- **The state at "... is" does not encode the subject**, in the proxy and in d768: with state keys every neighbor bleeds
  at the default threshold, and a stricter threshold loses the paraphrases before it stops the bleed. This is
  docs/fact_editing.md's diagnosis of the cube's collisions, measured directly.
- **Token identity separates the facts.** With the identity + state key, a threshold trades paraphrases for safety;
  against real, distinct names (proxy, 50 facts) T 16 gives half the paraphrases, no neighbor change and no book
  change. Neighbors that share subword pieces with edited names slip through more as facts accumulate (d768, T 24:
  bleed 0.00 at 10 facts, 0.08 at 50).
- **d768 transfers paraphrases much better than the proxy** at the same thresholds (T 24: 0.43 vs 0.13 at 10 facts).
- **The cube write degrades with the number of facts** (proxy: bleed 0.38 -> 0.67 -> 0.79, book KL 0.04 -> 0.09 -> 0.13,
  exact 0.31 at 200); the memory keeps exact recall.
- Book text: wherever the memory does not fire the output is bit-for-bit the model's; at T >= 16 it never fired on
  book text. Without the frequent-token filter it fires on 4-6 % of book positions.
- What the side memory cannot do: it only sets the next token where a key matches; later layers never see the fact
  (no reverse question, no use in reasoning). Reading it into the residual stream is the next step.

### Exact undo: deleting facts again (`undo=T`)

Overmann's memory is binary (OR writes), so a fact cannot be taken back: clearing its bits also clears the bits other
facts set in the same rows. `tam.new_counter_tam` keeps a count per cell instead (int8, saturating; a read sees a
cell as set when its count is > 0, so it reads exactly as the OR memory), and `tam.delete` takes one write back. On
the memory alone (`tests/test_overmann.py`): writing m associations and deleting K leaves exactly the memory of the
other m - K, read for read and bit for bit; deleting all of them leaves an empty memory.

On d768 (layer 8, shr+sdr keys, T 24, 50 facts; every fact recalled exactly before), deleting the odd-numbered 25:

| memory | deleted facts recalled | kept facts recalled | after deleting the rest |
|---|---|---|---|
| OR, delete = clear the fact's bits | 0.00 | 0.88 | empty |
| counter, delete = decrement | 0.00 | **1.00** | empty; book log-probs bit-identical to the unedited model (max difference 0.0) |

So the edit is exactly reversible: a fact is written, read, revised or removed without retraining, and the model with
every edit removed is the model that was shipped, to the bit. This is what the integer-exact forward buys here: "no
change" is a checkable equality, not a small KL.

## 3. Embeddings as codes (`overmann/emb_sdr.py`, `overmann/trit_e.py`)

**Proxy**: FlyHash SDRs (24 of 2048) of the embedding rows: related words share ~8x the bits of random pairs (2.9 vs
0.38), unreliably (father / mother 10, ship / boat 1).

**next6's trit E**, read directly (no hashing; common tokens = ids 256-20000):

- Rows are dense: 68 % nonzero (10-90 %: 60-76 %). Their supports overlap at chance (random pairs 360 shared nonzero
  positions, 358 expected; related pairs at chance too).
- The meaning is in the signs: related pairs' trit dot products are 1.3-3.3 sd above random pairs (red / green 3.3,
  father / mother 3.1, gold / silver 3.0, king / queen 2.6), unrelated -1.1 to 0; the trit dot ranks pairs as the
  scaled cosine does (Spearman 0.999). Neighbors by trit dot: ship -> vessel, ships, sail, boat, fleet, port, captain;
  king -> queen, prince, royal, knight; said -> says, told, asked, cried, replied.
- So trit E is a dense bipolar hyperdimensional code (the VSA family of Kanerva and Gayler), not Overmann's sparse SDR.
  Sparse codes of it, rank correlation with the trit dot / top-10 neighbor agreement: FlyHash 24 of 2048 0.13 / 0.04;
  signed top-k (a random +-1 projection, the k largest with signs, as sets over 2N so Overmann's binary memory stores
  them) 0.30 / 0.03 at k 24, 0.58 / 0.08 at 64, 0.73 / 0.17 at 128, 0.84 / 0.29 at 256, 0.91 / 0.38 at 512.
- Consequence for keys: identity as sparse SHRs (exact matching, Overmann's memory), meaning as dense trit dot products
  (a soft check), rather than meaning folded into the sparse set match.

## 4. The prediction step as a triadic read (`examples/triadic_head.tern`, `examples/triadic_head2.tern`)

The head's argmax over E h replaced by the token whose signed sparse code (as above, N 2048-4096) overlaps h's most:
Overmann's exact nearest-neighbor read (p. 68). Held-out novels, 2048 positions.

**base-v3** (flat head, 32k tokens; dense next-token accuracy 0.31):

| k | triadic top-1 = dense | triadic accuracy | top-32 rescored = dense | top-128 rescored = dense |
|---|---|---|---|---|
| 128 | 0.10 | 0.05 | 0.52 | 0.69 |
| 256 | 0.19 | 0.11 | 0.72 | 0.87 |
| 512 | 0.27 | 0.15 | 0.88 | **0.97** |

**next6** (two-level head, 177k tokens, trit E; k 512, N 2048; dense accuracy 0.23): the dense pick (certified
two-level argmax) among the triadic top-M vs among the head's own top-G groups (729 tokens each):

| candidates | triadic top-M | two-level top groups |
|---|---|---|
| 8 | 0.67 | |
| 32 | 0.88 | |
| 128 | 0.96 | |
| 729 | **0.992** | **0.785** (1 group) |
| 1458 | | 0.933 (2 groups) |
| 2916 | 0.999 | 0.991 (4 groups) |

Rescoring the candidates with the two-level log-probability recovers the dense pick whenever it is among them.

- As the whole prediction, set overlap cannot resolve the close race at the top (agreement <= 0.27).
- As candidate selection it is better than the trained group head at every budget compared, with no training.
- Cost: the overlaps here are computed against every token's code, which costs more than the dense head. An inverted
  index at k 512 is still ~11M additions per token (lists of ~22k tokens per element) against the two-level head's
  ~1000 dot products; Overmann's pair memory is cheap only at k ~ 24, where the codes lose too much. The geometry
  supports excellent candidates; a cheap retrieval structure is the open part.

**Groups from the trained E rows** (`overmann/group_maps.py`; superseded by the trained comparison below): the same balanced k-means as the current map
(`phase0/next_groups.py`, which clustered the old model's context vectors before training) on next6's scaled E rows;
both maps scored the same way with nothing trained (h . the mean of a group's E rows). The dense pick in the top G
groups:

| map | scorer | G 1 | G 2 | G 4 | G 8 |
|---|---|---|---|---|---|
| current | trained `grp` (reference) | 0.785 | 0.933 | 0.991 | 0.998 |
| current | mean of members' E rows | 0.236 | 0.331 | 0.382 | 0.417 |
| from E | mean of members' E rows | **0.715** | 0.840 | 0.904 | 0.932 |

The two maps share little (7 % of the token pairs in one current group share an E-map group; chance 0.4 %).

**Decided: the E map loses** (docs/next_pretraining.md, "The map: the current one vs one from next6's E rows";
`scripts/research/groupmap.py`). This table counts only the group term. With the scorer trained the same way for every
map and the within-group term measured exactly, the E map's head is **+0.66 ± 0.01 nats / token worse** than the
current map's: the within-group choice costs +0.50 (similar tokens now share a group, and next6's E rows were only ever
contrasted with their current group's 728 members) and, once trained, the group term is worse too (+0.16). A map only
moves loss between the two terms: with p(group) the sum of the flat probabilities every map gives the flat loss. What
stays open is a model trained on an E-based map from the start.

## Caveats

- One seed everywhere; 24 neighbors (19 for the real-name control at 50 facts); the proxy is 5M parameters on novels.
- The d768 numbers use held-out novels that the mix's Gutenberg share may contain (filler and relative comparisons).
- The cube write was run on the proxy only; the d768 comparison is with edit/'s published numbers on another
  checkpoint and fact set.
- next6 is a 15 % snapshot of a run in progress.

## Reproduce

```sh
# data (24 + 3 novels) and the proxy
for r in $(python -c "from overmann.books import BOOKS; print(' '.join(BOOKS))"); do git clone --depth 1 https://github.com/GITenberg/$r books/$r; done
uv run python -m overmann.books books
uv run --with torch python -m overmann.lm train runs/overmann/lm --minutes 75
uv run --with torch python -m overmann.gate runs/overmann/lm
uv run --with torch python -m overmann.facts runs/overmann/lm [--disjoint]
uv run --with torch python -m overmann.emb_sdr runs/overmann/lm
# the integer models (tern; TERN_PATH=examples to compile)
TERN_PATH=examples uv run python -m tern.compiler examples/overmann_gate.tern -o build/overmann_gate   # likewise the others
./build/overmann_gate CK DATA lengths=512,1024,2048 seeds=2 K=16 Q=8 fit=6 nll=4 T0=1024 stride=512
./build/overmann_facts eval CK DATA OUT n=10 layer=8          # scripts/overmann_facts.sh adds the trainer's cube write
./build/overmann_facts eval CK DATA OUT n=50 layer=8 disjoint=1 undo=24 only=undo
./build/triadic_head CK DATA windows=8 T=256 N=4096 ks=512 M=128
./build/triadic_head2 CK DATA windows=8 T=256 Ms=8,32,128,729,2916 [dump=DIR]
uv run python -m overmann.trit_e CK
uv run python -m overmann.group_maps CK DIR
```

DATA holds `valid.npy` (int64 tokens of held-out text in the model's tokenizer) and `tokenizer.json`.
