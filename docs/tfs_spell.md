# The speller: exact letter counting and spelling in the weights

A token-level model does not see letters: "strawberry" is one token (or two), and how many r's it has is a fact it
must have memorised, per token. The speller is a [compiled tool](tfs_tools.md) that knows every token's letters
exactly: a table from each base token id to its characters, built from the tokenizer, sits in the tool net's token
embedding, and a circuit of exact ternary-weight layers counts, indexes and spells over the word's tokens. After a call
it forces the answer token by token; everywhere else it is exactly silent, so the merged model's logits are the base
model's.

| file | what |
|---|---|
| `examples/wire/spell_net.tern` | the circuit (on `toolnet.tern`), its silence theorems |
| `tfs/spell.py` | the spec, the token layout, the letter table from any `tokenizer.json`, the net's token embedding, random sessions |
| `tfs/tools.py` `SpellTool` | the tool beside the others (`tfs.merge --tools spell`) |
| `tfs/spell_sft.py` | SFT data and the evaluation for speller calls (`data`, `score`) |
| `tests/test_tfs_spell.py` | the tests |

```sh
uv run python -m tern examples/wire/spell_net.tern 395 440 8 10 own own OUT   # theorems, stats, export (LO V M K LETTERS DIGITS)
uv run pytest -q tests/test_tfs_spell.py                                     # the net vs the spec, the table, the merge
uv run python -m tfs.merge RUN/step_N RUN-s/step_N --tools spell --check 4   # add it to a (filesystem-merged) step
uv run python -m tfs.spell_sft data RUN-s/step_N --tokenizer RUN-s/tokenizer.json --out DIR --sessions 12000
uv run python -m tfs.spell_sft score RUN-s-sft/step_M --n 200 [--no-tools]
```

## The calls

```text
<|spell|> WORD <|spell_eq|>                       ->  its letters, first to last, <|spell_done|>
<|spell_rev|> WORD <|spell_eq|>                   ->  last to first, <|spell_done|>
<|spell_len|> WORD <|spell_eq|>                   ->  the number of letters (decimal digits), <|spell_done|>
<|spell_count|> X <|spell_in|> WORD <|spell_eq|>  ->  how many letters X the word has, <|spell_done|>
<|spell_at|> D [D] <|spell_in|> WORD <|spell_eq|> ->  the D-th letter (1-based), <|spell_done|>
                                                  ->  <|spell_err|>   anything else
```

"How many r's in strawberry" is `<|spell_count|> r <|spell_in|> straw berry <|spell_eq|>` -> `3 <|spell_done|>`; "the
3rd letter of strawberry" is `<|spell_at|> 3 <|spell_in|> straw berry <|spell_eq|>` -> `r <|spell_done|>`. The word
always comes last, just before `<|spell_eq|>`, so the circuit finds its tokens at fixed offsets back from the eq.

- WORD is 1..M tokens (M = 8) whose texts are 1..K letters each (K: the longest such token of the tokenizer, at most
  16), after the word-boundary marks are stripped (a leading space, byte-level BPE's `Ġ`, SentencePiece's `▁`,
  WordPiece's `##`). Letters are a..z, case-folded. A token holding anything else (a digit, an apostrophe, a
  non-ASCII letter, a special token) makes the call an error. The tool's own letters `<|spell_a|>` .. `<|spell_z|>`
  are word tokens too, so a word can also be spelled out.
- X is one single-letter token (a base token such as "a", or the tool's own); D is one or two digit tokens.
- The answer's letters are the base vocabulary's single-letter tokens where it has them and the tool's own otherwise
  (the toy tokenizer has "a" and "i"; a BPE tokenizer has all 26), its digits the base "0".."9" if all ten exist.

The block is 45 tokens: the five calls, `<|spell_in|>`, `<|spell_eq|>`, 26 letters and 10 digits are written by the
model; `<|spell_done|>` and `<|spell_err|>` are reserved (only forced). The spec (`tfs/spell.py`) is positional like the
calculator's: at position p, if the latest speller marker (a call, in, eq, done, err) is `<|spell_eq|>` at e, the tool
forces resp(e)[p - e] while p - e < len(resp(e)).

### The table

`tfs/spell.py` `token_texts` reads a `tokenizer.json` (WordLevel, WordPiece, BPE including byte-level, Unigram),
`letters_of` turns a text into letter codes 1..26 or nothing, and `features` writes them into the net's token
embedding: per token, WORD (it is a word token), TL (its letter count), L0 .. L{K-1} (its letters, 0 past the end), LET
(the letter of a single-letter token), and the marker / digit flags. The merge (`tfs.merge --tools spell`) builds the
table from the source run's tokenizer and saves it beside the net (`STEP/spell/spell.json`). The circuit depends only
on M and K: the same net carries to a real checkpoint, with the real tokenizer's table (the test builds one for a
byte-level BPE tokenizer and spells "strawberry" across its tokens).

### The circuit

1,823 wires, 1,371 ReGLU operations, 5,343 nonzero trits and 24 attention heads for the toy (M = 8, K = 10, V = 440),
28 levels. All heads are hard reads of the kinds in docs/tfs.md:

1. the latest marker (is it `<|spell_eq|>`: answer mode), the latest call (its kind and position), the latest
   `<|spell_in|>` (its position, and the position table of its two left neighbours), the latest eq / done / err; M
   word slots, abs heads on the positions just before this one (slot i is the token i + 1 back, read with its TL and
   letters);
2. the latest eq / done / err before this position (none may sit between the call and its eq); the call's argument,
   abs heads on the two tokens before `<|spell_in|>` (the letter X, or the index digits);
3. at the eq: the word's start (the call, or `<|spell_in|>` for count / at), its length m in tokens, every slot a word
   token; per slot TLm_i = TL_i masked past the word and the suffix sums P_i, so slot i holds the word's letters P_i ..
   P_i + TLm_i − 1 counted from its end, and n = P_M letters in all; the count of X, M · K comparisons [L_ik = X] in
   range; the index D; validity per kind; the number answered (n or the count), its decimal digits and their number;
   the answer's length;
4. the latest `<|spell_eq|>` carries all that, and its position table of offsets −1 .. −M, to the answer positions;
5. there the word's slots are read again (abs heads at eq − 1 − i), and the letter at reverse position s (spell: n − 1
   − o at offset o, rev: o, at: n − D) is Σ_i Σ_k L_ik · [P_i + TLm_i − 1 − s = k] · [slot i in the word]: one ReGLU
   per (i, k) with the letter as its left side and the AND as its gate;
6. four case bits, `c_err`, `c_let`, `c_dig`, `c_done`, each an AND over 0/1 bits that includes answer mode; the output
   code is Σ case · code(token).

So the letters are never carried through attention as a whole word: the eq carries only per-slot counts, and each
answer position re-reads the one token its letter is in.

**Silence.** `spell_net.tern` proves `and_off`, `eq_bit`, `and_eq_off` and `not_fired` when the file loads (as
`calc_net.tern`): every case bit has answer mode among its inputs, and the letter and digit outputs are relu(case + [x
= v] − 1), so at every position whose latest speller marker is not `<|spell_eq|>` the output code and the fire bit are
exactly 0.

### Checked against the spec

- `test_spec_examples`: count r in strawberry (one token, and `straw` `berry`: 3), mississippi (s: 4, and i given as
  the base token "i": 4), a in rhythm (0), spell Paris (paris), rev straw berry (yrrebwarts), the length of an 8-token
  word (81), the 3rd / 10th / 11th (err) / 0th (err) letter, a word in the tool's own letters, a word with an
  apostrophe (err), X a whole word (err).
- `test_malformed`: 16 malformed calls (no word, `<|spell_in|>` on a spell, count without in, two letters, three index
  digits, a letter in the index, 9 tokens, a non-word token, a closed call, stray markers), and an answer the
  transcript does not follow.
- `test_sessions`: 12 random sessions, a fifth of their calls malformed; `test_every_word`: every word token with every
  kind, every index, three letters each; `test_base_answer_tokens`: digits and letters as base tokens; every position
  forced to the spec's token or exactly silent, and every head read exact.
- `test_token_texts`: the table from a byte-level BPE tokenizer trained in the test, a WordLevel one with `##`.
- `test_merged`: the speller added to a filesystem-merged step (the filesystem's ids unchanged): the old tokens'
  logits bit for bit, the base logits wherever no tool fires, the composite spec's token elsewhere, and a speller call
  stored in a file quoted when read back (both nets fire at the copied eq; the filesystem has priority).
- `test_decoder`: the incremental decoder equals the teacher-forced forward.
- A larger fuzz (not in the tests: 140 s), the net merged into the toy model with the toy's own table (113 word
  tokens, K = 10): 4,000 random sessions over all 256 base ids (a fifth of the calls malformed) plus every word token
  with every kind, every index (and one past the end) and all 26 letters: 45,788 calls, 199,249 forced and 334,952
  silent positions, all the spec's, every head read exact.
- The compiled program (compiler.py on x86-64) exports files byte-identical to the interpreter's, and to the ones the
  merge wrote.

## A toy run: teaching the model to call it

`tfs/spell_sft.py` writes SFT data like `tfs/calc_sft.py`'s: sessions of 1..4 turns, 80% of them a speller question
about a word of 1..3 of the toy's word tokens (count twice as often as each other kind, 30% of the counted letters
not in the word, 15% of the indices out of range), the rest small talk. The reply is the call, the forced answer
(mask 0) and a restatement copied out of it:

```text
<|user|> what is <|spell_count|> <|spell_r|> <|spell_in|> rose river ? <|end|>
<|assistant|> <|spell_count|> <|spell_r|> <|spell_in|> rose river <|spell_eq|> [<|spell_3|> <|spell_done|>] is <|spell_3|> . <|end|>
```

The run starts from the toy filesystem model (`build/tfs_toy3/tuned/step_01465`, d128 L4, the 139-token filesystem),
adds the speller (`tfs.merge --tools spell`: V 395 -> 440, the filesystem's ids unchanged, the old tokens' logits bit
for bit on 4 windows) and fine-tunes with `sources=` 75% speller data, 25% the filesystem's own SFT data. On 2
contended CPU cores (TERN_THREADS=2): 900k tokens (13 min, masked val loss 0.33), then 900k more from there (32 min,
val 0.11). Before the fine-tune the merged model answers a speller question with a filesystem read: call 0%.

```sh
uv run python -m tfs.merge build/tfs_toy3/tuned/step_01465 build/tfs_spell/merged/step_01465 --tools spell --check 4
uv run python -m tfs.spell_sft data build/tfs_spell/merged/step_01465 --tokenizer build/tfs_spell/merged/tokenizer.json \
    --out build/tfs_spell/sft_data --sessions 12000 --valid 300
uv run python -m tfs.sft --tokenizer build/tfs_spell/merged/tokenizer.json --out build/tfs_spell/fs_data --sessions 12000
TERN_THREADS=2 TERN_DEVICE=cpu build/bin/hybrid_int_train train build/tfs_spell/tuned eval_tokens=8192 \
    sources=build/tfs_spell/sft_data:0.75,build/tfs_spell/fs_data:0.25 data=build/tfs_spell/sft_data \
    from=build/tfs_spell/merged/step_01465 tokens=900000          # then into tuned2 from=tuned/step_00220
# copy tokenizer.json into the run, tools.json and spell/, tfs/ into the step (tfs.tools.copy_tools)
uv run python -m tfs.spell_sft score build/tfs_spell/tuned2/step_00220 --n 200 [--no-tools]
uv run python -m tfs.spell_sft demo build/tfs_spell/tuned2/step_00220 "count:rose river:r" spell:filesystem at:planet:3
```

On 200 held-out sessions (398 turns, 340 speller questions):

| | with the net | the same model alone (`--no-tools`) | a model trained to answer directly (900k tokens) |
|---|---|---|---|
| call right | 98.8% (336 / 340) | 98.2% | n/a (no call) |
| answer right | **90.6%** (308 / 340) | 0% | 24.1% (82 / 340) |
| count | 100% (123 / 123) | 0% | 56.1% (the answer is 1 in 55% of count questions) |
| length | 100% (52 / 52) | 0% | 17.3% |
| the D-th letter | 95.5% (42 / 44) | 0% | 4.5% |
| spell | 69.6% (32 / 46) | 0% | 2.2% |
| reverse | 78.7% (59 / 75) | 0% | 1.3% |
| whole reply right | 91.7% | 14.6% (the small-talk turns) | 35.2% |
| forced tokens = the spec's | 100% (1,680) | n/a | n/a |
| positions where no tool fires, logits = the base's (masks B · nb below on reserved tokens) | 100% (8,378) | n/a | n/a |

The filesystem still works in the same model (`tfs.evaluate`, 60 held-out sessions, 216 turns): call 100%, reply
99.1%, recall 100% (97 / 97), forced 100% (672), state decoded from the net 60 / 60.

The speller is never wrong (every forced token is the spec's). The answer errors are all the model's restatement:
spelled and reversed words of up to 30 letters miscopied out of the forced tokens (a short run). Counts, lengths and
indices, whose restatement is one or two tokens, are right every time but two. Alone, the same model makes the same
calls and then repeats `<|spell_eq|>`: it never learned the answers, since the net always wrote them. The fairer
baseline is the third column, a model fine-tuned from the same merged step for 900k tokens on the same questions with
the answers as its own trained targets (`spell_sft data --direct`, the filesystem data mixed in the same way; val
loss 0.92 against the tool model's 0.33 at the same budget): it guesses the majority count and almost never spells a
word. The demo (`spell_sft demo`) prints both side by side:

```text
     question: <|user|> what is <|spell_count|> <|spell_r|> <|spell_in|> rose river ? <|end|> <|assistant|>
 with the net: <|spell_count|> <|spell_r|> <|spell_in|> rose river <|spell_eq|> <|spell_3|> <|spell_done|> is <|spell_3|> . <|end|>
  model alone: <|spell_count|> <|spell_r|> <|spell_in|> rose river <|spell_eq|> <|spell_eq|> <|spell_eq|> ... night night ! <|end|>
```

## Limits

- Letters are a..z, case-folded: spelling "Paris" answers p a r i s; accents, digits and punctuation inside a word are
  errors, not characters. A wider alphabet is more letter tokens and more values per `[L = v]` test, nothing else.
- A word is at most M = 8 tokens and a token at most K = 16 letters (longer tokens are not word tokens); counts and
  lengths have at most three digits (M · K <= 999). The cost is M · K ReGLUs for the count and 5 M K for the letter
  selection, so M = 8, K = 16 is about 2,000 operations.
- The toy tokenizer has no "spell" or "letter", so the toy's questions name the call token itself; with a real
  tokenizer the model would learn to map "how many r's are in strawberry?" to the call (not done here: no trained
  real checkpoint in this container).
