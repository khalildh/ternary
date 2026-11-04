# Exact list operations in the weights: sort, distinct, reverse, min / max, k-th largest, count

A compiled tool ([tfs_tools.md](tfs_tools.md)) beside the integer hybrid that answers list questions about numbers in
the context, exactly, one forced token per step. The construction is the RASP one: "the smallest item greater than the
last one written" is **one hard-attention lookup with the right score**, so a sorted list comes out as the model writes
it, each step reading the token it just wrote.

| part | file |
|---|---|
| the circuit (on `toolnet.tern`), its silence theorems, the score constants checked against 2^42 | `examples/wire/sort_net.tern` |
| the spec: the token layout, the token-driven answer rule, the net's token embedding, random sessions | `tfs/sort.py` |
| the tool beside the others (`SortTool`, `merge --tools sort`) | `tfs/tools.py` |
| SFT data and the evaluation | `tfs/sort_sft.py` |
| tests | `tests/test_tfs_sort.py` |

```sh
uv run python -m tern examples/wire/sort_net.tern 395 418 own build/sort/net        # theorems, stats, export (LO V DIGITS DIR)
uv run pytest -q tests/test_tfs_sort.py                                              # the net vs the spec, merged exactly
uv run python -m tfs.merge RUN-fs/step_N RUN-fss/step_N --tools sort --check 3        # add it to a (filesystem) step
uv run python -m tfs.sort_sft data --tokenizer RUN-fss/tokenizer.json --out DIR --sessions 12000 [--add-words]
uv run python -m tfs.sort_sft score RUN-fss-sft/step_M --n 200 [--no-tools]
```

## The protocol

The block is S = 23 tokens:

| ids | tokens | who writes them |
|---|---|---|
| LO + 0..7 | `<\|sort\|>` `<\|sort_desc\|>` `<\|sort_uniq\|>` `<\|sort_rev\|>` `<\|sort_min\|>` `<\|sort_max\|>` `<\|sort_kth\|>` `<\|sort_count\|>` | the model (the calls) |
| LO + 8..10 | `<\|sort_sep\|>` `<\|sort_arg\|>` `<\|sort_go\|>` | the model; the separator is also forced in answers |
| LO + 11..20 | `<\|sort_0\|>` .. `<\|sort_9\|>` | the model; also forced in answers |
| LO + 21..22 | `<\|sort_done\|>` `<\|sort_err\|>` | reserved: only forced |

```text
<|sort|> 31 <|sort_sep|> 7 <|sort_sep|> 31 <|sort_go|>   ->  7 <|sort_sep|> 31 <|sort_sep|> 31 <|sort_done|>
<|sort_desc|> ITEMS <|sort_go|>                         ->  the items descending
<|sort_uniq|> ITEMS <|sort_go|>                         ->  the distinct items ascending (sort -u)
<|sort_rev|> ITEMS <|sort_go|>                          ->  the items in reverse order
<|sort_min|> / <|sort_max|> ITEMS <|sort_go|>           ->  one item
<|sort_kth|> ITEMS <|sort_arg|> K <|sort_go|>           ->  the K-th largest, counting repeats (K = 1: the max)
<|sort_count|> ITEMS <|sort_arg|> X <|sort_go|>         ->  how many items equal X
anything malformed                                      ->  <|sort_err|>
```

Numbers are written digit by digit (each digit a token, `31` is two tokens). ITEMS is 1..32 numbers of 1..3 digits
(0..999; leading zeros are allowed, `007` is 7) with `<|sort_sep|>` between. Malformed means: no call before
`<|sort_go|>`, anything but digits, separators and one `<|sort_arg|>` between the call and `<|sort_go|>`, an empty or
4-digit item, more than 32 items, an argument on the wrong op or missing, or K outside 1..n. The digits can instead be
ten base-vocabulary tokens (a real tokenizer's "0" .. "9": `Layout(lo, digits=...)`, `SortTool(digits=)`); items then
take either set and answers are written in the base digits.

## The answer is token-driven

The net does not compute the answer at `<|sort_go|>` and spell it out (that is the calculator's way). Each next item is
chosen from the list *and from what has been written so far*, the RASP way. The latest **choice point** c is
`<|sort_go|>` or a separator written after a number in the answer. At c:

- t is the number just before c (at `<|sort_go|>`: −1 ascending, 1024 descending, the argument for count);
- m is the number of separators in the answer up to c (items written), e how many of them follow t, n the list's
  length, ct the number of items equal to t;
- sort / desc: x = t while e < ct (a repeat), else the smallest item above t (the largest below); another item
  follows iff m + 1 < n;
- uniq: x = the smallest item above t; another follows iff some item is above x;
- rev: x = item n − m; another follows iff n − m ≥ 2;
- min, max, kth, count: x at `<|sort_go|>` only, nothing follows.

Then x's digits are forced at offsets 0 .. L − 1 from c, as long as the digits written since c are x's first ones,
and at offset L `<|sort_sep|>` if another item follows, else `<|sort_done|>`. A transcript that follows the forced
tokens gets the whole answer. One that writes something else (another digit, an extra separator) gets the same rule
applied to what it wrote: the spec (`tfs/sort.py` `Spec`) is this rule, and the net matches it on such transcripts too.

## The circuit

4,725 wires, 4,369 ReGLU operations (13,872 nonzero trits) and 35 heads for V = 418; 181 levels, most of them the
k-th largest's sequential search. The heads, in order of depth:

1. **latest** heads (`toolnet.latest`): the latest marker (is it `<|sort_go|>`: answer mode; is it a call: the list
   region), the latest call (its kind, position and the base-32 digits of its position, +1), the latest
   `<|sort_arg|>`, the latest token that may not stand inside a list; **abs** heads on the 4 positions before this one
   (digit flag and value): the number just before each position (1..3 digits, a 4th means too long) and the run of
   digits ending at it;
2. the previous position's latest stray token (the list is clean iff it is the call itself); the latest bad item end;
3. **count heads** at every position: the items of the current call so far (at an item end: its index, 1-based; at
   `<|sort_go|>` and in the answer: n), the arguments, the answer's separators (m), and, for the query value t, the
   answer's numbers equal to t (e) and the list's (ct);
4. **lookups**: the next item above t, the next below, item n − m, and for uniq the next above x;
5. the k-th largest: 11 count heads, a binary search on the base-32 digit h of the answer (#{h' ≥ H} ≥ K, 5 steps),
   then on l within h = H (5 steps);
6. the call's validity, carried from its `<|sort_go|>` into the answer; the **choice** head carries x, its decimal
   digits and length, its prefixes, "another follows" and the error bit from the latest choice point to every answer
   position;
7. four case bits (`c_err`, `c_dig`, `c_sep`, `c_done`), each an AND that includes answer mode; the digit at offset o
   is x's digit L − 1 − o, selected by a one-hot; the output code is Σ case · code(token).

**The lookup.** An item is a separator (or the argument marker, or `<|sort_go|>`) after a number in the list region of
the current call; its key holds v (the number before it), v = 32 h + l, its index idx and thermometers [h > u],
[l > u] (u = −1..31). The query holds one-hots of t_h, t_l. "The smallest item above t" is two heads, each a sum of
coordinates of the integer softmax's dot product:

    a:  λ·(member) + M·[item] + A·[h = t_h] + A·[l > t_l] − 2^21 (34 l + idx)      t's 32-block, above t
    b:  λ·(member) + M·[item] + A·[h > t_h]               − 2^21 (34 v + idx)      a later block

and x is a's winner if it passes the read-back check (its h is t_h and its l > t_l), else b's if its h > t_h. [h = t_h]
is Σ_u [t_h = u]([h > u − 1] − [h > u]) and [h > t_h] is Σ_u [t_h = u][h > u]: thermometer keys times one-hot queries,
68 coordinates instead of 1000 for a one-hot over the values. The order term makes the winner unique: two items never
tie, because idx differs (a tie would split the softmax and the read would not be exact). "The largest item below t"
is the same with the inequalities and the sign of the value term flipped; item n − m is a one-hot match on idx.

**Membership** is the part the score bounds shape. A lookup must ignore items of earlier calls, which sit earlier in
the context. A recency term (2^21 per position, as `latest` uses) would grow with the context and, scaled above the
tiers, pass 2^42. Instead each key carries the base-32 digits of its call's position (from the latest-call head), and
the score has λ · (number of digits that match the query's call, minus 3): 0 for members, at most −λ for anyone else,
whatever the context's length.

**Count heads.** The count of a set (n, m, e, ct, the k-th search's counts) is a head whose matching keys all get
exactly the same score, BOS that score too, and every other key at least 2^21 less. The integer softmax then gives
each of the n + 1 an equal weight and BOS's weight is round(2^15 / (n + 1)) (`isoftmax` with equal maxima); the head
reads 2^20 off BOS, so it outputs ≈ 2^20 / (n + 1), and ReGLU thresholds halfway between consecutive values decode n
(0 .. 33, the gaps are ≥ 250 units against a rounding error of 16). This is not a hard read (no key has weight 2^15),
so the runner's `exact` flag is off for these heads; that each decodes the true count is checked by the outputs.
Repeats need counts: the digits written do not say *which* of two equal items was written, but "written e times,
present ct times" decides whether to write it again.

**The bounds.** Every score stays below 2^42 (`iscores` multiplies by 2^21 in int64). The worst is the "a later block"
head: order term ≤ 2^36.05 (v ≤ 999, idx ≤ 33), tier A = 2^36.05, M = 2^37.6, λ = 2^38.6, max |score| 2^40.6. The
count heads stay below 2^27. `sort_net.tern` computes the constants from the order bound and asserts the bound when it
builds.

**Silence.** As the calculator's: `and_off`, `eq_bit`, `and_eq_off`, `not_fired` are proved when the file loads. Every
case bit is an AND that has answer mode (the latest marker is `<|sort_go|>`) among its inputs, so wherever the latest
marker is not `<|sort_go|>` (before any call, inside a list, after `<|sort_done|>` / `<|sort_err|>`, in the model's
restatement) the code and the fire bit are exactly 0. Positions in an answer where nothing is forced (after an
off-script token) are silent by the case logic, checked by the tests.

## Checked against the spec

- `tests/test_tfs_sort.py`: 17 edge cases (repeats, 0 and 999, a 32-item reversed list, kth at both ends, a count of
  32, values on both sides of a 32-block boundary), 15 malformed calls, 6 random sessions with lists of up to 32 items
  (a fifth malformed), off-script transcripts (none of the answer followed, or now and then another digit, a separator
  or a word in its place), base-vocabulary digits, the incremental decoder against the teacher-forced forward. At every
  position the net forces the spec's token or is exactly silent, and wherever it writes an answer every hard read
  (all heads but the count heads) is exact.
- Merged beside the filesystem (`test_merged_silent_and_forced`): the old tokens' logits bit for bit; where no tool
  fires, the base's logits on every token a model writes and B · nb lower on the reserved ones; where one fires, the
  composite spec's token is the argmax by more than B, including a list call stored in a file and read back (the
  filesystem's copy wins).
- A larger fuzz run (not in the tests, 6 minutes): 150 sessions, 550 calls (453 valid: 50 sort, 56 desc, 42 uniq, 63
  rev, 67 min, 66 max, 46 kth, 63 count; 97 malformed), lists of up to 32 items; a third of the sessions off script
  (5% of the answer tokens replaced by another digit, 3% by a separator, 1% by a word). 50,194 positions: 10,685
  forced (97 of them `<|sort_err|>`), 39,412 silent, every one the spec's, and no inexact hard read where an answer is
  written.
- The compiled program (`tern.compiler --run` on x86-64) exports files byte-identical to the interpreter's.

## A toy run: teaching the model to call it

`tfs/sort_sft.py` writes SFT data like `tfs/calc_sft.py`: sessions of 1..3 turns, 80% of them a list question on
2..6 numbers (40% one digit, 40% two, 20% three; a quarter of the items repeat an earlier one), the rest small talk.
The ops are weighted sort 3, desc / uniq / rev / kth / count 2, min / max 1; 7% of the kth questions ask past the end
(the answer is `<|sort_err|>`, the reply "i do not know ."). The reply is the call, the forced answer (mask 0), and a
restatement copied out of the context:

```text
<|user|> sort 3 1 <|sort_sep|> 7 <|sort_sep|> 3 1 . <|end|>
<|assistant|> <|sort|> 3 1 <|sort_sep|> 7 <|sort_sep|> 3 1 <|sort_go|> [7 <|sort_sep|> 3 1 <|sort_sep|> 3 1 <|sort_done|>]
    the list is 7 <|sort_sep|> 3 1 <|sort_sep|> 3 1 . <|end|>
```

The prompts are `sort L .`, `sort L down .`, `unique L .`, `reverse L .`, `smallest of L ?`, `largest of L ?`,
`K th largest of L ?`, `how many X in L ?`. The toy word-level tokenizer has no digits and lacks some of these words:
the numbers are the tool's digit tokens, and `--add-words` renames 11 unused word ids of the run's tokenizer to the
missing words (untrained rows, as tfs/sft.py did for "forget").

The run starts from the toy filesystem model at the current 139-token layout (`build/tfs_toy3/tuned/step_01465`, d128
L4, V 395), adds the list tool (`tfs.merge --tools sort`: V 395 -> 418, the filesystem's ids unchanged, the old tokens'
logits bit for bit on 3 windows) and fine-tunes with `sources=` 75% list data, 25% the filesystem's SFT data:

```sh
uv run python -m tfs.merge build/tfs_toy3/tuned/step_01465 build/sort/merged/step_01465 --tools sort --check 3
uv run python -m tfs.sort_sft data --tokenizer build/sort/merged/tokenizer.json --out build/sort/sft_data \
    --sessions 12000 --valid 300 --add-words
TERN_DEVICE=cpu TERN_THREADS=2 build/bin/hybrid_int_train train build/sort/tuned eval_tokens=8192 \
    sources=build/sort/sft_data:0.75,build/sort/fs_data:0.25 data=build/sort/sft_data \
    from=build/sort/merged/step_01465 tokens=700000      # then into build/sort/tuned2: from=tuned/step_00171 tokens=600000
# fs_data: build/tfs_toy2/sft_data's bins with the merged tokenizer.json; copy tools.json, tfs/, sort/ into the step
uv run python -m tfs.sort_sft score build/sort/tuned2/step_00147 --n 200 [--no-tools]
```

Two runs on 2 contended CPU threads: 700k tokens from the merged step (24 min, masked val loss 0.60), then 600k more
from there (25 min, val 0.185). After the first run the model had the format but miscopied the user's list into the
call (call right 4%, on 100 sessions); the second taught the copy. Before any fine-tuning the merged model makes no
call (0 of 16 list turns, 10 sessions). After both, on 200 held-out sessions (300 turns, 264 list questions):

| | with the nets | the same model alone (`--no-tools`) |
|---|---|---|
| call right (op, items, argument) | 78.0% (206 / 264) | 75.4% |
| answer right (the restated result is the true one) | 75.0% (198 / 264) | 1.5% (4 / 264) |
| restatement = what the tool forced (254 calls answered) | 86.2% (219 / 254) | n/a |
| whole reply right | 72.7% | 12.0% (the small-talk turns) |
| forced tokens = the spec's | 100% (1,926) | n/a |
| positions where no tool fires, logits = the base's (masks B · nb below on reserved tokens) | 100% (11,546) | n/a |

By op, answers right with the nets: sort 37/57, desc 21/32, uniq 35/41, rev 19/31, min 18/18, max 13/16, kth 31/34,
count 24/35. The tool is never wrong on the call it is given; every error is the model's: it miscopies the list into
the call (58 of 264), or miscopies a long forced answer into its restatement. Alone,
the same model makes the same calls and has to guess the result, which it almost never does. The filesystem still
works in the same model (`tfs.evaluate`, 60 sessions, 216 turns): call 100%, reply 99.1%, recall 100% (97 / 97),
forced 100% (672), state 60 / 60.

## Limits

- Items are 0..999 (three decimal digits), lists 1..32 items; positions below 16,384 (the position table). The value
  bound is the order term's: four digits (v ≤ 9999) would put the worst score at about 2^44, past 2^42, unless the
  lookups were split further (base-32 digits in three tiers instead of two). Longer lists need a larger count range
  (the decode's gaps shrink as 2^20 / n^2; up to about 180 items stay decodable) and a larger index multiplier.
- One list per call; the list must be written in the call (the tool does not read a list from elsewhere in the
  context, e.g. from a file the filesystem pages in: the model copies it into the call, as it would quote it).
- "Distinct" is sorted (sort -u), not order-preserving; descending sorts, k-th largest and count treat repeats as
  separate items.
- In the toy run the user's numbers are the tool's own digit tokens (no digits in the toy tokenizer). With a real
  tokenizer the digits map to its "0" .. "9" and the model has to spell BPE numbers into digit tokens for the call;
  that run has not been done (no trained checkpoint with a real tokenizer here).
