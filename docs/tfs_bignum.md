# Arithmetic on numbers of any length: a digit-serial compiled tool

The [calculator](tfs_tools.md) computes a whole answer at one position. Its operands stop at 8 digits, because every
digit of A, B and the result is a wire of one net, and the net is 87 levels deep, because long division and the
decimal digits are sequential. This tool does schoolbook arithmetic the way a person does on paper instead. Every
forced token is one carry or one digit. The net writes it into the context and reads it back at the next step, so
each step is a few hard attention reads and a little arithmetic, and the depth does not grow with the numbers. The
length is bounded by the position range only (16384 positions). Multiplication also has a bound of its own: at most
NJ = 128 multiplier digits. Division (with remainder) takes a dividend of up to NJ digits and a divisor of up to DB = 6.

| file | what |
|---|---|
| `examples/wire/bignum_net.tern` | the net (on `toolnet.tern`), its theorems, the export |
| `tfs/bignum.py` | the spec (the stream read the way the net reads it), token layout, embedding, sessions, `BigTool`, a decoder with preallocated caches |
| `tfs/tools.py` | `KINDS["big"]` (one line: the class lives in `tfs/bignum.py`) |
| `tfs/bignum_sft.py` | SFT data and the evaluation (`--no-tools`: the same model alone) |
| `tests/test_tfs_bignum.py` | the tests |

```sh
uv run python -m tern examples/wire/bignum_net.tern 70 106 build/big        # theorems, stats, export (LO V DIR)
uv run pytest -q tests/test_tfs_bignum.py                                  # the net vs the spec vs Python's ints
uv run python -m tfs.merge RUN-fs/step_N RUN-big/step_N --tools big --check 4   # add it to a merged step
uv run python -m tfs.bignum_sft data --tokenizer RUN-big/tokenizer.json --out DIR --sessions 8000
uv run python -m tfs.bignum_sft score RUN-big-sft/step_M --n 100 [--no-tools] [--lens 60,60]
```

## The protocol

```text
<|big|> A OP B <|big_eq|>   ->   rows  <|big_ans|>  answer  <|big_done|>      A, B decimal, no leading zeros
<|big|> A <|big_div|> B <|big_eq|>  ->  row <|big_ans|> Q <|big_rem|> R <|big_done|>     B: 1 .. DB digits, B > 0
                            ->   <|big_err|>                                  malformed
```

OP is `<|big_add|>`, `<|big_sub|>`, `<|big_mul|>`, `<|big_cmp|>` or `<|big_div|>`. The block is 36 tokens. The model writes the
call, the operators, `<|big_eq|>` and the digits `<|big_0|>` .. `<|big_9|>` (17 tokens). The other 19 are reserved
(only forced): `<|big_row|>`, the carries `<|big_c0|>` .. `<|big_c9|>`, `<|big_ans|>`, `<|big_done|>`, `<|big_err|>`,
`<|big_minus|>`, `<|big_lt|>`, `<|big_same|>`, `<|big_gt|>`, `<|big_rem|>`. The tool's ids come after the filesystem's, so 36 tokens keep a toy model's
merged vocabulary (256 + 139 + 36 = 431) under 512 and its code width at 9 bits.

**Rows.** A row is `<|big_row|> C_0 .. C_{n-1} D_0 .. D_{n-1}`, least significant step first: all the carries, then all
the digits. Step i computes

    s_i = X_i + m Y_i + C_{i-1} + kappa,     C_i = s_i div 10 (a carry token),  D_i = s_i mod 10 (a digit token)

| op | rows | n | X_i, Y_i, m | kappa, C_{-1} |
|---|---|---|---|---|
| add | 1 | max(la, lb) + 1 | a_i, b_i, 1 | 0, 0 |
| sub | 2: a − b, then b − a | max(la, lb) | a_i, −b_i, 1 (row 1: b_i, −a_i) | 9, 1 (C = 1: no borrow) |
| cmp | the same 2 rows as sub | max(la, lb) | | |
| mul | lb: row j is S_j = S_{j−1} + a · b_j · 10^j from place j up | la + 1 | row j−1's D_{i+1}, a_i, b_j | 0, 0 |

With digit reads in 0..9, s is in 0..99 (`step_range`), so every carry is one token and the multiplication's carries
(0..9) need no second row. The subtraction computes both differences rather than one and its negation, so that the
sign and equality come from the two last carries with no comparison of long numbers.

**The answer, and why its digits are not the rows' order.** Digits come out of a carry chain least significant first.
The answer is written most significant first, because that is how the model (and a reader) uses a number, and it is
copied out of the rows: add from row 0; sub from the row that did not borrow, after `<|big_minus|>` if that is row 1;
mul from the last row and, below place lb − 1 (the last row starts there), from D_0 of row k for place k. Its length
is that of the row's most significant nonzero digit, found by one hard attention read: the latest nonzero digit
token at or before the row's end (no digit: the result is 0). cmp answers `<|big_lt|>`, `<|big_same|>` or
`<|big_gt|>` from the two last carries (a ≥ b, b ≥ a). The rows stay in the context: they are the work that makes
each step shallow, and they are as long as the arithmetic.

| op | forced tokens |
|---|---|
| add | 2 max(la, lb) + 3, then the answer, + 2 |
| sub / cmp | 2 (2 max(la, lb) + 1), then the answer, + 2 |
| mul | lb (2 la + 3), then the answer, + 2 |

So two 60-digit numbers add in at most 186 forced tokens and multiply in at most 7,502.

**Division** by a divisor of at most DB = 6 digits is the other direction: most significant digit first, with the
remainder as the state. One row, a step per dividend digit: step i (P = lb + 1 tokens) writes
q_i = s div B and the lb digits of r_i = s − q_i B (as carry tokens, most significant first), where s = 10 r_{i−1} +
a_i and r_{i−1} is read back from the previous step's lb tokens. q_i = Σ_t [s ≥ tB] and r_i = s − Σ_t B [s ≥ tB]
(the nine multiples tB are carried from the eq, so no ladder), and r_i's digits come from a top-down decomposition
(DB digits, nine threshold bits each). The answer is the quotient from its first nonzero step (its length is
la − lb + [q_{lb−1} ≠ 0], at least 1: one read), `<|big_rem|>`, and the final remainder without leading zeros. A
60-digit dividend by a 6-digit divisor is 1 + 60 · 7 = 421 row tokens. A divisor of any length would need a
comparison of long numbers per quotient digit, a subtraction row each, up to nine per digit (about 13,800 positions
for 50 by 25 digits); that is not built.

**Positional.** Everything is a function of Q = p − e, the offset from the latest `<|big_eq|>` at e (while the latest
call marker is that eq, as for the calculator). The row is j = Q div R (R = 2n + 1, from NJ comparisons
[Q ≥ tR]), the phase from v = Q − jR (0 the row marker, 1..n a carry, n+1..2n a digit), the step from v. Every read
is at a position computed from e, the call and Q: a_i at the operator − 1 − i, b_i at e − 1 − i, the previous
row's digit at r_j − n + i + 1, b_j at e − 1 − j, the carry in at r_j + i (for step 0 that is the row marker: C_{−1}).
The spec (`tfs/bignum.py` `step`) reads the stream at the same positions, so it says what the net forces also when a
transcript does not follow the forced tokens. A transcript that does follow them computes the true result.

One guard is not positional: past its first token, the response continues only if the position after the eq holds
`<|big_row|>`. A call the filesystem quotes (a stored text read back, which the arbiter gives to the filesystem) is
followed by the text's next token, so the tool stays silent after the copy instead of taking over the reply.

## The net

At V = 431 (the toy model with the filesystem): 10,307 wires, 9,581 ReGLU operations, 36 attention heads, 58 levels
(without division: 4,916 wires, 21 heads, 51 levels).
Every head is one of docs/tfs.md's hard reads (the winner at least 2^21 above every other key, so `iexp` gives the
others exactly 0):

1. latest heads: the latest call marker (answer mode: is it `<|big_eq|>`), operator (kind, position), `<|big|>`,
   non-digit token (`latest_nonbos`: a flag BOS also has is keyed flag − bos, so BOS loses to every flagged
   position), nonzero digit;
2. abs heads on fixed positions: the latest non-digit before this position and before the operator. The call is
   well formed when the one before the eq is the operator and the one before the operator is `<|big|>` (so A and B
   are all digits, of any length), A and B have at least one digit and no leading zero (two reads at the call + 1 and
   the operator + 1), a multiplier has at most NJ digits, and a divisor (DB reads of its digits at the eq: its value)
   is 1 .. DB digits and not 0;
3. at the eq, n, R, the rows' extent E = rows · R, the answer's lowest place and the multiples t · R (t = 1..NJ, for
   the row index), carried (gated by validity, so every value through a head stays below 2^26) by the latest
   `<|big_eq|>` to the response;
4. the step: j = Σ_t [Q ≥ tR], jR = Σ_t R · [Q ≥ tR] (one level each), v, i and five reads at computed positions
   (a_i, b_i, the previous row's digit, b_j, the carry in); s, then C = Σ_t [s ≥ 10t] and D = s − 10C (the 10 on
   constant cells, no ladder);
5. the answer: the two last carries and, in parallel, the latest nonzero digit at the end of both candidate rows
   (the first, and sub's row 1), selected by the borrow; the length L, and the digit at the place L − 1 − (offset),
   read back;
6. division (its own cases): the step i = Σ_t [Q − 1 ≥ tP], DB reads of the previous remainder's digits (past the
   row, the same reads at i = la give the final remainder), the dividend digit, q, r and r's digits; in the answer
   the read of q_{lb−1} for the quotient's length and one read for the output digit (a quotient digit, or a remainder
   digit from its carry token);
7. 20 case bits (err, row, carry, digit, ans, minus, out, lt, same, gt, done, cmp done, and division's row, q, r,
   ans, out, rem, remainder out, done), each an AND that includes answer mode, and the output code
   Σ case · code(token).

A computed target, given as terms (no wire of its own), is clamped to 0..p and goes through `digits()` (fs_net.tern's
base-32 decomposition), so every read is at or before the position and is exact at every position, also where its
value is not used. Products of two run-time values (k · R, a · b_j) are `wire.w_mul`, two ReGLUs.

The depth, 58 levels (51 without division, whose remainder decomposition into six digits is sequential), is a
constant: three reads in sequence (the call's carried values, a step's operands, the answer's digit), each a clamp, a
digit decomposition and a head, with the arithmetic between. It does not depend on the numbers: the calculator's 87
levels compute 8-digit operands, these compute any length. (A first version was 66 levels without division; carrying
t · R instead of comparing against ladders of R, reading targets as terms and reading both candidate rows at once took
off 15.)

**Silence.** The file proves `and_off`, `eq_bit`, `and_eq_off` and `not_fired` (as calc_net.tern) and `step_range`.
Every case bit has answer mode among its inputs, so where the latest call marker is not `<|big_eq|>`, the output code
and fire bit are exactly 0. That D and C are tokens for every s in 0..99 is checked by `test_divmod10` (a theorem over
the nine threshold bits took the prover too long).

### Checked

- The spec followed, against Python's integers, for every operator at operand lengths 1..70 (`test_spec_against_integers`).
- The net against the spec at every position (forced token or exact silence, every read exact): edge cases
  (`test_spec_examples`: 99 + 1, 1000 − 999, 7 − 7, 0 − 9, 0 · 55, 999 · 999, 100 <=> 99, 100 / 7 = 14 r 2,
  7 / 100, 0 / 9, ...), 60-digit sums, differences and comparisons, a 30 × 25-digit product and 60 / 6-digit divisions
  (`test_long_operands`), malformed calls (`test_malformed`: empty operands, leading zeros, stray markers, division
  by 0 and by DB + 1 digits, NJ + 1 multiplier digits), random sessions
  with a fifth of the calls malformed (`test_sessions`), and transcripts that do not follow the forced tokens or have
  noise written over them (`test_unfollowed`).
- The incremental decoders (tfs/net.py's, and the one with preallocated caches) equal the teacher-forced forward.
- Merged beside the filesystem (both layouts: one merge with both tools, and this tool added to a filesystem step):
  the old tokens' logits bit for bit, the base's logits wherever no tool fires (B · nb lower on the reserved tokens),
  the composite spec's token forced by more than B elsewhere, and a quoted call (`test_quoted_call`).

## A toy run

The toy filesystem model (`build/tfs_toy3/tuned/step_01465`: d128 L4, a 256-token word tokenizer, the 139-token
filesystem) gets the tool added (`tfs.merge --tools big`: V 395 -> 431, the filesystem's ids unchanged, the old
tokens' logits bit for bit on 4 windows) and is fine-tuned on calls: 80% `bignum_sft data --digits 16 --mul-digits 3
--mask-forced` (12,000 sessions; add / sub / cmp operands of 1..16 digits, half of them 1..8; products by 1..3
digits; the forced tokens mask 0, so the model learns the call and the `<|end|>` after `<|big_done|>`), 20% the
filesystem's own SFT data. Division was added to the net after this data was made, so the run has no division calls.
On 2 contended CPU cores: 900k tokens (32 min, masked val loss 0.40), then 600k more from there (26 min, val 0.22).

```sh
uv run python -m tfs.merge build/tfs_toy3/tuned/step_01465 build/bignum/merged/step_01465 --tools big --check 4
uv run python -m tfs.bignum_sft data --tokenizer build/bignum/merged/tokenizer.json --out build/bignum/sft_data2 \
    --sessions 12000 --valid 200 --digits 16 --mul-digits 3 --mask-forced
TERN_DEVICE=cpu build/bin/hybrid_int_train train build/bignum/tuned eval_tokens=8192 \
    sources=build/bignum/sft_data2:0.8,build/bignum/fs_data:0.2 data=build/bignum/sft_data2 \
    from=build/bignum/merged/step_01465 tokens=900000          # then tuned2: from=tuned/step_00220 tokens=600000
# copy tools.json, tfs/, big/ into the tuned step
uv run python -m tfs.bignum_sft score build/bignum/tuned2/step_00147 --n 80 --digits 16 --mul-digits 3 [--no-tools]
uv run python -m tfs.bignum_sft score build/bignum/tuned/step_00220 --n 12 --lens 60,60 --given-call [--no-tools]
```

Held-out questions from the training distribution (80, generated greedily):

| | with the net | the same model alone (`--no-tools`) |
|---|---|---|
| call right (both operands copied, operator) | 61% | 61% |
| answer right | 69% (cmp is right by chance more often than the call) | 0% |
| whole reply right | 61% | 0% |
| forced tokens = the spec's | 100% (3,048) | n/a |
| positions where no tool fires, logits = the base's (masks B · nb below on reserved tokens) | 100% (2,891) | n/a |

By operand length (with the net; the answer is right whenever the call is):

| operands | call right | answer right |
|---|---|---|
| 4 and 4 digits (24) | 67% | 67% |
| 12 and 12 (24, no mul) | 8% | 29% |
| 30 and 30 (12) | 0% | 17% (cmp) |
| 60 and 60 (8) | 0% | 0% |

**The long numbers.** The toy model cannot copy a long random digit string into the call: past about 8 digits it
loses its place (a d128 L4 model trained on 1.5M tokens; the filesystem's own toy run used 6M). That is the model's
limit, not the tool's. With the call given (`--given-call`: the question and the call teacher-forced, the rest
generated by the merged model, which must also end the reply), step 220 of the first phase:

| 60-digit operands | with the net | the same model alone |
|---|---|---|
| add, sub, cmp, div by 6 digits (15 calls) | 15 / 15 exact, 4,211 forced tokens all the spec's, `<|end|>` after each | 0 / 12 |
| mul 60 × 20 digits (3 calls, 2,626 tokens of reply each) | 3 / 3 exact (7,625 forced tokens) | 0 / 3 |

So inside a generation loop the merged model adds, subtracts, compares, divides and multiplies 60-digit numbers
exactly, at positions far past its 256-token training windows, and stops after the answer; the same model alone gets
none of them.

## Limits and next steps

- Division: the divisor has at most DB = 6 digits and the dividend at most NJ = 128 (the step index uses the carried
  multiples t · P). A long divisor is not built (above). The toy run below did not train division calls (its SFT data
  were made before division was added); the net and spec are tested.
- Operands are non-negative decimal integers without leading zeros, one operator per call.
- Multiplication: at most NJ = 128 multiplier digits; the product's rows must fit the position range
  (lb (2 la + 3) + la + lb + 4 positions after the eq), which for equal lengths is about 89 digits.
- The rows are visible in the reply. A front end can fold everything between `<|big_eq|>` and `<|big_ans|>`.
- The toy tokenizer has no digits, so the question is written in the tool's digit tokens. A real tokenizer's digits
  would need the calculator's `--calc-digits` option here too.
