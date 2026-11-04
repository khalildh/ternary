# Rules the model can't break: a compiled JSON mask

The compiled tools of [tfs_tools.md](tfs_tools.md) *force*: where the filesystem or the calculator answers, its net
writes one token and the model has no say. This tool *masks* instead. Inside a region `<|json|> ... <|json_end|>` its
net lowers every token that would break a grammar by the same large margin, B · nb (B = 2^24, the reserved-token
mask's margin), and leaves every other token alone. The model still chooses, but only among valid continuations, and
on those its logits are exactly the base model's. So the output is guaranteed to be valid JSON (a subset, nesting
depth at most 4), whatever the model's weights are, and the mask changes nothing the model would have written anyway.

| part | file |
|---|---|
| the circuit (5 hard attention heads, 104 ReGLU operations, 11 levels), its proofs and checks | `examples/wire/json_net.tern` |
| the layout, the positional spec, a pushdown reference grammar, rendering to JSON text | `tfs/jsonmask.py` |
| the masking output mode: `JsonTool`, `MaskCircuit`, the composed readout | `tfs/tools.py`, `tfs/model.py` |
| the merge (`--tools json`, `--json-depth`) | `tfs/merge.py` |
| SFT data, the evaluation with and without the mask | `tfs/json_sft.py` |
| tests | `tests/test_tfs_json.py` |

```sh
uv run python -m tern examples/wire/json_net.tern 395 421 4 build/json_net        # build, check, export (LO V D DIR)
uv run pytest -q tests/test_tfs_json.py                                            # spec = grammar, net = spec, merged
uv run python -m tfs.merge RUN/step_N RUN-j/step_N --tools json --check 3          # add the mask to a (merged) step
uv run python -m tfs.json_sft data --tokenizer RUN-j/tokenizer.json --step RUN-j/step_N --out DIR --sessions 12000
uv run python -m tfs.json_sft score RUN-j-sft/step_M --n 200 [--temp 1.0] [--ood]
```

## The grammar and its tokens

```text
value  = object | array | string | true | false | null
object = {d [ key : value { , key : value } ] }d          d: the bracket's depth, 1 .. D (D = 4)
array  = [d [ value { , value } ] ]d
key    = "k word { word } "        string = "s word { word } "        word: a base token other than the specials
region = <|json|> value <|json_end|>
```

The block is S = 10 + 4D = 26 tokens: `<|json|>` (the model writes it to open a region; not reserved), `<|json_end|>`,
`<|json_colon|>`, `<|json_comma|>`, three quotes (`<|json_key|>` opens a key, `<|json_str|>` a string, `<|json_q|>`
closes either), `<|json_true|>`, `<|json_false|>`, `<|json_null|>`, and per depth d `<|json_obj{d}|>`,
`<|json_obj{d}_end|>`, `<|json_arr{d}|>`, `<|json_arr{d}_end|>`. Every one of them renders as plain JSON text (`{` `}`
`[` `]` `"` `:` `,`, `tfs/jsonmask.py` `render`), so a region reads as ordinary JSON. Strings are base-vocabulary
words; the "specials" (the base tokenizer's special tokens: BOS and the chat template's, found by `tfs.merge`) are
not words, so a turn can't end inside a region.

## Why the state is in the tokens

The grammar needs a stack: which brackets are open, and of which kind. Hard attention (the score of the winner at least
2^21 above every other key's, so `iexp` gives the others exactly 0: docs/tfs.md) reads *one* position. It can find the
latest position with a flag, or the latest one whose index matches the query, but it can't count brackets: a sum over
the history would come out of the softmax as an average, inexact once the context is long. There are two ways out:

- **bookkeeping tokens**: the tool forces a token carrying the depth after every bracket. That makes the transcript
  longer and needs a forcing tool beside the mask;
- **state in the token identity**: every bracket carries its depth, every opening quote its role. This is what the
  net does. The mask itself keeps the tags right: at depth 2 the only open brackets allowed are `<|json_obj3|>` and
  `<|json_arr3|>`, and the only close is the one of the container open at depth 2. So in everything written under
  the mask the tags are consistent, and the whole stack can be read back with four latest-position heads and one index
  head.

The cost is a bounded depth (D = 4 here; `--json-depth` picks another, 4 more tokens per level) and four bracket tokens
per level instead of four in all. The model learns which tag to write, but under the mask it can't get it wrong: the
other depths are denied.

## The circuit

At position t (`examples/wire/json_net.tern`):

1. `active`: the latest `<|json|>` / `<|json_end|>` is `<|json|>`; the kind of the latest structural token (every
   block token but `<|json_end|>`: eleven kinds, one-hot); the depth d after the latest bracket or `<|json|>` (an open
   at depth i leaves i, a close i − 1, `<|json|>` 0); whether the latest opening quote is a key's;
2. the latest opening bracket at depth d (an index head on the one-hot of d): whether the open container is an object;
3. the states (expecting a value, a key, a colon, a comma or close, inside a string) as sums of the one-hot kinds,
   and one allow bit per token class: an AND (`andb`, relu(Σ − n + 1) over 0/1 bits) with `active` among its inputs.
   The classes are the S block tokens, WORD (any base token but the specials) and REST (everything else: the base
   specials, other tools' tokens; never allowed in a region). deny_c = active − allow_c.

On every prefix the mask allows, the latest opening bracket at depth d is the open container (a later one at depth d
would have had to close first), so the reads are the stack's top. The positional spec (`tfs/jsonmask.py` Spec,
`allowed_classes`) is the circuit's meaning on any stream; `Grammar` is an ordinary pushdown automaton written
without the tags' trick, and the tests check that the two allow the same classes on every prefix the mask allows.

**Proved and checked when the file loads.** `and_off` (an AND with `active` = 0 among its inputs is 0) and
`deny_off`: outside a region every deny bit and `active` are exactly 0. `and_bit` and `deny_bit`: with 0/1 inputs every
allow and deny bit is 0 or 1, so an allowed token is untouched and a denied one is lowered by exactly B · nb. And
`check_some_allowed`: in every combination of the reads that a region can be in (11 kinds × 5 depths × 8 bits, all but
a comma at depth 0, which no masked stream has) some class is allowed, so the mask never leaves nothing to write. That
one is an exhaustive check at run time rather than a `theorem`: the prover's case split over the 432 states took more
than a few minutes.

## The masking output mode (tfs/tools.py)

A tool has `mode = "mask"` (default `"force"`). Its net exports the usual forcing outputs as constant zero wires (it
never fires) and `mask_w.npy`: the deny wires of its classes, then `active`. With Mk (V × ncls, every token's class,
one-hot) and U (+1 on the masking tool's reserved tokens), the composed readout is

    g        = relu(1 − Σ_i fire_i)                              every forcing tool's raw fire turns the mask off
    logits   = sat(base + B (Rc @ Σ code'_i + nb M (1 − Σ fire'_i) + nb (g · active · U − Mk @ (g · deny))), 32)

The guarantee, tested position by position (`test_merged_mask`):

- **inactive** (outside every region): active and deny are 0, so the logits are bit for bit those of the forcing
  tools alone (`Toolset.logits(base, outs)` without masks), the old readout of docs/tfs_tools.md;
- **active, nothing forced**: every allowed token's logit is the base's, bit for bit (its reserved-mask entry is
  lifted by U, and it is in no denied class); every other token is at least B · nb lower than its base logit (other
  tools' reserved tokens 2 B · nb), so it trails every allowed token by at least B · nb minus the base logits' range
  (B · nb ≈ 1.5 · 10^8 against a range of ~10^6 in the toy model). The argmax is the base argmax among the allowed
  tokens; sampling at any sane temperature never picks a denied token (exp(−2304) in nats);
- **forced inside a region**: the forcing tool wins, the mask is off. This happens when the filesystem reads back a
  file whose text is a JSON region (`test_merged_mask` writes one and reads it). A text written under the mask is
  valid, so its copy is too.

A JSON region inside a filesystem write is enforced as well: `<|fs_end|>` is in REST, so the file text can't end before
`<|json_end|>`. A region opened in the prompt and never closed constrains the reply (the rule holds from `<|json|>` on);
garbage fed into a region (not written under the mask) gives the reads whatever they are, and in the one state with
nothing allowed (a fed comma at depth 0) every token is lowered alike, which leaves the base order.

Backwards compatible: forcing tools are unchanged, `bump` / `logits` take the masks as an optional argument, a step
without a masking tool has no `Mk` and the decoder's `d.masks` is empty, and old tools.json steps load as before
(`Toolset.plan` passes `v0` to every tool; a tool's `size()` may take its config).

## A toy run

The toy filesystem model (`build/tfs_toy3/tuned/step_01465`: d128 L4, a 256-token word-level tokenizer, the
139-token filesystem) gets the mask (`tfs.merge --tools json`: V 395 → 421, the old tokens' logits bit for bit on 3
windows) and a short SFT on facts → JSON (`tfs/json_sft.py`): `list sam color red blue and kim pet nothing .` →
`{"sam": {"color": ["red", "blue"]}, "kim": {"pet": null}}`, 1-3 pairs, 1-2 people, 1-3 list items, 20% small talk.
600k tokens on 2 contended CPU cores (147 steps, 14 min, masked val loss 0.235). No filesystem data was mixed in, so
the filesystem calls of the old SFT are not kept up (not measured).

```sh
uv run python -m tfs.merge build/tfs_toy3/tuned/step_01465 build/json_mask/merged/step_01465 --tools json --check 3
uv run python -m tfs.json_sft data --tokenizer build/json_mask/merged/tokenizer.json \
    --step build/json_mask/merged/step_01465 --out build/json_mask/sft_data --sessions 12000
TERN_THREADS=2 TERN_DEVICE=cpu build/bin/hybrid_int_train train build/json_mask/tuned eval_tokens=8192 \
    data=build/json_mask/sft_data from=build/json_mask/merged/step_01465 tokens=600000
# copy tools.json, tfs/, json/ into the tuned step (tools.copy_tools)
uv run python -m tfs.json_sft score build/json_mask/tuned/step_00147 --n 200 [--temp 1.0] [--ood]
```

Each prompt is answered twice from the same sampling seed: with the mask (the merged model's logits) and without it
(the same model, the JSON tokens lifted out of the reserved mask, nothing denied). *valid* = the region is closed
within 96 tokens and the grammar (with the depth tags) accepts it; *JSON text* = the rendered text parses with
`json.loads`; *content* = the parsed value is the facts. OOD prompts: 3-5 pairs, 3 people, up to 4 list items.

| run | valid with / without | JSON text with / without | content with / without |
|---|---|---|---|
| greedy, 200 prompts | 100% / 100% | 100% / 100% | 58.5% / 58.5% |
| T = 1, 200 prompts | **100% / 95.0%** | 100% / 95.0% | 33.0% / 32.0% |
| OOD greedy, 100 prompts | **100% / 99%** | 100% / 99% | 9% / 9% |
| OOD T = 1, 100 prompts | **100% / 80%** | 100% / 82% | 4% / 4% |
| T = 1.5, 100 prompts | **98% / 53%** (every region opened is valid; 2 replies opened none) | 98% / 53% | 15% / 11% |
| step 45 (184k tokens), greedy, 60 prompts | **100% / 91.7%** | 100% / 91.7% | 16.7% / 16.7% |

- **The mask never changed a greedy answer the model got right on its own**: where the unmasked greedy reply was
  valid, the masked one is the same token for token (200 / 200, 99 / 99), as it must be (the allowed tokens' logits
  are the base's, so the argmax is unchanged whenever it was allowed). Sampled, the two runs share the seed but not
  the distribution (the denied tokens' mass is gone), so they can diverge after any denied token had some mass
  (188 / 190, 72 / 80 and 42 / 53 identical). At step 45, 55 / 55 greedy.
- **Every logit check held**: at every position where the mask was active (4,512 greedy, 4,870 at T = 1, 2,496 at
  T = 1.5, 3,478 and 4,018 OOD, 1,384 at step 45) the allowed tokens' logits were the base decoder's, bit for bit.
- **Content is the model's**: the mask doesn't make it better or worse (58.5% both ways greedy; 33% / 32% at T = 1).
  The errors are miscopied or invented values, keys and people, which a grammar can't catch. Out of distribution the
  toy model mostly drops or repeats facts (9%).
- **Early in the fine-tune** (step 15 of 147, 61k tokens, greedy, 100 prompts) neither run closes a region within 96
  tokens: unmasked the model writes structural garbage (`: {` after a value, stray `]`), masked it writes a valid
  prefix that loops (`{"pet": "lake", "pet": "lake", ...`). The mask guarantees every prefix is valid, not that the
  value ends: see below.

## Limits

- **Termination is not guaranteed.** The grammar has no length bound, so a model can keep a valid region open forever
  (the early checkpoint does). A bound on the number of items or words would need counting again, so it would go
  into the tokens the same way (an item index in the comma's tag) or into a forced close after a budget.
- Depth at most D (4), and four bracket tokens per level. Strings are base-vocabulary words; no numbers (the toy
  tokenizer has no digits; the calculator's digit tokens or a real tokenizer's would slot in as a NUMBER class), no
  escapes, duplicate keys allowed (JSON allows them; a no-duplicates rule needs a set per object).
- The grammar is built by hand. A general compiler from a grammar (a regular language: a DFA's
  state is one latest-read; a bounded-depth CFG: the tag trick above) to a mask net is the next step, as is a board
  game's legal moves (a position is the latest move per square: an index head per square).
- With a real tokenizer, BPE tokens mix punctuation and letters (`"},`): the JSON text would have to be spelled in the
  block's tokens, as here, or the word class split further. Not tried: no trained checkpoint with a real tokenizer in
  this container.
