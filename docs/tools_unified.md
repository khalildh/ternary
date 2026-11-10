# One tool line: the compiled toolset, the echo, and the signed transport behind it

Two agents built tool use twice. This page is the inventory of both, the decision (one runtime, one call format, one
evaluation), what is retired and why, and the migration. It is the reference the later milestones write their
measurements into (operand binding, the base checkpoint, the SFT run).

## What exists

**The compiled tool line** (`tfs/`, `docs/tfs_tools.md` and the per-tool pages). A tool is a spec (a function of the
token stream: the forced token after each position, or none), a circuit of exact ternary-weight layers beside the
integer hybrid (`examples/wire/*_net.tern` on `toolnet.tern`), silence theorems proved when the file loads, and a
readout summed into the logits (`tfs/tools.py`: blocks of special tokens, the arbiter, the masks). Tools in
`tools.KINDS`: fs, calc, json (a mask), spell, big, sort, vm, fetch / fetch2 / fetch3 (+ mask), dns, dictionary, ask
(+ copy, mask), msg (+ copy, mask), echo, sha, find (+ mask). The **echo** (`tfs/echo.py`, `docs/tfs_echo.md`):
`<|result|>` forces an exact copy of the latest tool result's declared answer span, so the model never retypes a
result; it lifted the toy calculator 80 → 97%, spelling 91 → 99.7%, the interpreter on unfamiliar inputs 1 → 80%.
Runtimes: the numpy reference decoder (`tfs/model.py`, every toy run), the native Session2 runtime in tern for the
full model (`examples/skill_session2_generate.tern`, `docs/skill_session2_generation.md`: the same nets as one int64
tensor, `tfs/native.py`). SFT drivers per tool (`tfs/*_sft.py`), each with its own scorer and seed.

**The CALL / provider line** (`docs/model_call_provider.md`, `model_call_chain_v3.md`, `model_call_chain_training.md`,
`native_abi2_provider.md`, `actors_common_runtime.md`). The same compiled nets, in the same token blocks, on the real
tokenizer (`runs/stage1-local-native-20261108-v3/tools.json`: v0 = 177,147, V = 179,334, every tool above merged, the
filesystem on the canonical byte codec). On top of them a **second call format**: the model writes
`<|act_call|>{"tool":"calc","arguments":{"a":12,"b":31,"op":"mul"}}<|act_end|>`, a compiled JSON parser and adapter
validate it, a ticket ledger admits it, and a **signed transport** (`tfs/signed_bytes.py`: Ed25519 frames with a pinned
wire profile; `tfs/signed_stream.py`; `tfs/native_numeric_service.py`: the body `ticket, nonce[4], skill_id, count,
native token ids`) carries the call to another process, where the ABI2 runner executes the tool's net and projects the
answer into base digit tokens, pasted back into the actor's context after `<|act_ret|>`. Around it: actors with
private contexts, budgets, deadlines, cancellation, receipts (`docs/verification/*.json`), and the curriculum
machinery: `tfs/native_cases.py` (cases over the toolset's layouts), `tfs/native_trace.py` (the source-isolated trace
oracle and masks), `tfs/full_skill_curriculum.py` (11 groups × 4,000 = 44,000 examples, built, never trained on),
`tfs/curriculum_k0.py` (the K0 windows), `tfs/task_fuzz.py` (verified task graphs, chains).

**Its training lineage** (all micro fine-tunes from one source): next6-l8 step_03973 → pr289-policy step_00224 →
local-native v2 step_00032 → v3 step_00896 (**RAW896**; `sources=` 20% native corpus, 30% assistant replay, 50%
general replay; `egamma=0.000125`) → signed single-call (step_64) → signed chain joint (238 updates at B=1, step_238)
→ dictionary repair. Gates never passed: 0/8 then 2/8 frozen chains, the native 100-case suite 65 / 67 / 59 (answers
/ exact call sequences / both; the best checkpoint within ±5 points of RAW896's 58 / 67 / 49, which is noise at n =
100: the Wilson 95% interval of 65/100 is [55, 74]). The diagnostic (`docs/schema_operand_diagnostic_20261109.md`,
#356) found the chain failures are **operand binding**: the model sorted and added right, then multiplied 18 by 31
or by 18 instead of the requested 27; a valid sort call copied the example's `0,1` instead of the task list. That is
the retyping the echo removed for results, now for arguments.

## The decision

**One runtime: the toolset.** The compiled tools with the echo are the base. They are exact end to end (every forced
token is the spec's, proved silent elsewhere), they already run inside the model's forward pass with no code
outside the weights, and the whole curriculum is already written in their token layouts.

**One call format: the tool's own tokens.** `<|calc|> 2 7 <|calc_add|> 1 3 <|calc_eq|>`, `<|sort|> ... <|sort_go|>`.
The JSON CALL format is retired as something the model writes: it was a second grammar for the same tools, its parser
and adapter re-validated what the nets already validate, its operand bounds (0..31, 2..5 items) were narrower than the
tools', and it is where the model's failures were (malformed objects, duplicate keys, copied placeholders). What the
provider line added that the toolset lacked is a **transport**: a tool can run in another process, authenticated,
with tickets and budgets. That is kept, behind the toolset (`tfs/remote.py`): the body is the tool's tokens, the
reply is the tool's forced response, the client checks it against the local spec when it has the tool.

**One evaluation set and one scorer** (`tfs/tooleval.py`). Held-out cases drawn by family with a seed from the same
generators, every operand pair and list excluded from the training sets, chains included (the #356 class), and one
classification of every reply: `call_exact` (the calls are the case's, kind and tokens, in order), `answer_ok` (the
echoed span, else the last value in the text, is the case's), `forced_ok` (every forced token the spec's),
and for a wrong answer why (`tool_input`: the call was not the question's, so the tool answered another question;
`no_result`, `none`, `wrong_span`). Every rate comes with a Wilson 95% interval; checkpoints are compared by
intervals. The teacher's reply (`teacher_reply`: the calls, the forced responses, the restatement through the echo)
is both the scorer's reference and the SFT drivers' target, so the data and the evaluation cannot drift apart.

| | kept | retired | why |
|---|---|---|---|
| tool nets, specs, silence proofs, readout, arbiter | `tfs/tools.py`, `examples/wire/*_net.tern` | | exact; both lines ran them |
| the echo | `tfs/echo.py`, `echo_net.tern` | | the fix for retyped results |
| the CALL JSON grammar, its parser / adapter circuits, `<|act_call|>` as a tool call | | `tfs/actor_model_provider*.tern`'s call path (files stay for their receipts) | a second grammar for the same tools; where the failures were |
| the signed transport | `tfs/signed_bytes.py`, `signed_stream.py`; behind the toolset: `tfs/remote.py` | the numeric service's base-digit projection as the reply | the reply is the tool's forced span; one alphabet |
| actors, tickets, budgets, deadlines | the mechanisms (`tfs/act_rt.py`, the ledger) | the JSON call frame as the actor's tool interface | an actor calls tools in the toolset's format |
| the curriculum generators | `tfs/native_cases.py`, `task_fuzz.py`, `full_skill_curriculum.py` | retyped operands in the training targets (M2 → references) | the data must teach pointing, not retyping |
| per-tool scorers with their own seeds, the 8 frozen chains, the 100-case native suite | as regression checks | as **the** measure | too small (±10 points at n = 100), no shared classification |
| the fine-tune lineage after RAW896 | | step_64, step_238, the repairs | never passed a gate; built on 238 updates at B=1 |

## Remote tools: the transport behind the toolset

`tfs/remote.py`. A `Provider` serves a toolset's tools over signed frames: the body is `ticket, nonce[4], skill_id,
count, tokens` (the ABI2 numeric service's words; `calc` 1, `sort` 5, the other forcing tools from 8), the tokens are
the call in the tool's own layout, and the result is what the tool forces after it (`respond`: the composite spec fed
the call and drained), or a runner's result (`serve=`: the ABI2 native runner, a net on the GPU) checked against the
spec. The provider refuses a replayed ticket, a foreign nonce, an unknown skill, a call that is not the named tool's
tokens, a call holding a forced position, and any frame whose signature or pins fail (`signed_bytes.decode`). A
`Remote` sends a call and reads the response back, refusing a reply whose header is not its request's and, where it
has the tool locally, a reply that is not the spec's. `tests/test_tfs_tooleval.py`: round trips for the calculator
(including an error and a negative result) and the list tool, every refusal, a provider whose runner lies and a reply
swapped in transit.

What this is not yet: a decoder that pages a remote reply into the context as forced tokens (the fetch runtimes do
this for pages: `tfs/fetch_rt.py` is the pattern), and a provider that runs the net on the GPU (`serve=` takes one).

## The unified evaluation

```sh
uv run python -m tfs.tooleval STEP --n 300 --seed 7 [--exclude keys.json] [--families calc.add,chain.sort_add_mul]
```

Families: `calc.{add,sub,mul,div}`, `sort.{sort,desc,min,max,rev,uniq,kth,count}`, `chain.calc_calc` (two
calculator calls, the second on the first's result), `chain.sort_add_mul` (sort the list, add the two smallest,
multiply the sum by the factor: the #356 class, the factor the last number of the question so its index varies with
the list's length), `chain.sort_min_calc`. `heldout(ts, n, seed, exclude)` draws round-robin over the families the
toolset supports; a case's operands (its pair / list keys) are fresh against `exclude` and against every earlier case.
The exclusion file for the real runs is built from every training set's keys (M3). Prompts are chat-rendered
(`[BOS, <|user|>, question, <|end|>, <|assistant|>]`); for a tokenizer without digits (the toy) numbers are written in
the tools' own digit tokens (`num=`), as the toy drivers do.

The scorer takes a runner `run(prompt_ids, max_new) -> (reply, written flags, stats)`: `RefRunner(step)` is the
reference decoder with the nets (toy checkpoints); the full model's runner is the native Session2 generator (M3).
`tests/test_tfs_tooleval.py` checks that the teacher's reply scores 100% on every family, and that the #356 failure
(the right sort and add, then `× 31` instead of the factor) scores `call_exact` false and `tool_input`.

## The general call interfaces, and the call protocol going forward

Two *general* call interfaces exist beside the per-tool token forms, and neither has ever been trained into a
checkpoint:

- **v1, the host JSON protocol** (#285: `tfs/act.py`, `tfs/act_rt.py`, [tfs_act.md](tfs_act.md)): one block of 16
  `<|act_*|>` tokens; the model writes `<|act_call|> {"tool": NAME, "arguments": {...}} <|act_end|>`, tools are
  described by name and JSON schema, discovered from their descriptions (`<|act_tools|>`), and run **on the host**
  (numpy adapters, the compiled nets behind a call interface, a browser); actors spawn / receive / wait. SFT
  documents and held-out-family tool-description episodes exist; no checkpoint was trained on them.
- **native actor v2** ([actor_control.md](actor_control.md), [actors_common_runtime.md](actors_common_runtime.md)):
  the actor control and the JSON CALL parsing compiled into trit weights, run end to end on Metal with the full
  next6-l8 checkpoint, actions supplied by a teacher tape; the provider line's `{"tool":"calc","arguments":...}`
  calls are this interface's. Learned coordination was never trained or evaluated (the lineage above trained the
  CALL *format* for two tools and failed its gates).

**The call protocol going forward is the per-tool token form**: `<|calc|> .. <|calc_eq|>`, `<|sort|> .. <|sort_go|>`,
the filesystem's, the speller's, and so on, with `<|bind|>` for operands and `<|result|>` for results. Why: (1) it
is the form the model already knows (RAW896: 96% of held-out single calls), and the form every curriculum record is
written in; (2) it is exact end to end in the weights, with no parser between the model and the tool: a schema-described
JSON call needs a grammar mask (the JSON tool) plus a parser and adapter whose failure modes (duplicate keys,
copied placeholders, malformed objects) were the provider lineage's main failure class; (3) bind and echo attach to
it directly. Against a schema-described call, **bind is the argument binding and echo the return value**: a
schema's named parameters correspond to the operand slots of a call, and `<|arg_k|>` / `<|arg_rk|>` fill them by
reference; the tool's forced response is the typed return, and `<|result|>` quotes it. What a schema gives and the
token form does not, discovery of tools from descriptions, stays an open question for tools that are not compiled
(the host registry of v1 is the place for them: a host tool reachable through one `<|act_call|>` form).

**Retired as the model's call grammar**: the JSON CALL of actor v2 and the provider line (its transport is kept,
`tfs/remote.py`; its actor control stays as runtime machinery for actors, not as what the model writes for a tool).
**Kept but untrained**: v1's host registry and action protocol for host-side tools and delegation (`act_rt`): its
spawn / recv / wait / answer actions have no per-tool equivalent and are the agent layer above tool calls; they are
not part of M4.

**M4 trains the per-tool token forms only**, with references (bind) and the echo: the calculator, list-tool and chain
records regenerated in that form, the other groups of the 44k curriculum as they are (already in the token forms).
No general call form (`<|act_call|>` JSON) is in M4's data: training it would be a third format for the same tools
before the first one works on chains.

### A bound JSON call: evaluated, not built here

The schema-described call could itself be made exact: the JSON mask forces the structure, and the values are bind
references that the bind net expands:

```text
<|act_call|> {"tool": "calc", "arguments": {"a": <|arg_r1|>, "b": <|arg_last|>, "op": "mul"}} <|act_end|>
```

What it takes, part by part:

- **The structure.** The JSON tool (`tfs/jsonmask.py`) is a grammar mask: it knows braces, quotes, commas and
  depth, not keys. For a schema it must also know, per tool, the key names as token sequences (BPE: `"arguments"` is
  several tokens), their order and their types. Two ways: a *mask* that allows only the next token of the pending
  key (the model still writes ~30 structural tokens per call, each a chance to go wrong that the mask has to catch),
  or a *template* that **forces** the structure and leaves the model only the holes (the tool name, the values). The
  template is the right one: it is exactly the bind skeleton with a JSON surface (bind already copies the skeleton's
  literal tokens and expands its references; a template is a skeleton the net knows by the tool's name). Per
  registered tool it is one compiled template of ~20-40 tokens; the net carries N of them (a registry of 20 tools:
  ~600 literal tokens, a lookup by the tool name's code, one more abs-head copy like bind's), rebuilt at the merge
  whenever the registry changes, as the echo and bind nets are.
- **Values.** Integers and integer lists are bind's references as they are, with one generalization: the separator
  of a destination becomes a token *sequence* (JSON's `, ` is two base tokens; a list is `[` .. `]`). Strings need
  **span references**: `<|arg_qk|>` = the k-th quoted string of the user turn (the tokens between the k-th pair of
  quote tokens), copied verbatim; the bind net's run machinery (runs, the index chain, the latest-k lookup) applies
  with quote tokens as the run delimiters instead of non-digits: about ten more heads, one more reference kind. A
  "word" reference (the k-th whitespace-delimited word) is the same machinery with `Ġ`-tokens as delimiters. Enum
  values (`"op": "mul"`) stay the model's: a word from the schema's enum, a mask over its members (the JSON mask's
  class mechanism) if wanted.
- **Nested arrays and objects.** Flat argument maps with scalar and list values cover every tool in the registry
  (`act_rt.ToolSpec`: name -> int | str | enum, lists for sort). Nested objects are not needed; a nested array would
  need a second separator level and is out of scope.
- **What stays literal.** The tool choice, enum values, constants the question did not state (the "1" of "add 1"),
  and the free text around the call. Exactly what stays literal in the per-tool form today.

Exactness: with every value a reference or a literal the model wrote, the forced JSON is exact by construction
and the host parser (`act_rt.Registry.call_json`) reads it; the *execution* is on the host (that is the point: a
tool without a compiled net), so the per-tool nets' "no code outside the weights" is given up for those tools only.

**Should it be the unified call form? No, not now.** It is a rendering of the per-tool form: the information the
model must produce is the same (the tool, the operator, the references), the surface costs 5-10x the tokens per
call (keys, quotes, braces in BPE), and it needs a template net per schema beside the tool's own net; the exactness
it buys is what bind and echo already give the token forms. RAW896 writes the token forms at 96% on held-out single
calls and the JSON form at 0% (never trained), and M4 is the first run with bind: adding a third surface before the
first one holds on chains would split the data again. **Where it pays**: host-side tools that have no compiled net
(a browser API, a database, a code runner): for them the bound JSON call through the JSON mask plus a template net
is the way to an exact call, and the v1 registry is where they live. **Cost**: the template net (bind's literal-copy
part with a name lookup, ~40 heads, spec + net + silence theorems + tests), span and word references in the bind
net (~10 heads, spec, tests), the separator-sequence generalization, the SFT driver for the general form, and data
for the template per registered tool: about the size of this milestone's bind work (two to three agent-days), plus
a training run. Scheduled after M4, for host tools, if M4's per-tool results hold.

## Migration

1. (this PR) `tfs/tooleval.py`, `tfs/remote.py`, this page. Nothing in `tfs/` is rewritten; the provider and actor
   files stay for their receipts and tests.
2. **M2, operand binding** (done: "Operand binding", below): the bind tool beside the echo (the model points at
   the k-th number of the question or at a prior result; the net forces the exact digits into the call), its spec,
   net, silence theorems, tests; `teacher_reply(bind=True)` and `tooleval data --bind` write references instead of
   retyped literals; measured with `tooleval` on a toy (literal vs references, the chain class).
3. **M3, the base**: freeze the lineage; score RAW896 and next6's final checkpoint on ≥ 1,000 held-out cases with the
   training sets' operands excluded, plus the language retention and assistant CE suites; pick the base by intervals.
4. **M4, one SFT run**: the 44k curriculum regenerated in the unified format (references + echo), trained once from
   the chosen base with real batches and a WSD schedule, the trit update's peak kept from the source run; gates: CE
   deltas < 0.03, the held-out evaluation with chains.

The results of each step are written below as they land.

## Operand binding: the bind tool (M2)

The echo made results a copy by construction; the bind tool does the same for arguments. The model writes a tool
call as it always did, prefixed by `<|bind|>`, with **reference tokens** in the operand slots, and a compiled net
(`examples/wire/bind_net.tern`, spec `tfs/bind.py`) forces the call with the exact digits:

```text
<|user|> Sort the list [8, 1, 3], add the two smallest values, then multiply that sum by 4. <|end|>
<|assistant|> <|bind|> <|sort|> <|arg_init|> <|sort_go|> [<|bind_go|> <|sort|> 8 , 1 , 3 <|sort_go|>] [1 , 3 , 8 <|sort_done|>]
              <|bind|> <|calc|> <|arg_r1|> <|calc_add|> <|arg_r2|> <|calc_eq|> [<|bind_go|> <|calc|> 1 <|calc_add|> 3 <|calc_eq|>] [4 <|calc_done|>]
              <|bind|> <|calc|> <|arg_r1|> <|calc_mul|> <|arg_last|> <|calc_eq|> [<|bind_go|> <|calc|> 4 <|calc_mul|> 4 <|calc_eq|>] [1 6 <|calc_done|>]
              The result is <|result|> [1 6 <|result_end|>] . <|end|>                                 [..]: forced
```

| token | meaning |
|---|---|
| `<\|arg_k\|>` (k = 1..8) | the k-th number of the latest user turn (a number: a maximal run of digit tokens) |
| `<\|arg_last\|>` | its last number |
| `<\|arg_all\|>`, `<\|arg_init\|>`, `<\|arg_tail\|>` | every number / all but the last / all but the first, joined by the destination's separator |
| `<\|arg_rk\|>` (k = 1..8), `<\|arg_rall\|>` | the k-th number / every number of the latest closed result span (a tool's answer, an echo) |
| `<\|bind_go\|>`, `<\|bind_err\|>` | reserved: forced at the skeleton's closer (valid / a reference to a number that is not there, an all-form into a tool without a separator, more than M = 12 slots (8 before M5), an opener that is not a destination's) |

References are resolved **as of the `<|bind|>`** (the latest user turn and the latest closed result before it), so
the model never retypes a number: it points at the question's k-th number or the previous tool's answer, and in a
chain the factor is `<|arg_last|>` whatever the list's length (the #356 class: 18 × 31 for 18 × 27 cannot happen,
there is no 31 to retype). Every digit in the forced call, literal or expanded, is written in the destination tool's
own alphabet (a literal in another tool's digits, or the base tokenizer's, is translated), so a skeleton is valid for
any destination with a call syntax (`bind.CLOSERS` / `OPENERS`: calc, sort, big, spell, vm).

**The net** (`toolnet.tern`; 47 + 3G heads, 88 levels at K = M = 8): the latest `<|user|>` / `<|end|>` and the result
groups' opens / closes / breaks (the echo's declarations: in a span, inside a quoting span, the anchor); digit runs
by hard attention (the offset in a run from the latest non-digit; a run's index along a bounded chain of abs heads,
the k-th run after the anchor being the successor of the (k−1)-th, as `find_net.tern` counts hits); per k the latest
digit of run k in a user turn / in a result span (its start and length), the counts; one abs head at the `<|bind|>`
reads all of it there; the skeleton's slots through M abs heads (code bits, reference flags, digit value, destination
flags), their lengths and prefix sums; at a live closer of an open skeleton `<|bind_go|>` or `<|bind_err|>`; expanding,
the slot at offset i and the digit at `start + d` through one abs head, written as `own[value]`. A skeleton dies at a
token that is not a skeleton token (a word): nothing is forced and the call runs as written; a `<|bind|>` or closer
inside a quoting span (a file read back, an echo, a page) is quoted and the net is silent. **Silence** is proved when
the file loads (`and_off`, `gated`, `not_fired`, `past_end`, `one_case`: every case bit is an AND with a phase bit,
at most one case fires, past the expansion every copy case is 0). Priority 0.7: after the copying tools and the
filesystem, before every destination (its `<|bind_go|>` wins over the destination's error at the skeleton's closer).

**Checked** (`tests/test_tfs_bind.py`): the examples above, errors, a dead skeleton, quoted skeletons (a stored text
holding one, read back and echoed), 8 random sessions over the filesystem, the calculator, the list tool, the echo
and bind (user turns with numbers in either tool's digits, skeletons with every reference kind, literal calls, files
holding skeletons): **every position the composite spec's token or exactly silent**, every head the output reads
exact where it fires, the incremental decoder equal to the teacher-forced forward.

**The data.** `tfs/tooleval.py` generates every case with its skeletons (`Case.skeletons`), `teacher_reply(bind=True)`
writes them (the net forces the calls), and `write_data` makes SFT sets in either format from the same seed, so a
literal arm and a bind arm see the same questions.

## Results

### M2: operand binding on a toy (literal operands vs references)

One toy, two formats. A d128 L4 hybrid (the toy word-level tokenizer of `tooleval tokenizer`: the question words,
numbers in the tools' own digit tokens), a 200k-token tool-free base, merged with calc, sort, echo and bind (V 325:
256 + 19 + 23 + 3 + 24), then fine-tuned **from the same merged step, on the same 12,000 sessions (seed 0: the same
questions), with the same budget**, in two formats written by `tooleval data`: *literal* (the teacher writes every
operand's digits into the call, then `The result is <|result|> ..`) and *references* (`--bind`: the teacher writes
the skeletons, the net forces the call). Scored by `tooleval score` on 300 held-out cases (seed 7; every operand
pair / list of the training set excluded; 20 per family; the reference decoder with the nets; CPU, 2 threads).

| arm | tokens | masked val loss | call exact | answer right | both | forced = spec |
|---|---|---|---|---|---|---|
| literal operands | 600k | 1.218 | **0.0%** [0.0, 1.3] | 0.0% [0.0, 1.3] | 0.0% | 100% (4,117) |
| references (bind) | 600k | 0.153 | **97.3%** [94.8, 98.6] | 97.3% [94.8, 98.6] | 97.3% | 100% (9,584) |

Per family with references: the calculator 80 / 80, the list tool 159 / 160, **`chain.sort_add_mul` (the #356
class: sort the list, add the two smallest, multiply the sum by the question's last number) 20 / 20**,
`chain.sort_min_calc` 18 / 20, `chain.calc_calc` 15 / 20. All 8 misses are `tool_input`: a wrong *operator* (the
first call of a two-call chain written with `<|calc_add|>` where the question said −), or a wrong *reference*
(`<|arg_init|>` where `<|arg_all|>` was meant, a two-number list losing its last number); never a wrong digit: no
digit is written by the model. The literal arm at this budget writes well-formed calls (and restates through the echo) with operands that are
not the question's (`<|calc|> 3 8 4 <|calc_add|> 4 <|calc_eq|>` for 7532 + ...): the copying of digits is what it
has not learned, and it is exactly the work the bind tool removes.

A second round with five times the budget (3M tokens per arm, 549 s / 749 s on 2 CPU threads; the same data,
the same held-out cases) tells whether the literal arm catches up:

| arm | tokens | call exact | answer right | both | chains (60 cases) | errors |
|---|---|---|---|---|---|---|
| literal operands | 3M | 34.0% [28.9, 39.5] | 42.0% [36.6, 47.7] | 34.0% [28.9, 39.5] | **0 / 60** | 174 `tool_input` |
| references (bind) | 3M | **100.0%** [98.7, 100.0] | 100.0% [98.7, 100.0] | 100.0% [98.7, 100.0] | **60 / 60** | none |

At 3M tokens the literal arm copies single operands a third of the time and no chain at all (0 / 60: the second
call's operand is the first call's result, which it must retype from the context, and the factor is the question's
last number); the reference arm is perfect on the same 300 cases, chains included. The toy is small (d128 L4, a
200k-token base) and the task is the toy's, but the comparison is controlled (same step, data, budget, cases), and
the gap is the operand copying itself. Every forced token in every run was the spec's (4,117 / 9,584 / 4,587 / 9,589
checked).

### M3: the base, frozen (language suites)

The two candidates, scored with the provider line's frozen language suites (`build/stage1/retention_v3`: 122
windows x 512 targets over chat, cosmopedia, europarl, fineweb-edu, gutenberg, math, pile, python, weighted;
`assistant_validation_v1`: 128 windows, the assistant targets only; the same compiled `evaluate retention-eval`
binary; RAW896's numbers reproduce the documented ones bit for bit, losses sha256 4b49c78f...):

| checkpoint | retention CE (weighted) | assistant CE |
|---|---|---|
| RAW896 `runs/stage1-local-native-20261108-v3/step_00896` | 3.2045 | 1.9940 |
| next6 final `runs/next6/step_317449` | **3.1547** | **1.9366** |

The native fine-tunes cost 0.050 / 0.057 nats of language against the base they started from (the lineage's own
gate was a 0.03 increase per step, applied step by step; summed over the lineage it is past the gate).

**The held-out tool evaluation** (`tfs/tooleval_native.py`): 1,000 cases (`heldout(ts, 1000, seed=11)`: 66-67 per
family, 15 families, the three chain families included), **every operand pair and list of every training set
excluded** (`tooleval_native keys`: 13,515 pairs and 7,295 lists from RAW896's native corpus, the 44k curriculum, the
provider line's plans and its reserved sets, a superset of the diagnostic's 508 pairs and 223 lists), prompts
rendered as the native corpus renders them (`ternary.tokens.build_prompt`), greedy decoding, budget 256. Two runners
on the same cases: the **native Session2 runtime** (the compiled tool nets on Metal, 5-7 s per case) on the first 200,
and the **serve runner** (`hybrid_int_gen serve=1` with the tool specs on the host, 0.1 s per case) on all 1,000;
on the 200 cases both ran they agree on every case (`call_exact` 200 / 200, `answer_ok` 200 / 200; 199 / 200
replies token-identical, the one difference after a `<|big|>` call whose response the serve runner's Python spec
and the native runtime render differently, scored wrong by both), so the serve runner's 1,000-case numbers stand
for the native runtime's (80.0% [73.9, 85.0] on the 200 through the native runtime, 78.1% on the 1,000).

| RAW896, 1,000 held-out cases | n | call exact | answer right | both |
|---|---|---|---|---|
| all | 1000 | 78.4% [75.7, 80.8] | 78.6% [76.0, 81.0] | **78.1% [75.4, 80.6]** |
| single calls (calc.*, sort.*) | 802 | | | **96.0% [94.4, 97.2]** |
| chains (calc→calc, sort→add→mul, min/max→calc) | 198 | | | **5.6% [3.1, 9.7]** |
| calc.add / sub / mul / div | 67 each | 98.5 / 100 / 100 / 100% | | |
| sort.sort / desc / min / max / rev / uniq / kth / count | 66-67 each | 100 / 74.6 / 100 / 97.0 / 100 / 100 / 98.5 / 87.9% | | |
| chain.calc_calc | 66 | 16.7% [9.6, 27.4] | 19.7% | 16.7% |
| chain.sort_add_mul (the #356 class) | 66 | **0.0% [0.0, 5.5]** | 0.0% | 0.0% |
| chain.sort_min_calc | 66 | **0.0% [0.0, 5.5]** | 0.0% | 0.0% |

Every forced token was the spec's (6,772); 211 of the 219 misses are `tool_input` (the model called the wrong tool or
operation, or with the wrong operands: `<|sort_kth|>` for "sort the list, add the two smallest ...", `<|big_cmp|>` for
a two-step calculation, `<|sort|>` ascending for "sort descending"), 3 `no_result`. The single-call families are
what RAW896 was trained on (97%); the chains, phrased as a user would phrase them, are not solved (5.6%): with n = 66
per chain family the interval excludes anything above 5.5%, where the lineage's 8 frozen chains could not
distinguish 0 / 8 from 2 / 8.

**next6 final** has no tool tokens in its vocabulary (V = 177,147: the toolset's blocks begin at 177,147), so its
tool score is 0 by construction, and it needs the merge before any tool fine-tune. **The choice**: next6's final
checkpoint is better on both language suites by 0.05 nats, RAW896 carries 97% of the single-call behaviour and the
curriculum's token layouts. The tool gain of RAW896 is far outside noise (96.0% vs 0% on single calls), so by the
rule "default to next6's final if RAW896's tool gain is within noise" **the base is RAW896**: the M4 run starts from
`runs/stage1-local-native-20261108-v3/step_00896`, with its language cost (0.05 nats) as the thing to watch and the
next6 numbers above as the reference the gates compare against.

### M4: one SFT run from RAW896 with references and the echo

**The data** (`scripts/research_tools/unified_data.py`): the calculator, list-tool and chain families regenerated in
the unified format on RAW896's tokenizer (prompts rendered by `ternary.tokens.build_prompt` as the native corpus
renders them; the teacher writes the skeletons, the bind net forces the calls, the echo restates), 16,000 sessions of
1-3 turns with 15% small talk (`m4_data/tools`: train.bin + train.mask.bin, the mask 1 on the written tokens only,
keys.json for the held-out exclusions); the other groups of the 44k curriculum (`build/stage1/full_skill_curriculum_v1`:
spell, big, vm, fs, json, sha, dictionary, 28,000 documents) copied as they are (`m4_data/skills`), their token tapes
and masks already verified and free of retyped operands; RAW896's own language replay (`assistant_replay_v1`,
`general_replay_v1`, 2M tokens each). `sources=` shares 0.25 each (the tools set is 1.94M tokens, 374k of them targets; the kept curriculum groups 6.13M tokens, 1.30M targets).

**The base** (`scripts/research_tools/bind_step.py`): RAW896 with the bind block on 24 of its padding ids
(178609..178632: no vocabulary growth, the two-level head's groups unchanged; `tools.json` gains the bind entry,
`bind/` its net for V = 179,334 with the five destinations and 13 result groups, 84 heads, 120 levels; the tokenizer
names the 24 tokens). Staged with the data, the binaries and the gate scripts in `build/tools_unified/`
(`m4_base/step_00896`, `m4_data/`, `hybrid_int_train`, `hybrid_int_gen`, `heldout_exclusions.json`, `m4_train.sh`,
`m4_eval.sh`, `lang_ce.sh`).

**The trainer**: `examples/hybrid_int_train` built from this branch (main + commit 99bae31 of `kd-next6`: a `from=
.. from_opt=1` continuation keeps the trit update's peak lr from the source run's `sched.npy`, so E's update runs at
the strength RAW896's run ended with, not 10x it; `tests/test_hybrid_trit_e.py::test_from_continues_trit_peak`
passes here). The run:

```sh
hybrid_int_train train RUN from=m4_base/step_00896 from_opt=1 etrit=1 \
    sources=m4_data/tools:0.25,m4_data/skills:0.25,assistant_replay_v1/corpus:0.25,general_replay_v1/corpus:0.25 \
    data=m4_data/tools tokens=16000000 sched=wsd warmup_tokens=0 decay=0.5 lr=67109 eval_tokens=32768 etrit=1 batch=4 seq=512
```

(`build/tools_unified/m4_train.sh RUN 16000000`; TERN_DEVICE=gpu.) Batch 4 x 512 as RAW896's run (2,048 tokens per
step; RAW896's log: ~0.9 s per step on this GPU, ~2.2k tokens/s, so 16M tokens is ~2 h, well under the 24 h
limit); the kept egamma 0.000125 / etau 0.05 from `E.tset.txt`, lr 67109 = RAW896's peak, a WSD schedule with the
second half decaying to 0.1x; checkpoints every 10% of the steps; the masked loss (prompts and forced tokens are not
targets). 16M tokens sees the tool set about twice, the kept curriculum groups 0.65 times and the language replay twice.

**The gates** (`build/tools_unified/m4_eval.sh RUN/step_N OUT`): the 1,000 held-out cases of M3 through the serve
runner (the same seed and exclusions; RAW896: both 78.1% [75.4, 80.6], single calls 96.0%, chains 5.6%), and the
two language suites (RAW896: 3.2045 / 1.9940; the gate: +0.03 at most). The training run is the main session's; its
results go below when they are in.

**Run notes** (`runs/tools-unified-m4`, launched 2026-11-09 16:04, `m4_train.sh` at 16M tokens, `ckpt_every=400`,
under the memory guard): (1) the trainer refuses a `sources=` mix whose data dirs carry byte-different
`tokenizer.json` files: `general_replay_v1/corpus` has RAW896's original (the 24 bind ids still named
`<|skill_pad_N|>`), `m4_data/*` the bind-named one; the data dirs' tokenizers were renamed `tokenizer.bind.json` and
RAW896's original copied in as `tokenizer.json`. The ids are the same (the bind tokens sit on padding ids), so the
training is unaffected; `m4_eval.sh` copies the bind-named tokenizer from `m4_base/` beside a trained step, which is
what the scorer and the serve runner read. (2) The trainer's start dips free memory to 23-24% for ~15 s (GPU
buffers) before holding 33-37% with nothing else running, so the guard's floor had to be 20% (25% killed it at
startup). (3) The first launch died at step 400's val: `eval_tokens=65536` reads past `m4_data/tools/valid.bin`
(48,845 tokens; `tokfile load_u16: elements 97280..98306 outside the file`, the indices doubled because the reader
takes a uint32 file as u16 pairs) before any checkpoint was written; relaunched 16:10 with `eval_tokens=32768`
(the command above and `m4_train.sh` say so now; the first attempt's log is `runs/tools-unified-m4-attempt1.log`,
whose step-40 train loss 2.1728 is identical: the data path is deterministic). Speed 2.7-2.9k tokens/s (gmul 2-4 x
10^4 and a few saturations in the first steps), ~1.7 h for 16M tokens. (4) **A harness bug, found on step_00800**:
the bind block sits on former padding ids, and `padding.npy` (copied forward by the trainer into the run dir and
every step) still listed 178609..178632; the decoder (`hybrid_int_decode` `load_padding`) masks every id of that
file at the readout, so the model's argmax `<|bind|>` was masked and fell to the neighbouring unmasked id
(`<|define|>`, 178605): a 100-case serve eval scored 0 / 100 (every error `tool_input`) while the tools val loss was
0.021. With the 24 ids removed from `padding.npy` (the original kept as `padding.orig.npy`) the same 100 cases scored
100 / 100, chains 18 / 18. Fixed in three places: `scripts/research_tools/bind_step.py` writes the trimmed
`padding.npy` into the step and the run dir; `m4_eval.sh` runs `scripts/research_tools/trim_padding.py STEP` before
the eval (it also fixes the run dir); and `Toolset` now refuses a padding list that overlaps a tool block
(`tests/test_tfs_bind.py::test_padding_must_not_hold_a_tool_block`), so a `tools.json` with the overlap cannot be
loaded. The M2 toy never hit this (no `padding.npy`). The native Session2 package has the same mask as
`blocked_ranges.npy`; a bind-trained checkpoint through that runtime needs a package rebuilt with the bind net and
without those ids, which is why its evaluation here goes through the serve runner.

**Interim results** (the run stopped by the main session at step 2590 / 5.3M tokens; checkpoints 400..2400 kept in
`runs/tools-unified-m4`; gates by `m4_eval.sh` with the padding fix):

| checkpoint | tokens | held-out tools (both right, 1,000) | chains (198) | retention CE | assistant CE |
|---|---|---|---|---|---|
| RAW896 (the base) | 0 | 78.1% [75.4, 80.6] | 5.6% [3.1, 9.7] | 3.2045 | 1.9940 |
| step_00400 | 0.8M | 98.9% | | 3.2233 (+0.019) | 2.0168 (+0.023) |
| **step_00800** | 1.6M | **100.0%** [99.6, 100.0] (1000 / 1000) | **100%** (66 / 66 in each of the three) | 3.2294 (+0.025) | 2.0224 (+0.028) |
| step_01600 | 3.3M | (saturated) | | 3.2514 (+0.047, over the gate) | |
| step_02400 | 4.9M | (saturated) | | 3.2559 (+0.051, over the gate) | |

The tool evaluation saturates from step 400 (the same question templates as the training data, so this is the
in-template result: the model has learned to point, and the net binds), and the language CE drifts up monotonically
with steps: step_00800 is the last checkpoint inside both +0.03 gates. The main session is measuring the kept
curriculum groups' (spell / big / vm / fs / json / sha / dictionary) val loss per checkpoint and deciding on a short
second run (a lower lr with a decay); final numbers follow. Because the in-template set saturates, the held-out
evaluation gained an **out-of-template probe set** (`tooleval ... --probe`, `heldout(probe=True)`): paraphrased
question templates per family that no training record used (word problems, other operand orders, with the factor or
the count's argument first), the list written in four formats, longer operands and lists, and two **no-tool
families** (`notool.repeat`, `notool.first`: a question with numbers that needs no call; a call there is
over-calling and fails `call_exact`). The scorer is unchanged; the probe numbers of the checkpoints go here when
they are run.

### M5: task graphs, chains to 10 calls, the widened bind, thesaurus paraphrases, hold-outs that cannot saturate

M4's in-template evaluation saturated at step 400 because the training questions and the evaluation questions came
from the same handful of templates and the same three chain shapes. M5 replaces the tool data with **verified task
graphs** (`tfs/graphs.py`), widens the bind layout for long chains, paraphrases every graph from a reviewed thesaurus
table, and holds out what a model could otherwise memorise: graph shapes, synonym sets, frames, operands. The
self-call (`ask`) is implemented in the same generator but **off by default** (`ALL_SKILLS`; the actor work it belongs
to is on hold): a graph with an ask node writes the caller's `<|ask1|> QUESTION <|ask_end|>` and the sub-conversation
as a separate document at depth 1 (`<|ask_ctx1|>` after BOS) whose reply ends `Answer: N .` in the base digits (the
ask copy quotes every other tool's token, so echoed tool digits would be unreadable in the caller); the copied answer
is a result span like any tool's and later nodes reference its numbers with `<|arg_c{j}_{k}|>`. Nothing else in the
data format changes when ask graphs are switched on (`--skills calc,sort,big,vm,ask`); what the evaluation then
needs is the serve runner answering the sub-conversations (not written: the ServeRunner has no pager hook yet), and
the scorer already drops ask calls from `call_exact` (their prompt is the model's wording) and judges them through the
final value.

**Graphs** (`tfs/graphs.py random_graph`): 1..10 nodes in training (11..12 for the OOD probe), each a stated number
(`lit`: no call) or a call of calc (add / sub / mul / exact div), sort (the eight ops, lists of 2..5), big (add / sub /
mul, up to 11 digits), vm (the four programs: sum 1..n, n!, Fibonacci, gcd, written literally: their operands are
single digits), with arguments that are constants or **references**: number k of node j's result (`("ref", j, k)`), a
list element from an earlier result, the previous node's whole list (`("refall", j)`). Every node is evaluated by the
Python oracles (tfs/calc.py `OPS`, tfs/sort.py `result`, exact integers for big, the programs' meanings), only graphs
whose every node has a well-defined, in-range, non-negative intermediate result are kept, and **every document is
verified**: the result spans the toolset's specs force are read back (the bind spec's own span reading) and must
equal the oracle's values node by node (an AssertionError otherwise; the nets equal the specs on these streams:
`tests/test_tfs_graphs.py::test_nets_equal_specs_on_documents`). The generator budgets a question to at most KU = 16
digit runs and references only spans the layout names (J = 10), so the teacher can compile every graph it emits.

**The teacher** compiles the data flow to skeletons: a constant -> `<|arg_k|>` with k its digit run in the question
(a stated number, a list element, a vm operand all count; the question's runs are numbered as the net numbers them:
the real tokenizer puts a space token before every number, so adjacent numbers stay separate runs); number k of node
j -> `<|arg_c{j'}_{k}|>` with j' the node's result span (every call makes exactly one; stated numbers make none); the
previous list -> `<|arg_rall|>`; a list that is exactly the question's numbers / all but the last / all but the first
-> `<|arg_all|>` / `<|arg_init|>` / `<|arg_tail|>`, else element-wise (a five-element list is 11 slots, hence M = 12).
Then the restatement through the echo (`The result is <|result|> ... .`); a no-tool question (a stated number asked
back) gets the literal number and no call. The mask is 1 on the written tokens only.

**The widened bind** (`tfs/bind.py`, `examples/wire/bind_net.tern`; S = 72 on padding ids 178609..178680, the first
block's 24 ids and meanings unchanged so step_00800 stays valid): `<|arg_9|>..<|arg_16|>` (lo + 24..31) and
`<|arg_c{j}_{k}|>` for j = 1..10, k = 1..4 (lo + 32..71: number k of the j-th result span since the user turn, a
span being the digit runs between a tool group's latest open and its close, references resolved as of the `<|bind|>`);
M = 12 slots. The net for RAW896's toolset: 10,034 wires, 128 heads, 148 levels (5 destinations, 13 groups). Two
fixes came with it: the net copied an invalid skeleton's slots while i < P[M] after a `<|bind_go|>` copied by a
quoting tool (the spec has no expansion there; masked at M = 8 by the copier's priority, visible at M = 12: `sel` is
now gated by the validity bit), and the spec's latest-position reads are kept incrementally (same meaning, 100x
faster on long streams, which the generator needs). Open edge, not in the data: a turn with more than KU numbers
(the spec numbers the 17th run, the net's one-hot is KU wide; the generator never emits one).

**Paraphrases** (`tfs/paraphrase_table.json`, committed data): Datamuse `rel_syn` and `ml` candidates for every
operation's verbs and nouns, reviewed by hand: 21 operations, 142 accepted phrases (imperative and noun-phrase forms
that keep the operand order; e.g. "take {b} off {a}", "{a} increased by {b}", "line up {xs} biggest first"), 79
rejected with the reason kept ("impart: not arithmetic", "so: causal, not sequential"), frames (single question,
chain first / step / last, word problems per calculator op, no-tool, stated-number), 12 connectives, reference
wordings ("that", "the result of step two", "the third number of step one": steps by cardinal words and positions by
ordinal words, so no digit of a reference looks like an operand), list formats, ordinal words. Each graph renders in
tens of phrasings. **Hold-outs**, never in the training data: 15% of graph shapes at every length (the shape is the
node sequence with its data flow, without constants; `split_of` hashes it), 17 whole synonym sets (one phrase per op,
e.g. "tally {a} and {b}", "how many times {b} goes into {a}"), one frame per kind, two connectives, two reference
wordings, the list format "(a, b, c)", and fresh operands (no pair or list of the data's `keys.json`, nor of
`heldout_exclusions.json`, nor of an earlier case). Chain lengths are **not** held out: training covers 1..10 with the
long ones weighted up (lengths 7..10 are 44% of the graphs); the OOD probe at 11..12 is a separate family.

**The data** (`build/tools_unified/m5_data/graphs`, `uv run python -m tfs.graphs data --step m5_base/step_00896
--out ... --train 10000 --valid 300 --tokenizer-out RAW896/tokenizer.json`, 4 min): 10,000 graphs / 3.97M tokens /
716k target tokens (train), 300 / 122k / 21k (valid); per length 711 / 825 / 966 / 1041 / 1039 / 1089 / 1103 / 1073 /
1098 / 1055 graphs for lengths 1..10; calc in 6,963 graphs, sort 7,034, big 6,943, vm 7,745, a stated number in
2,594. The target share is 18% because the forced responses dominate the tape (a vm run's trace is ~8 tokens per
loop iteration, a bignum's rows two per operation), so the operand sizes are capped to keep a 10-call chain inside the
trainer's window (`VM_SUM` 20, `VM_FIB` 15, bignum add / sub below 10^9, mul below 10^5; a first cut at 99 / 29 /
10^12 / 10^6 had p50 471, p90 1,324, max 4,075 tokens and 46% of the documents over 512): document lengths p50 383,
p90 695, p99 966, max 1,327; 30% over 512, none over 1,024. Beside the data: RAW896's original `tokenizer.json` (the
trainer refuses mixed sources whose tokenizer.json differ byte for byte, and M4's kept groups and the replay corpora
carry the original; the step's tokenizer with the 72 bind tokens named is `tokenizer.bind.json`). With M4's kept
curriculum groups (`m4_data/skills`, 6.13M tokens: spell, big, vm, fs, json, sha, dictionary) and the two replay
corpora (2M each) the suggested shares are graphs 0.3, skills 0.2, replay 0.25 + 0.25 (language 50%); `m5_train.sh
RUN TOKENS` has them (the main session sets the final shares, the window and runs it; M4's trainer binary). The
window: RAW896 was fine-tuned at T = 512 but its RoPE tables are YaRN for L = 8192 over T0 = 1024 (`rope.npy`
[1024, 8192], inherited from next6-l8), so a 1024 or 2048 window decodes and trains on tables the model already has
(the decoder reads them by default for any `tmax` up to L); 30% of the documents need more than 512.

**The evaluation set** (`m5_data/eval_cases.json`, `uv run python -m tfs.graphs eval --n 1200 --seed 31 --exclude
m5_data/graphs/keys.json --exclude heldout_exclusions.json`): 1,133 frozen cases with their prompts, expected calls
and values: 27 per chain length 1..10 in each of four families (`train_shape.train_phrasing` 270,
`heldout_shape.train_phrasing` 269, `train_shape.heldout_phrasing` 270, `heldout_shape.heldout_phrasing` 270) and
54 `ood_length` cases (lengths 11..12, training shapes and phrasings, clearly labelled OOD). Run with `uv run python
-m tfs.tooleval_native STEP --out DIR --graphs m5_data/eval_cases.json --budget 1280 --serve --binary hybrid_int_gen`
(`m5_eval.sh STEP OUT` adds M4's 1,000-case eval and the language suites; the serve decoder's context defaults to
the checkpoint's T = 512, too short for a chain's trace, so `--graphs` sets `tmax=` to the longest prompt plus the
budget rounded up to a multiple of 512, here 1,536: the eval prompts are 22..246 tokens, the teacher's replies p50
273, p90 579, max 1,037; `--tmax` / `--gen-opt rope=... yarn=...` override); the report gives answer-right and
calls-exact rates with Wilson 95% intervals per family and per chain length. The bar for M5: the held-out-shape and
held-out-phrasing families within a few points of the in-distribution family at every length, the OOD rows reported
separately; RAW896 and M4's step_00800 are the references to run first.

**The base** (`m5_base/step_00896`, `bind_step.py` on RAW896 with the 72-token block, padding 941 -> 869 ids,
trimmed `padding.npy`, the tokenizer naming the 72 tokens).

**Results** (the main session's runs; the graph set is `m5_data/eval_cases.json`, 1,133 cases, budget 1,280, tmax
1,536; "answers" is the final value right, "calls" every expected call exact):

| checkpoint | graphs: answers | graphs: calls exact | length 1 | M4 tools (1,000) | retention CE | assistant CE |
|---|---|---|---|---|---|---|
| RAW896 (the base) | 2.8% | 0.4% | 10.2% | 78.0% | 3.2045 | 1.9940 |
| M4 step_00800 (24-token block) | | | | 100.0% | 3.2294 | 2.0224 |
| M5 step_07813 (final, 16M tokens) | 17.0% [15.0, 19.3] | 7.9% [6.5, 9.7] | 63.0% | 44.0% [41.0, 47.1] (calls 44.3%, answers 51.5%) | 3.2226 (+0.018) | 1.9859 (-0.008) |
| M5 step_07813 on the M5b set | 16.2% | 6.2% | | | | |
| **M5b step_11719** (final, +24M from step_07813, the M5b set) | 35.3% [32.6, 38.1] | 23.9% [21.5, 26.5] | 90.7% | 100.0% | **3.3403 (+0.136, over the gate)** | **2.0757 (over the gate)** |
| M5b, any checkpoint | | | | | **none passes**: 3.2504 at step 1600, 3.3355 at 8800 | over 2.0240 from step 3200 |

M5's final checkpoint by family: train_shape.train_phrasing 20.0% / 11.1%, heldout_shape.train_phrasing 22.7% /
11.5% (the shape hold-out costs nothing), the two heldout_phrasing families 14.1% / 5.2% and 14.8% / 5.6% (the
phrasing hold-out costs 6-8 points), ood_length 0 / 0. By chain length (answers): 63% / 36% / 25% / 20% / 15% / 7% /
6% / 3% / 2% / 2% for lengths 1..10; calls exact 61% / 17% / 4% / 2% / 0. The graph validation loss fell 0.717 ->
0.395 and was still falling at the end. On M4's templated 1,000-case set M5 **regressed** to 44.0% both right (RAW896
78.0%, M4's step_00800 100%): the M4 templates ("What is {a} + {b} as an exact integer result?", "Sort ascending
{xs}.") were never in M5's data, so they were held-out phrasing for it. The language gates held (retention +0.018,
inside the +0.03 gate; the earlier checkpoints were at or below RAW896; assistant better).

**Failure modes of step_07813** (`scratchpad/failures.py` over `rows.json`: the model's calls as the nets ran them
against the teacher's, the first differing step; 1,133 cases, 88 right):

| first error | n | what |
|---|---|---|
| a valid but wrong call | 938 | the net expanded a well-formed skeleton that was not the teacher's |
| of which: sort list with the wrong element count | 220 | the model writes **4 elements whatever the list's length** (teacher 5 -> model 4: 54; 3 -> 4: 43; 2 -> 4: 38; 4 -> 5: 24): it does not count the list's numbers |
| wrong sort op | 113 | (desc for sort, min for max, ...) |
| wrong tool | 107 | calc for big and the reverse (both "add / multiply ... exactly"), sort for calc |
| vm operand digits wrong | 91 | the only literal digits in the protocol (the program's `set` / `dig` operands) are retyped wrong |
| wrong calc / big op | 86 | |
| wrong question slot (`<|arg_k|>` for another k) | 87 | mostly in long questions (16 numbers) |
| vm written for a bind call or the reverse | 105 | "add up every whole number from 1 to n" vs "add ..." |
| wrong vm program | 28 | |
| a result reference for a slot or the reverse | 60 | |
| `<|bind_err|>` (the net refused the skeleton) | 38 | and **after every bind_err the model leaves the protocol**: 241 of 241 errs are followed by literal tool tokens (`<|big_eq|>`, `<|sort_arg|> ...`), then text ("The second key is ..."), never by a new `<|bind|>` |
| spurious extra call after the right calls | 43 | 13 of them at length 1: the prior for "another call" (92.6% of the training documents have more than one) |
| stopped early / wrong restatement | 2 | |

The first error is at step 1 or 2 at **every** length (median 1-2, mean 1.2-1.9): the long chains fail on the same
first-step parsing the short ones fail on, not on depth; 302 replies never write `<|result|>` and 258 retype digits
in prose. "The second key is ..." is the answer frame of the kept curriculum's `dictionary.compare_known_and_missing`
family (1,330 of the 28,000 skills documents, `tfs/full_skill_curriculum.py`: "... The second key is absent."): the
graph data has no example of what follows an error, so the model falls back to the nearest frame it has seen after a
tool's error token.

**M5b recipe** (proposed from the above; the generator changes are small):
1. **More graphs, shorter**: 40,000 training graphs (12 min to generate) with the length weights turned round: lengths
   1 / 2 / 3 at 20 / 15 / 10% and 4..10 flat (~8% each). The first error is at step 1-2 whatever the length, so a
   10-call document carries little more signal per token than a 2-call one, and 1-2 call documents fix the "another
   call" prior (the spurious extra calls).
2. **Error recovery** in the teacher: with probability 0.15 per call, write a wrong skeleton first (a wrong slot, a
   missing element), let the net force `<|bind_err|>`, then the right skeleton; the wrong skeleton's tokens get mask
   0 (the context shows an error; the supervised continuation is the retry), the retry mask 1. And a tool-error
   family: a graph whose call the tool refuses (an inexact division) ends ` The tool reports an error.` as the M1
   teacher does, so an error has a learned continuation instead of the dictionary frame.
3. **One way to write a list**: element-wise only (drop the all-forms from the teacher; M = 12 holds five
   elements), and lists of 2..5 drawn so that every length is equally frequent per op; the element-count errors are
   the single largest mode. Longer term a slice reference (`<|arg_k..m|>`) would remove the counting altogether.
4. **vm**: single-digit operands only (sum 1..n, Fibonacci(n), n! for n <= 9, gcd of two digits), so the program's
   operand is one `set` with one digit: the retyped-digit mode (91) goes away and the program stays a template; or
   drop vm from the chains and keep it in the skills set (its value is the program-writing skill, not the chains).
5. **Phrasing**: keep the table (the phrasing hold-out costs 6-8 points, the shape hold-out nothing), but render
   each training graph in two phrasings (same graph, two documents) so an op's paraphrases are seen with the same
   data flow.
6. Keep the window at 1024, the shares, lr 33554; 24M tokens (the loss was still falling); the "done" decision is
   already supervised (the token after the last `<|..._done|>` is the written ` The` of the restatement, mask 1).

**Run notes**: (1) the serve decoder's context is the checkpoint's T = 512 unless `tmax=` says otherwise; the first
baseline eval failed at once ("the prompt (513 tokens) is longer than the context (512)"), hence `--graphs`'s
default tmax above. (2) An eval killed by the memory guard (SIGTERM to the Python parent) used to leave its
`hybrid_int_gen serve=1` child running (three orphans holding 1.2 GB each were found): `ServePolicy` now registers
every live serve process and closes them at exit and on SIGTERM / SIGINT (`quit`, then SIGTERM, then SIGKILL after a
short grace each; `tests/test_serve_cleanup.py`), so a killed eval takes its decoder with it. (3) The trainer refuses
mixed sources with byte-different `tokenizer.json` files, as in M4: the graph data carries RAW896's original and the
bind-named copy as `tokenizer.bind.json`. (4) The trainer takes the **first** occurrence of a `key=value` (a later
`lr=` is ignored, as `eval_tokens=` was in M4), so `m5_train.sh` / `m4_train.sh` put the extra arguments before the
defaults. (5) A checkpoint merged with the 24-token first block (M4's step_00800) is evaluated with **its own**
layout: `tools.json` now records the bind dims (`ku`, `j`, `kc`; an older entry is sized by its `S`:
`tfs/bind.py dims_for`), so its padding past the 24 ids is no overlap and the graph cases whose skeletons need
`<|arg_9+|>` or `<|arg_c|>` references simply fail for it (the model has no such tokens), which is the intended
baseline. The M5 run: `runs/tools-unified-m5`, launched 2026-11-09 20:23 at batch 2 x seq 1024, lr 33554 (half of
RAW896's peak), 16M tokens, decay 0.5, `ckpt_every=400`, ~2.3k tokens/s.

### M5b: the second data cut (from the failure modes), continued from step_07813

The recipe above, as built (`tfs/graphs.py`, commit 0de50ba9), with two decisions from the main session: lists are
written element-wise now and get a **list-span reference the net counts** as the first M5c item (below), and the vm
stays in the chains with single-digit operands (a vm program cannot be a bind destination: its `set` / `dig`
instructions take one digit each, and a reference expands to a whole number).

- Lengths: `LENGTH_W` 20 / 15 / 10% for 1 / 2 / 3 calls and 8% each for 4..10 (M5: 6 / 8 / 9% and 10..12%).
- Error recovery (`document(p_err=0.15)`): per bind call, with probability 0.15 a wrong skeleton first (one reference
  replaced by a slot past the question's numbers, or by a result reference to a span that does not exist yet), the
  net's `<|bind_err|>`, then the right skeleton; the wrong skeleton has mask 0 (the context shows an error, the
  supervised continuation is the retry), the retry mask 1. Not on a call that needs `<|arg_rall|>` / `<|arg_r{k}|>`:
  a refused skeleton's closer is itself a span open that never closes, so the latest-span references are dead until
  the next closed span (the spec's and the net's reading alike; `test_error_recovery_and_tool_error`).
- Tool errors (`error_graph`, 3% of the questions): an inexact division; the calculator answers `<|calc_err|>` and
  the reply is ` The tool reports an error.` with no `<|result|>` (M1's teacher form), so an error has a learned
  continuation instead of the dictionary family's frame.
- Lists: element-wise only (`<|arg_all|>` / `<|arg_init|>` / `<|arg_tail|>` stay in the layout, unused).
- vm: operands 1..9 (`graphs.PROGRAMS`: one `set` per operand, so the only digit the model writes is the operand;
  the jump targets are the shorter programs'; every run is verified against the oracle at generation).
- Two phrasings per graph (`write(copies=2)`): the same data flow in two wordings, consecutive documents.
- The M4 training templates (tfs/tooleval.py `TEMPLATES[0]`: "{a} + {b} as an exact integer result", "sort
  ascending {xs}", "count occurrences of {k} in {xs}", the chain frames "First calculate ...; then calculate that
  result ...") added to the table as accepted phrases and frames, never held out, so the templated 1,000-case eval
  stays a regression check; and 5% of the mix is M4's own templated bind + echo sessions (`m4_data/tools`), so
  single-call templated questions do not regress (shares: graphs 0.3, skills 0.15, M4 tools 0.05, replay 0.25 +
  0.25).
- 40,000 graphs (seed 20261111), valid 400; the evaluation set regenerated with the same generator as
  `m5_data/eval_cases_m5b.json` (1,200 requested, fresh against both data sets' keys and the M3 exclusions; the M5
  set `eval_cases.json` is kept for step_07813's numbers; `m5_eval.sh` takes `CASES=`), `m5_train.sh` takes
  `GRAPHS=` (default `m5_data/graphs_m5b`). The run: continued from `runs/tools-unified-m5/step_07813` (its language
  held and its graph loss was still falling; the new data differs only in its mix, the layout and tokenizer are the
  same, so there is no reason to restart from the base), same window / shares / lr, 24M tokens.

**The M5b data** (`m5_data/graphs_m5b`, 15 min): 40,000 graphs -> 79,838 documents (two phrasings each where
both compile), 20.3M tokens, 3.97M target tokens (19.5%); 32,534 error-recovery examples (0.41 per document),
3,150 tool-error questions; document lengths p50 211, p90 522, p99 692, max 941 tokens, 11% over 512, none over
1,024; graphs per length 20,432 / 11,720 / 7,578 / 5,888 / 6,292 / 6,132 / 5,841 / 5,650 / 5,349 / 4,956 for 1..10
(26 / 15 / 9 / 7 / 8 / 8 / 7 / 7 / 7 / 6%); calc in 47,475 documents, sort 44,267, big 42,995, vm 49,548, a stated
number in 17,479; valid 400 graphs / 798 documents / 203k tokens. RAW896's original `tokenizer.json` beside the data
(byte-equal to `m4_data/*`'s), the 72-token-named one as `tokenizer.bind.json`. The evaluation set
`eval_cases_m5b.json`: 1,133 cases (270 / 269 / 270 / 270 in the four families, 54 OOD), fresh against both data
sets' keys and the M3 exclusions. At the 0.3 share a 24M-token run sees 7.2M graph tokens, a third of the set.

**M5b results** (`runs/tools-unified-m5b`, 24M tokens continued from M5's step_07813 at batch 2 x seq 1024, lr 33554,
one guard kill and resume at step 2400; the M5b-set validation loss 0.324 -> 0.156). The final step_11719 on the M5b
set: 35.3% answers / 23.9% calls exact (M5's final on the same set: 16.2% / 6.2%); train_shape.train_phrasing 50.4%
/ 36.7%, heldout_shape.train_phrasing 52.8% / 37.9% (the shape hold-out still costs nothing), the two
heldout_phrasing families 19.3% / 11.1% and 24.4% / 14.8%, ood_length 7.4% / 0. By length (answers): 90.7 / 69.2 /
45.4 / 34.3 / 31.5 / 23.1 / 22.2 / 16.7 / 17.6 / 16.7% for 1..10; calls exact 90.7 / 64.5 / 37.0 / 25.9 / 18.5 /
6.5 / 7.4 / 0 / 0.9 / 0. M4's templated set is back at 100.0%. **The language gates failed**: retention 3.3403
(gate 3.2345; M5's final was 3.2226 after 16M tokens: the drift is superlinear in the SFT tokens), assistant 2.0757
(gate 2.0240); the main session is locating the last gate-passing checkpoint.

**The M5b checkpoint sweep** (the main session, language on every 1,600 steps, graphs on 3200 / 4800 / 6400): no
checkpoint passes the retention gate: step 1600 is already at 3.2504 (gate 3.2345, RAW896 3.2045), rising to
3.3355 by step 8800; the assistant CE crosses its gate (2.0240) at step 3200. Graphs on the M5b set at step 3200:
24.6% / 16.3% (length 1: 85.2%); 4800 and 6400 follow. The continuation at lr 33554 lost the gate within 1,600 steps
(3.3M tokens), so the next run lowers the per-token pressure (lr 16777 or 8388, the decay from the start, replay 60%)
and checks the language at 400-step checkpoints.

Failure modes of step_11719 (`scripts/research_tools/graph_failures.py`): 265 right; the first error moved from step
1-2 to step 2-3 (median 2 at lengths 3-5, 3 at 6-10, 4 at 11-12), so the chains fail one step later, not
differently. Of the 868 failures: a wrong question slot (`<|arg_k|>` for another k) 223 (big 78, sort 104, calc 41:
counting the question's numbers), wrong tool 135, wrong sort op 109, wrong calc / big op 80, a wrong result
reference (`<|arg_c|>`) 59 (+ 50 mixed), list element count 30 (was 220: the shorter lists and the element-wise
teacher), vm 38 (was 181: the single-digit operands), spurious extra call 16 (was 43), stopped early 2. The error
recovery took: after a `<|bind_err|>` the model writes `<|bind|>` again (40,261 of 40,559 times) and never leaves
the protocol (M5: never recovered, always prose), but it has no second idea: **307 replies loop on refused
skeletons** (3 or more; max 235 in one reply; 257 of them vary the skeleton, 50 repeat it) until the budget, so 409
replies write no `<|result|>`; only 5 replies with a refused skeleton ended right. The held-out phrasing is now the
gap: per length, train phrasing vs held-out phrasing is 100 vs 81% at 1 call, 98 vs 41% at 2, 67 vs 24% at 3, 56 vs
13% at 4, then 22-41% vs 4-13% (`scripts/research_tools/graph_holdout_phrasing.py`). It opens at two calls, where
the held-out **chain scaffolding** enters (every held-out multi-step question carries them): the connectives "with
that in hand" / "subsequently" (11-12% right), the reference wordings "the outcome of step two" (11%), "that
answer" (13%), "the {k} entry of what step {j} gave" (4.7%), the frames "Begin with {np}." (15%), "{C}, take
{np}." (12%), "We begin with {np}." (12%), the list format "(a, b, c)" (13%); at one call the held-out op synonyms
mostly work (the held-out "I need {np}." frame 86%), with two collisions: "tally {a} and {b}" 0 / 36 (the training
data has "tally the {k}s in {xs}" for sort.count, so the model counts), "{xs} back to front" 4 / 99 (reversal
never named that way). The model has learned the scaffolding words, not their role: 12 connectives with 2 held
out, 6 reference wordings with 1 held out are too few to generalise from.

**Next run, proposal** (language inside the gate, the graphs still improving):
1. The drift grows faster than linearly with the SFT tokens on the same mix, so the lever is the per-token pressure,
   not the length: lr 16777 (half of M5b's, a quarter of RAW896's peak) with the WSD decay from the start
   (`decay=1.0`), and the language replay at 60% (graphs 0.25, M4 skills 0.10, M4 tools 0.05, assistant 0.30,
   general 0.30); 12M tokens; from M5's step_07813 (its language held at +0.018). The M5b-set loss fell 0.324 -> 0.156
   over 24M, most of it early (the main session's intermediate checkpoints say where); the gate-passing M5b
   checkpoint is the fallback model and the comparison point.
2. Data (`graphs_m5c`, one generation): (a) more scaffolding paraphrases: 20+ connectives, 12+ reference wordings
   per kind, 8+ chain frames per kind, hand-reviewed, the current hold-outs kept, so the role is learned from
   variety; (b) the error loop: the teacher's recovery examples get a second wrong skeleton before the right one at
   p = 0.3 of the error examples (a retry that differs), and a budget rule in the reply: after three refused skeletons
   the teacher writes ` The tool reports an error.` (p = 0.02 of the documents, on questions the model is thereby told
   to abandon), so a loop has a learned exit; (c) the collisions: "tally" dropped from calc.add, "back to front" kept
   held out but "reverse" paraphrases widened.
3. The M5c list-span references (`<|arg_list_k|>`, `<|arg_c{j}_list|>`): the list element-count mode is down to 30
   with the shorter lists, and the dominant counting error is now the scalar slot index (223), which a list reference
   does not touch. They are worth having (five-element lists will come back with longer questions) but they add 14
   tokens the model must learn from scratch and a net rebuild: **not in the language-fix run**; the run after it, with
   the slot-index problem addressed at the same time (a reference by the number's sentence, `<|arg_s{i}_{k}|>` = the
   k-th number of the i-th sentence of the question, which a net counts as it counts lists, so that a 16-number
   question needs no global count).

**M5c, first item: list-span references.** The largest M5 failure mode was counting: the model wrote four list
elements whatever the list had. The bind layout should give it a reference the net counts: `<|arg_list_k|>` = the
k-th list of the user turn (a maximal run of numbers whose gaps hold only list separators: the tokens of ",", ";",
"and", the brackets and the space token: a per-token SEPTOK feature, and at a run's start "every token since the
previous run was a separator" is the latest-flag comparison `latest(non-separator, non-digit) < latest(digit)`; a
list index chain like the run index chain), expanded as `<|arg_all|>` is but filtered to the list; and
`<|arg_c{j}_list|>` = every number of result span j (the C-reference machinery with the all-forms' walk). 14 new ids
from the padding (k = 1..4, j = 1..10), the first blocks unchanged; theorems and net == spec tests as for the second
block. A two-number calculator phrase ("add 3 and 4") is a two-element list by that rule, which is harmless: list
references are only compiled for list operands, and the teacher numbers the lists by running the spec's rule on the
prompt tokens, so it cannot disagree with the net.

### M5c: the scaffolding widened, the error loop's exit (data for the language-fix run)

From M5b's two findings (the held-out phrasing gap opens at two calls with the chain scaffolding; 307 replies loop
on refused skeletons): `tfs/paraphrase_table.json` widened by hand, hold-outs unchanged: 30 connectives (12 before),
reference wordings 20 / 16 / 13 for "that" / "step j" / "number k of step j" (8 / 6 / 4), chain frames 15 / 15 / 14
for first / step / last (5 / 7 / 6); "tally {a} and {b}" dropped from calc.add (it collided with sort.count's "tally
the {k}s in {xs}"), sort.rev widened (seven more wordings; "{xs} back to front" stays held out). The generator
(`document(p_double=0.3, p_giveup=0.02)`): in 30% of the error-recovery examples a second, different wrong skeleton
precedes the right one (a retry that differs); 2% of the documents refuse three distinct skeletons (mask 0) at their
first bind call and reply ` The tool reports an error.` (the loop's exit). The M5b evaluation set stays the
comparison point: the table change adds accepted (training) wordings and removes one held-out phrase; the 36 M5b
cases with "tally" stay in the set and are reported as before, so no M5c evaluation set is needed. Data:
`m5_data/graphs_m5c` (40,000 graphs, seed 20261112, two phrasings): 79,854 documents, 20.4M tokens, 3.88M target
tokens (19.0%); 48,682 error-recovery examples (0.61 per document, 30% of them with the second wrong skeleton),
3,027 give-up documents (three refusals, then the error sentence), 2,900 tool-error questions; document lengths p50
209, p90 529, p99 705, max 1,061 (one document over 1,024); graphs per length 19,736 / 12,146 / 7,902 / 6,234 /
6,040 / 5,954 / 5,780 / 5,754 / 5,329 / 4,979 for 1..10; calc in 47,858 documents, sort 44,387, big 43,047, vm
49,794, a stated number in 17,608; valid 400 graphs / 797 documents / 200k tokens; RAW896's original tokenizer
beside the data, the bind-named one as `tokenizer.bind.json`; `m5_train.sh GRAPHS=.../graphs_m5c`.

**The nets in the checkpoint package.** The Space port (docs/hf_space.md: the circuit runner in `decoder.c`,
bit-equal to tfs/circuit.py on every recorded stream, native == wasm == serve runner on its tool questions) found
that `m5_base/step_00896` held `bind/` alone: a native run's `native_bundle.json` points at a run directory without
per-tool net directories (the native Session2 package carries the nets as one tensor), `m5_eval.sh` links only the
directories that exist, so the gates ran on the Python specs (equal to the nets by the tests: the numbers stand);
and the echo net of `build/skills_native_next6/all_prepared/step_03973`, which the port borrowed for the other
tools, was declared without `<|bind_go|>` / `<|bind_err|>` and the dictionary's markers. `bind_step.py` now fills
the step (`fill_nets`; `--fill STEP NETS_STEP` for an existing one): the other tools' nets linked from a step whose
`tools.json` entries match (kind, lo, S, config: next6's prepared step for all but the filesystem, whose entry
differs, and the dictionary, which it lacks), the echo net exported afresh for this toolset's declaration, the
dictionary net exported, the rest listed; then `Toolset.load` checks every net. Done for `m5_base/step_00896`
(what `m5_eval.sh` links beside a trained step); the M5c checkpoint gets the same when it lands.

### M5d (design, not built): references the net counts locally

Two counting errors remain the model's: the question's k-th number (`<|arg_k|>`, the top M5b mode, 223) and a list's
elements (30 after the shorter lists, 220 before). Both are counts over the whole question that the circuit can do
instead. Design, for the block after the second one (new ids from the padding, the first 72 unchanged):

- `<|arg_s{i}_{k}|>`: the k-th number of the i-th **sentence** of the user turn, i = 1..S, k = 1..KS. A sentence
  boundary is a token of a SENT set (".", "?", "!", ";" when followed by a capital: the declaration lists the ids;
  the tokenizer's "." and "?" are single tokens) counted since `<|user|>` (a sentence index chain like the run index
  chain), and k counts the runs since the latest boundary (the run index chain re-anchored at a SENT token, as it is
  re-anchored at a span open). The model then points inside the sentence it is reading ("the second number of this
  sentence"), never across the question. The teacher numbers sentences and runs by the spec's rule on the prompt
  tokens. Token budget: S = 12 sentences x KS = 4 numbers = 48 ids.
- `<|arg_list_k|>`: the k-th list of the user turn, k = 1..4 (the rule: a maximal run of numbers whose gaps hold only
  LISTSEP tokens: ",", ";", "and", "[", "]", "(", ")", the space token), expanded as `<|arg_all|>` is but filtered to
  the list; and `<|arg_c{j}_list|>`, every number of result span j, j = 1..10: 14 ids. Element-wise stays available.
- In all 62 ids on the padding after 178680 (869 free), S = 134 for the bind block; the net gains a sentence index
  chain, a list index chain (two latest-flag comparisons per run start) and per-slot heads for the new reference
  kinds, as the second block gained the `cref` heads; theorems and net == spec tests as before; the teacher prefers
  sentence-local and list references wherever they apply and keeps `<|arg_k|>` for the rest. The model learns 62 new
  tokens from scratch, so this goes with a data cut of its own and a run from a gate-passing checkpoint, after the
  language-fix run.
