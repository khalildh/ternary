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

## Migration

1. (this PR) `tfs/tooleval.py`, `tfs/remote.py`, this page. Nothing in `tfs/` is rewritten; the provider and actor
   files stay for their receipts and tests.
2. **M2, operand binding**: a compiled argument-reference mechanism beside the echo (the model points at the k-th
   number of the question or at a prior result; a net forces the exact bytes into the call), its spec, net, silence
   theorems, tests; the SFT drivers and `teacher_reply` write references instead of retyped literals; measured with
   `tooleval` on a toy (before / after, the chain class).
3. **M3, the base**: freeze the lineage; score RAW896 and next6's final checkpoint on ≥ 1,000 held-out cases with the
   training sets' operands excluded, plus the language retention and assistant CE suites; pick the base by intervals.
4. **M4, one SFT run**: the 44k curriculum regenerated in the unified format (references + echo), trained once from
   the chosen base with real batches and a WSD schedule, the trit update's peak kept from the source run; gates: CE
   deltas < 0.03, the held-out evaluation with chains.

The results of each step are written below as they land.

## Results

(M2–M4: to be filled.)
