# Bounded sort and the complete frozen CALL chain

Version 3 extends the separate signed numeric CALL producer to lists of two
through five integers. It covers all eight frozen sort → add → multiply task
shapes. Version 2's three-item profile, completed receipts and failed attempts
remain intact. The numeric service still combines calculator and sort
capabilities; this is not capability-separated discovery.

## Compiled interface

The common schema is `sort(a:int,b:int,c?:int,d?:int,e?:int)`. Required fields
are `a,b`; optional fields must be contiguous. Values are 0–999. The decimal
digits and commas in the result must total at most eleven native output tokens.
The parser, schema checks, reply-size bound, native token construction, packet
bytes and capability-bound ticket transitions run through compiled circuits.
The host bridge transports the admitted bytes and authenticates the response.

The packet selects at most twenty U32 words and converts them to bytes once.
Supported sort bodies are at most 80 bytes. The stream permits 256 request
bytes while retaining the compiled 64-byte reply cap and 512-byte transport
budget. A five-word reply header plus eleven U32 output tokens is exactly
64 bytes. The previous calculator add/multiply packet format is unchanged.
Calculator inputs remain integers in 0–31.

The versioned producer has 25 state cells: activity, phase, cursor, operation,
ticket, actor, epoch, capability, five values, count and eleven reserved cells.
The runtime has two actors, eight logical call slots and a 1,024-position
context. The larger evaluation context accommodates the task prompt and the
frozen 512-token generation budget; it is not a padded training-example length.

Twenty-two focused compiled adapter/packet tests passed. They cover every
frozen list shape, exact request bytes, calculator compatibility, optional-field
gaps, operand bounds, reply overflow and invalid private state. Two additional
scoring regressions reject missing, overlapping, reordered or late call spans.

## Registered evaluation

The immutable study registration is
`08e5d25f6ee9d83779f20782abe9d80bc00e17e59f7fb7ded0d415897d959687`.
It retains workload plan
`6a051b54493702ed959bc51dd44a664426c6a31e5e56881e430d73f4f5112148`,
all eight original questions, and budgets of eight calls and 512 generated
tokens. The source, executables, exported circuits, deployment and input
arrays are pinned before execution.

There are three arms: supplied conformance with RAW896, autonomous RAW896,
and autonomous step_64 from the signed calculator training experiment. The
autonomous arms receive byte-identical prompts, nonces, limits and stop tokens,
use the same executable, and have no injected CALLs or fallback. All arms run
the full D768/L12/V179334 checkpoint on Apple M4 Pro Metal, with full-model and
service execution serialized under the existing exclusive GPU lease.

An autonomous pass requires exactly three matching signed requests and
authenticated protected replies: sort the original list, add its two smallest
values, and multiply that sum by the requested factor. Each later CALL must
begin after the preceding protected reply. The final policy answer must be
correct and precede the first committed chat boundary. A correct final reply
alone does not satisfy this test. The verifier also checks request scope,
ticket closure, protected arena boundaries, executable/checkpoint identity,
Metal execution and clean process termination.

All eight supplied conformance cases passed, covering 24 signed calls and
protected replies. Their CALL tokens and arithmetic operands were fixed
fixtures, so this result establishes runtime execution, not learned planning
or dynamic dependence on earlier results.

## Completed results

| Arm | Complete workflows | Signed service calls | Generated tokens | Time |
| --- | --- | --- | --- | --- |
| RAW896 supplied conformance | 8/8 | 24 | Supplied fixtures | 180.08 s |
| RAW896 autonomous | 0/8 | 0 | 3,603 | 1,014.83 s |
| Step_64 autonomous | 0/8 | 1 | 2,267 | 429.47 s |

All 24 guarded episodes completed with exit code zero, no resource stop and
no leftover owned/group processes. Those execution checks are separate from
workflow acceptance. Seven baseline cases exhausted their token budget; one
ended by repeating the question. Four candidate cases exhausted their budget
and four reached a chat boundary.

The candidate attempted the common CALL format but produced unknown tool
names, malformed or incomplete objects, and copied format placeholders. The
only admitted request was `calc(a=5,b=4,op=add)` in chain-06. Its authenticated
reply and final answer were `9`, but the requested task was to sort
`[2,4,5,8,1]`, add `1+2`, and multiply by `9` for `27`. A real, correctly
executed calculator call therefore still fails the three-step task.

The single-call calculator training did not demonstrate autonomous transfer to
this frozen workflow under the registered prompts and limits. It contained no
signed sort-chain examples. These eight cases do not establish general
inability or identify a single cause; they establish failure on this exact
matched evaluation. No prompt changes, retries, extra training or checkpoint
selection were performed in response to these results.

The portable receipt is
`docs/verification/model_call_chain_v3_20261109.json`. It binds checkpoint and
executable identities, all three arm receipts, each execution/guard digest,
signed frame/request digests and protected arena/ledger digests. Autonomous
entries also include termination state, bounded policy excerpts and trace
digests for inspecting the observed failures.

## Reproduction and artifacts

The artifact root is `build/stage1/model_call_sort_provider_v3`; study inputs,
raw traces and per-arm receipts are under its `chain_study` directory.

- `scripts/model_call_provider_prepare_v3.py` exports the separate profile.
- `examples/actor_model_call_provider_run_v3.tern` supplies conformance tokens.
- `examples/actor_model_provider_chat_loop_v3.tern` samples autonomous tokens.
- `scripts/model_call_provider_episode_v3.py` drives the bounded signed stream.
- `scripts/model_call_chain_v3.py` registers, runs and scores the fixed study.
- `scripts/model_call_chain_receipt_v3.py` publishes completed evidence.

For a new artifact root, compile the two entry points as `conformance` and
`open_loop`, then use `model_call_chain_v3 prepare --out ROOT`. Run and score
each arm with `run` / `score --arm teacher|raw|lab64 --out ROOT`. These commands
refuse existing registrations or receipts. They are not resume-in-place tools.

Step_64 remains an unpromoted laboratory checkpoint: its separate native
retention evaluation failed despite improved single-call calculator behavior
and passing language gates. This study performs no further training and does
not use frozen cases for checkpoint selection. See
`docs/model_call_diverse_training.md` for that training mix and its limitations.
