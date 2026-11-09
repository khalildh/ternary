# Signed CALL seed: two-update pilot

The pilot used the sealed 32-row signed provider dataset and the existing
individual-problem trainer. Its order, candidate path, optimizer settings and
evaluation thresholds were registered before training and fresh evaluation.
The registration SHA-256 is
`ec9a8ab966e591009649e0f611b0cb42b0a8a1c1fb937549d844f6f8ca269e73`.

Task order consumes all rows exactly once: update 1 has 16 rows and 2,068 input
positions; update 2 has 16 rows and 2,072 positions. Each row retains its own
124–132-position context, with the original masks. The 2,048-position accumulation
threshold, learning rate 67109 in Q32, seed 20261108 and carried RAW896 optimizer
are unchanged. There is no padding, packing, row dropping, or optimizer restart.
This is an initial learning experiment, not a 4,000-per-skill curriculum.

The full D768/L12/V179334 training run completed on Metal in 15.84 seconds. The
75 active SRM tensor counters and E-trit counter each advanced by two. The native
metadata records all 32 examples and 4,140 input positions. Batch mean losses
were 4.51485 and 3.91830 over 410 and 412 targets respectively; different examples
make these unsuitable as a before/after improvement estimate.

The candidate is `runs/stage1-signed-call-seed-pilot-v1/step_2`. Its signed-provider
descriptor identity is
`245ae000107300d40e03feef98b5526196e96416c79cfbf1c13bbbe1ef16937f`.
Only the checkpoint pin group changes relative to RAW896: tokenizer, schema,
circuits, composition, runtime, executable, bundle and call-manifest pins match.
RAW896 and the frozen assets are preserved.

The candidate was evaluated through the same `actor_model_provider.advance`
entry and fixed constraints on the four frozen remote-calculator prompts.
Like RAW896, it made zero remote calls and passed zero tasks, without injected
CALL tokens or fallback. Candidate-specific descriptors and guarded episode
receipts identify the tested checkpoint. `candidate_open_loop.json` corrects
the shared scorer's fixed RAW896 label without changing or deleting its original
output. This candidate is not promoted.

The unchanged language gates score retention CE 3.2025021884 (RAW896:
3.2045135484) and assistant CE 1.9948059917 (RAW896: 1.9940088939). Both pass the
frozen maximum delta of 0.03. The native VALID100 gate uses the original cases,
greedy Session2 runner, strict scoring, and thresholds of 58 correct answers,
67 exact call sequences, and 49 satisfying both. Archived RAW896 traces are used
only after the original runner proves forward-array and metadata equivalence.
The candidate scored 62 correct answers, 67 exact call sequences and 52 both,
against RAW896's 58/67/49. All five gates passed; remote CALL failure still
prevents promotion.

The failure follow-up is new TRAIN/development data, not tuning on these frozen
prompts. A separate plan (`model_call_diverse_v1`) was frozen before inspecting
the candidate's generated answers. It selects 16 new TRAIN pairs and eight new
development pairs, disjoint from every original seed and frozen/demo/baseline
pair. Four prompt formulations, four argument-key orders, both top-level JSON
orders, and two whitespace styles diversify the traces. Every proposed teacher
CALL passed the actual compiled parser before GPU replay. Development prompts
are never included in TRAIN.

Artifacts and source:

- `build/stage1/model_call_seed_pilot_v1`: registration, order, training guard,
  checkpoint inventory, candidate descriptor, remote evaluation and frozen gates.
- `scripts/model_call_seed_pilot.py`: registered training and frozen evaluation.
- `scripts/model_call_diverse.py`: separate TRAIN/development preparation,
  signed episode replay and origin-masked dataset sealing.

Only the one registered training pilot is authorized by this experiment. The
follow-up traces do not automatically start another training run or promote a
checkpoint. Numeric latent-history learning and general actor/browser capability
are outside these calculator and native VALID100 checks.

The archived open-loop entry stopped only on token 0, so some outputs continued
past the policy chat-end token. Rescoring the archived frozen traces at the first
committed chat boundary leaves both models at zero of four. Those traces and the
old executable remain intact. The new `actor_model_provider_chat_loop.tern`
stops at tokenizer-bound chat IDs 0–4 only for a committed, non-denied policy
token outside both native and common tools. It records the boundary explicitly.

Version 2 of the diversified plan keeps version 1's pairs, prompts and CALL JSON
unchanged, adds corrected termination and supervises one end token per teacher
answer. All 16 real signed teacher episodes completed. The sealed dataset has
471 targets including 16 chat ends; the native reader verified all 16 independent
rows. The eight matched development cases completed on RAW896 and seed2: both
made zero remote calls and passed zero tasks. Input bytes and executable match;
episode receipts bind each checkpoint, verify Metal execution, lease isolation,
guard completion and actual stop positions. These are development results.

A separately authorized follow-up registers 64 updates from RAW896's carried
optimizer: eight explicit passes over the 48 signed examples, interleaved with
128 distinct TRAIN language documents. All 512 visits retain independent exact
contexts. The complete order has 150,071 input positions and 101,838 targets,
ends on an optimizer boundary, and drops no rows. This follow-up preserves the
original frozen remote prompts and the language/native gates. Its final results
are recorded separately in `docs/model_call_diverse_training.md`; registration
alone is not evidence of learning.
