# Neural instruction reads and actor request generation

## Completed result

**Hybrid and discrete-only each achieved 192/192 complete successes at every
tested length: 2, 4, 5, 7, 8, 12 and 16 calls.** Each denominator is 64 cases
repeated across three graph-transition seeds, with one shared trained request
decoder. All 2,688 episodes completed successfully, including 20,736 compiled
skill calls across all ten operations.

All 23,424 explicit-state preservation checks passed, with zero cross-actor
attention violations. Requests, tool events, final filesystem, answers and
carried latent-state hashes match the original fixed-serializer baseline on
all 2,688 cases. Twenty-five targeted CPU tests passed: 23 runtime/recurrence
tests and two native gradient/optimizer parity tests.

The neural path therefore replaces the old instruction lookup and request
formatter successfully in this bounded supplied-program task. It does not
demonstrate an advantage for hybrid over discrete-only feedback, or jointly
trained natural-language planning. Primitive operation/argument combinations
may appear in training; the comparison holds out complete programs and lengths,
not every primitive combination.

## Architecture

The [previous latent/discrete integration](latent_actor_chains.md) used a Python
lookup and serializer after predicting a node. This follow-up replaces both
with neural computation. The runtime no longer indexes the selected instruction,
constructs `ASK ... GO`, checks the terminal node, or maps the final answer's
codebook in Python. All unforced root output tokens come from an autoregressive
integer model. The existing compiled actor controller still forces legitimate
copies and result delimiters, and the existing compiled tools execute requests.

```
latent graph query → shared neural transition → predicted node
       ↑                                         │
       │                         full operation / argument memories
       │                                         ↓
       │                             neural attention reads
       │                                         ↓
       │                        predicted operation + predicted argument
       │                                         ↓
       │                 trained neural request decoder ← actual last return
       │                                         ↓
       │                           generated actor protocol tokens
       │                                         ↓
       │                     compiled actors + learned child decoder + tools
       │                                         ↓
       └──── retain latent / reset from own node prediction every 2 steps
```

This remains a **composition of learned networks**, not joint training or export
of one monolithic recurrent block. The root graph vector is the latent state
carried across calls. The request decoder starts a fresh local cache each call;
it receives discrete neural field readouts, the actual scalar result and the
requested codebook. It does not directly consume the full root latent vector.
Both feedback
conditions use the same request and child decoder weights.

## Neural memory reads

The program is supplied as typed 128-entry operation and right-argument memories,
with the same fixed source-ID encoding as the graph experiment. Initialization
writes **all** instruction rows. At execution time the same pretrained integer
attention/triadic block performs two complete reads, with the predicted node as
its query. Each read's argmax supplies one field. There is no selected-row gather
or Python instruction dictionary lookup in this path.

The original lookup block was trained on graph successors. Here its predicted
values represent opcodes and arguments, including repeated values. Three frozen
checkpoints retrieve both fields correctly on **990/990 development instruction
reads**. Query/value routes and encodings remain supplied machinery, as in the
original structured graph experiment; this is not unrestricted text parsing.

The argument and opcode are tokenized into a six-token input along with the
actual previous return and desired codebook. This is input encoding, not output
serialization. The decoder generates the whole output without a grammar mask or
forced `ASK`/`PUBLISH` prefix. Malformed or out-of-vocabulary output fails; there
is no repair from the instruction table. A generic 16-token limit bounds request
generation, and the actor controller determines whether a child started or the
root halted.

## Training and the failed direct-table trial

First, a shared four-layer request decoder was initialized from the earlier
shared actor checkpoint. Its vocabulary expanded from 94 to 222 symbols for
node IDs. It saw entire shuffled token tables and a queried node, and trained
for 6,000 native CPU integer updates on 32,768 constructed examples from the
fuzzer's training programs. Only emitted request/finish tokens were supervised.
The final sampled loss was 0.2587, but free generation on 128 fresh development
contexts was only **32/128 exact** (19/96 requests and 13/32 finish responses).
Grammar and copying the actual scalar were easier than finding the right row.

The final architecture separates learned attention retrieval from protocol
generation. The request decoder continues from those weights with a fresh
optimizer for another 6,000 updates. This stage uses **4,096 examples per opcode
and finish operation: 45,056 examples**, with uniformly sampled scalar, argument
and codebook combinations. It learns from correct field inputs; evaluation uses
the neural reader's own predicted fields. These examples teach request syntax
and copying, not arithmetic or filesystem semantics. Some sampled argument
combinations would be refused by a tool; no tool executes during this training.

Both stages use integer initialization/quantized forward, integer backward and
SRM updates. The second stage uses physical context length 16. Paired rows are
duplicated to fit the existing native trainer interface: each batch of eight
contains four distinct sampled examples, each twice. Across the two stages,
there are 12,000 updates and **657,050 supervised token occurrences**.
The final sampled second-stage loss is approximately zero; its slight negative
value (-0.0000452) is fixed-point loss approximation, not negative exact NLL.

The final composed reader/decoder generates **128/128 complete development
outputs** correctly (96 requests, 32 finish responses). All development examples
use training-source programs with fresh layouts and scalar inputs. Held-out
actor chains are evaluated only after this architecture and checkpoint are fixed.

A retrospective matched-input control feeds the same neural retrieval outputs
to the decoder **before** its second training stage: it gets 47/128 (15/96
requests, 32/32 finish responses). Thus the 47→128 improvement on this probe
depends on the additional decoder training, not just providing easier inputs.

## Chain comparison and controls

The [results archive](results/neural_actor_requests/README.md) contains the full
held-out comparison, raw emitted requests, neural field predictions, actor/tool
events, filesystem states, training histories and checkpoint/source hashes.
Each condition uses 64 cases at each of 2/4/5/7/8/12/16 calls, repeated across
three graph-transition seeds. The same single trained request decoder and frozen
child decoder are shared. These are the existing actor benchmark cases, not a
new untouched benchmark. The graph core and compiled tool/controller weights
receive no new training.
Recorded wall times are descriptive: the three CPU evaluation processes run
concurrently, so this is not a controlled speed benchmark.

Success requires correct ordered requests and arguments, compiled results, final
filesystem, final answer and halt. No correct intermediate node or result is fed
back. Compiled calculator, two-element list operations, persistent in-model
filesystem and bounded VM programs are all included. This is a supplied-program
executor with unconditional control flow, not natural-language planning or
arbitrary submitted bytecode execution.

The actual root latent query persists across child calls. Discrete feedback
resets it every step; hybrid feedback resets it every two steps. Registers,
mailboxes, all decoder K/V caches and filesystem state remain separate and are
checked unchanged across neural transitions and request generation. The actual
child return supplies subsequent arguments. A 33-transition ceiling bounds failed
episodes; the host does not stop after counting the requested number of calls.

Causal development controls, each across 96 cases (32 per transition seed):

* Original memory: 96/96 exact generated requests.
* Change the selected operation and argument while retaining its address:
  96/96 outputs change to the newly specified request.
* Change an unrelated memory row: 96/96 outputs remain correct.
* Replace a nonterminal node's opcode with the finish opcode: 96/96 generated
  finish responses. Its node is still not the original marked terminal.

These controls support actual instruction dependence. Additional regression
tests verify that contradictory neural field logits are not corrected with a
memory lookup, malformed generated requests are not repaired, and early model
termination is honored. Native gradients and optimizer state match the Python
integer reference for the expanded vocabulary and four bucket sizes.

## Reproduce

Use the existing combined skill data, child checkpoint and three 128-node graph
checkpoints. Build the native trainer from `examples/shared_actor_train.tern`
using the existing `prepare_training` helper if its binary is absent.

```sh
export TERN_DEVICE=cpu TERN_NO_GPU=1 PYTHONPATH=build/step-loops-deps:.
python -m tfs.neural_request_head build --out build/neural-request-data
python -m tfs.neural_request_head init --out build/neural-request-init
TERN_THREADS=2 build/actor-boundary-native/train shared-actor-train \
  build/neural-request-data build/neural-request-init build/neural-request-trained-s0 6000 1
python -m tfs.neural_request_head build-payload --out build/neural-payload-data
python -m tfs.neural_request_head init --data build/neural-payload-data \
  --child build/neural-request-trained-s0/step_06000 --out build/neural-payload-init
TERN_THREADS=2 build/actor-boundary-native/train shared-actor-train \
  build/neural-payload-data build/neural-payload-init build/neural-payload-trained-s0 6000 1
for seed in 0 1 2; do
  python -m tfs.neural_request_head evaluate --payload-reader \
    --request build/neural-payload-trained-s0/step_06000 \
    --seeds "$seed" --count 64 --out "build/neural-actor-s${seed}"
done
python -m tfs.neural_request_controls --out build/neural-request-controls.json
```
