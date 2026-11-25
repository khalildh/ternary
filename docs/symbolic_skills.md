# Symbolic skill graphs

The runnable prototype takes an explicit graph, checks it in Tern, removes
redundant pure work, executes both plans using the existing PR289 skill semantics,
and exports a verified graph-training example. The example computes `(6+7)*4`:
six calculator calls become three, both produce `52`.

```text
Original                         Optimized
a = add(6, 7)                    a = add(6, 7)
duplicate = add(6, 7)             double = mul(a, 2)
dead = mul(4, 9)                  answer = add(double, double)
double = mul(duplicate, 2)
same_double = mul(a, 2)
answer = add(double, same_double)
```

Run from the repository root, with its Python environment:

```sh
mkdir -p build
TERN_DEVICE=cpu TERN_NO_GPU=1 python -m tern.compiler \
  examples/symbolic_skills.tern -o build/symbolic_skills
OPENBLAS_NUM_THREADS=1 python -m tfs.symbolic_skills \
  examples/symbolic/pure.json build/symbolic-pure --optimizer build/symbolic_skills
OPENBLAS_NUM_THREADS=1 python -m tfs.symbolic_skills \
  examples/symbolic/effects.json build/symbolic-effects --optimizer build/symbolic_skills
pytest -q -n0 tests/test_symbolic_skills.py
```

Output directories must be new. Omitting `--optimizer` runs the same Tern source
through the interpreter. Neither path loads or trains a language model. These
commands do not use the GPU. The compiled optimizer is an ordinary native program;
it is not itself a graph compiled into neural weights.

## Contract and effects

The input is a closed graph with `nodes` and explicit `outputs`. Each node has
exactly `id`, `skill`, `op`, `args`, and `after`. IDs must be unique, references
must name earlier nodes, and `after` names explicit ordering dependencies. There
are at most 16 nodes and outputs, and literal lists contain 1–16 integers. No
variables, loops, unknown skills, arbitrary code, or user-supplied purity flags
are accepted. The Tern checker rejects duplicate object keys at every graph level.

Supported pure contracts reuse the existing `tfs.task_fuzz.oracle` semantics:

| Skill | Operations | Inputs / result |
|---|---|---|
| Calculator | add, sub, mul, div | two nonnegative integers below 10^8; integer or division-error value |
| Sort | sort, rev | integer list with elements 0–999; list |
| Sort | min, max, count | list and optional count target; integer |
| Local event sink | emit | integer/list payload; unchanged payload plus observable event |

Tern checks structure, types, supported contracts, and effect ordering. The adapter
checks concrete domains by executing **every original node**, even one subsequently
removed as dead. A negative calculator result is permitted as a final result but
cannot be fed to another calculator whose contract rejects negative operands.
Errors from division are data; an error passed to an incompatible downstream call
is rejected. No training example is written if validation or replay fails.

`event.emit` is a local ordered trace sink, not an actor runtime or real message
delivery. Every emission remains live; identical emissions are never merged. Each
emission after the first must include an `after` edge to the previous emission.
The effects example therefore retains two emissions of `52` in their original
order while reducing the pure calls. No disk, network, mailbox, clock, or
nondeterministic operation is silently classified as pure.

## What is verified

Common-subexpression elimination merges only identical known-pure operations with
identical rewritten arguments and explicit dependencies. It does not assume
commutativity. Dead-node elimination retains the transitive dependencies of every
requested output and every event. Surviving nodes keep their original order.

The original and optimized closed graph are independently replayed and their
ordered outputs and effect traces must match. This is executable validation of
each exported instance, backed by the restricted rewrite rules and tests. It is
not a machine-checked proof over arbitrary programs. The cost metric is executed
node count, not GPU latency or a globally minimal plan.

Each output contains:

- `report.json`: aliases, removed nodes, before/after executions, equivalence,
  cost, backend scope, source hashes, and optional native binary hash.
- `example.jsonl`: original graph, optimized target graph, expected outputs, and
  effect trace. This can supervise a model that proposes plans, but no model
  integration or training is performed here.
- `native_fixture.json` for pure single-output graphs: existing PR289 native
  calculator/sort calls and answers, with chosen calls/answers supervised and
  forced skill outputs masked. Both original and optimized call sequences are
  checked against the existing reference specifications. The request contains
  the original graph and the response executes its shorter equivalent plan.

The default native fixture uses the existing byte codec and is **not compatible
with the full model tokenizer**. It is explicitly labeled reference-only. Optional
`--compiled-cache PATH` invokes the existing PR289 compiled calc/sort exporter and
NumPy weight evaluator on both token traces; this can require more CPU/memory.
It still does not certify GPU execution and cannot admit effectful graphs. The
lightweight validation recorded for this prototype used the reference path,
not that optional compiled-weight path.

Next integrations would supply a model-generated graph to this checker, render
accepted examples with the real checkpoint tokenizer, and add actual effectful
skill contracts and runtime adapters. Actor mailboxes require explicit delivery,
cancellation and failure semantics; adding a generic `send` label alone would
not establish those guarantees.

## Retained IR and faster bulk results

If an exact skill's graph/IR was retained during compilation, it can also be run
symbolically. A direct graph executor can return a whole integer, list, or structured
result without emitting and reading each tool-protocol token. This removes that
particular serialization path; model planning, subsequent decisions, and prose
generation still need their own execution. Large tensor graphs can be faster on
a GPU than in a symbolic interpreter, so fewer nodes are not a universal speed claim.

This prototype reuses explicit source graphs. It does **not** decompile circuit
weights or extract an equivalent symbolic program from learned transformer weights.
Recovering lost IR, preserving stateful circuit semantics, and proving equivalence
to an arbitrary neural model are different tasks.

```sh
OPENBLAS_NUM_THREADS=1 python -m tfs.symbolic_bench build/symbolic-timing.json \
  --optimizer build/symbolic_skills --cases 8 --repeats 100
```

The benchmark checks nine graphs: the redundant demo and eight tasks from the
existing PR289 generator. It checks output equality, records input sizes and call
counts, and times original/optimized **Python reference execution** over five
rounds after ten warmups. Native Tern planning time includes subprocess overhead
and is reported separately. Reference token-fixture rendering is also timed,
including byte-codec serialization, validation, hashes and masks; it is not an
isolated measurement of token generation. Results are local observations and may
be affected by the concurrent training job.

An actual compiled-weight comparison remains unmeasured here. For a later CPU
correctness comparison, run the pure example CLI with `--compiled-cache PATH` to
certify both call traces against exported calculator/sort weights. A performance
comparison must then time those warmed evaluators separately from export/loading,
with the same tasks and result checks. A whole-model claim additionally needs
model-selected plans, real tokenization, provider effects, and end-to-end timing.
