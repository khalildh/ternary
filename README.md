# ternary

**Experimental research.** Tern explores a programming language, integer language models,
compiled skills and actors, and volunteer browser training. Capabilities and device support vary;
this is not a production-ready assistant. Exact replay verifies a contribution’s computation,
while a separate held-out quality gate decides whether to keep a model update. Neither proves
broad capability or guarantees future improvement.

Try the [browser training experiment](https://train.loveofdoing.com/) and follow the
[research status](docs/research_status.md) for measured results and limitations.

Two connected projects, developed on one Apple Silicon Mac:

1. **tern**, a ternary-native programming language: balanced-ternary integers, trits and three-valued
   logic as first-class types, with a tree-walking interpreter and a native ARM64 compiler.
2. **Integer-only ternary language models**: transformers trained and run entirely in exact integer
   arithmetic (no floating point anywhere in training or inference), with ternary weights where it pays,
   written in tern and running on the Apple GPU.

Ternary here is an *abstraction on binary hardware*, not ternary hardware: balanced ternary (digits −1, 0,
+1) has no sign bit, negation flips every digit and rounding is truncation, and ternary-weight networks
replace multiplications with add / subtract / skip. Background and the original research plan:
[`ternary_project_brief.md`](ternary_project_brief.md).

## The language

```tern
let n = 0t+-0+          # balanced-ternary literal: 27 - 9 + 0 + 1 = 19
print(n)                # 19
let t: trit = '+'
print(-t)               # '-'  (negation flips a trit)
match 3 <=> 5 {         # three-way comparison returns a trit
    Lt => print("less")
    Eq => print("equal")
    Gt => print("greater")
}
print(true & unknown)   # unknown  (Kleene logic)
print(false & unknown)  # false
```

- **Types:** 40-trit balanced integers (in an int64 register), `trit`, `logic` (true / unknown / false),
  floats, the software numbers `tfloat` (m × 3^e), `rational` and `decimal`, strings, lists, records, sum
  types, maps and sets, packed trit vectors (`tvec`, NEON), tensors, with type inference and generics.
- **Runtime:** modules, a C FFI, tasks and channels, data-parallel loops on CPU cores and the Apple GPU,
  GPU kernels written in tern (compiled to Metal), a garbage collector.
- **Two implementations, one semantics:** the Python interpreter (`tern/interp.py`) defines the
  semantics; the compiler produces ARM64 code with identical output, checked by differential tests and a
  fuzzer. The compiler exists twice: in Python (`tern/compiler.py`, the reference) and **in tern itself**
  (`tern/tc/`, packaged as `ternc`, the default), byte-identical to the Python one. Linux ARM64 / x86-64
  targets and an NVIDIA (PTX) GPU backend are in progress.
- **Beyond the basics:** tensor logic (`equations { ... }`), adaptive `learn` blocks, proofs checked at
  parse time (`theorem` / `invariant`), a proved rewrite pass in the compiler.

```sh
uv run python -m tern prog.tern                  # interpret
uv run python -m tern.compiler prog.tern --run   # compile to ARM64 and run
uv run python -m tern.check prog.tern            # type-check with fix hints
```

Start with the [language reference](docs/LANGUAGE.md) (its Pitfalls section first: the syntax is not
Python's; every example in it is a test) and the [implementation notes](tern/README.md).

## The integer-only LLMs

A hybrid transformer whose training and inference are **bit-exact integer arithmetic**: the same integers
from the Python spec (`tern/intref*.py`), the interpreter, the compiled CPU path and the Apple GPU. Main
pieces:

- int8 weights with an int16 master, trained by an integer update rule; a **ternary embedding** (values in
  {−1, 0, +1} with per-row scales) trained latent-free; K / V stored as two-trit values; two-trit queries.
- An exact **integer softmax**, RoPE with YaRN tables for long context, and a **triadic FFN** (a bilinear
  "cube" over pairs of integer codes).
- **Next-token and masked block-diffusion** training in one model, with a block-diffusion sampler.
- A **3^11 = 177,147-token vocabulary** (token ids are 11 trits; single-digit numbers) read out by a
  **two-level head** (243 groups × 729 tokens) at ~1 % of the model's compute, its full distribution
  computed exactly group by group.
- Tools around it: exact function-preserving **growth** (`grow/`), fact editing in the FFN cubes
  (`edit/`), interpretability tools (`lens/`, an inspector UI and an MCP server), a benchmark suite
  (`bench/`, `tern/std/modelbench.tern`), a browser chat harness (`chat/`).

Models so far (d768, 12 layers, ~114M parameters plus the embedding): a base model pretrained on ~1.1B
tokens of web text, code, math, books and chat; chat / vision / long-context / reasoning fine-tunes;
pile5, a next-token + diffusion fine-tune on a 60M-token pile; and the current run, pile5 converted to the
3^11 tokenizer and trained on a 1.3B-token pile with self-correction, recall and search data. What is
decided and planned for the next model: [`docs/next_pretraining.md`](docs/next_pretraining.md); which
results are checked at scale and which are provisional: [`docs/research_status.md`](docs/research_status.md).

```sh
uv run python -m tern.compiler examples/hybrid_int_train.tern -o build/hybrid_int_train
./build/hybrid_int_train train runs/NAME data=data/DIR ...       # options: docs/integer_hybrid.md
uv run python -m chat --model runs/NAME/step_NNNNN               # chat in the browser (docs/chat.md)
uv run python -m bench.run runs/NAME/step_NNNNN                  # benchmark (docs/modelbench.md)
```

Docs: [integer hybrid](docs/integer_hybrid.md) · [diffusion](docs/diffusion.md) ·
[long context](docs/long_context.md) · [growth](docs/grow.md) · [data](docs/web_data.md) ·
[all docs](llms.txt).

## Side experiments

Gradient-free training (`evo/`), byte-level and trit-coded models (`bytelevel/`), HTM and triadic memory
(`htm/`, `triadic/`), [sparse associative-memory experiments](experiments/sparse_associative_memory/README.md),
energy-based models (`ebm/`, `tern/std/energy.tern`), sparse autoencoders (`sae/`),
merging ternary models (`mergelab/`), tern programs compiled into exact ternary-weight networks
(`examples/wire/`), a STARK prover for them (`wire_stark/`), and more: the layout is in
[`CLAUDE.md`](CLAUDE.md) and [`docs/organization.md`](docs/organization.md).

## Working in the repo

`uv` manages Python; `uv run pytest -q tests` runs the tests (`TERN_NO_GPU=1` off the GPU). Work lands
through pull requests ([`docs/merging.md`](docs/merging.md)). Large artifacts (`data/`, `runs/`, `build/`)
are git-ignored.

## License

Except where otherwise noted, original code and documentation in this repository are
licensed under the [Apache License 2.0](LICENSE). Third-party code retains its existing
licenses and notices. Datasets and separately distributed model artifacts are governed
by their own accompanying terms; this repository license does not replace them.
