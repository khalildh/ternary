# ternary

A ternary-native programming language (`tern`) and a latent-free ternary training method for
ternary-weight LLMs, on Apple Silicon. Background and goals: `ternary_project_brief.md`.

## Goals (2026-11)

Two main goals; prefer work that moves them, and connect side experiments to them where you can.

1. **A recursive self-improvement loop** ([docs/rsi.md](docs/rsi.md)): agents, and later the model, propose changes
   to the model and its trainer; a frozen judge the loop can't write keeps only wins beyond seed noise. Its
   boundaries are part of the goal, not obstacles to it: the judge outside the loop, fixed budgets, a person approves
   changes to the loop itself and any new circuit compiled into the model, full provenance, sandboxed proposals.
2. **Training over the web with groups of people on WebGPU** ([docs/crowd_training.md](docs/crowd_training.md),
   [docs/wasm.md](docs/wasm.md), [docs/prior_art_crowd.md](docs/prior_art_crowd.md)): volunteers open a link and
   train the integer hybrid in the browser; the coordinator merges rounds and verifies results by exact replay.
   Hosting, domains, tunnels and anything publicly reachable are the user's decision: coordinators bind to
   127.0.0.1 until the user says otherwise.

## Layout

- `tern/` — the language. `lexer.py` → `parser.py` (AST) → `interp.py` (tree-walking
  interpreter, the reference semantics) and `compiler.py` (type checker with let-polymorphism +
  ARM64 assembly codegen), C runtimes `rt.c` (core), `rt_gc.c` (GC), `rt_tvec.c` (trit vectors,
  NEON), `rt_numbers.c` (tfloat/rational/decimal bignums), `rt_std.c` (strings, files, math,
  random, time), `rt_conc.c` (tasks, channels), `rt_map.c` (maps, sets), `rt_par.c` / `rt_gpu_lang.m` (parallel loops on
  CPU / Metal), `rt_ffi.c`, `rt_metal.m` (GPU kernels' host functions), `rt_gpu_batch.m` (GPU batches),
  `rt_tensor_gpu.c` (`tgpu_*`: the GPU kernels on tensors), `rt_train.c`, `rt_int.c` (decode forward),
  `rt_int_step.c` / `rt_int_params.c` (trainer support), `rt_dp.c` (model and training kernels), `rt_x86.c` + `x86.py`
  (the x86-64 target: the compilers' ARM64 assembly translated, `docs/linux.md`), `rt_wasm.c` + `wasm.py` (WebAssembly,
  wasm64 via Emscripten (`--wasm32`: lowered to 32-bit for Safari / iPhones): the ARM64 assembly translated to C, `python -m tern.wasm prog.tern --run`, WebGPU int8 matmuls
  `wasm_webgpu.js`, `docs/wasm.md`); Python
  counterparts `stdlib.py`, `tasks.py`, `parallel.py`,
  `msl.py`, `ffi.py`, `modules.py` (imports), `datatypes.py` (user types), `maps.py`, `numbers.py`, `tvec.py`, `tensors.py`,
  `tensor.py` + `tensor_types.py` + `rt_tensor.c` (`tensor[dtype, rank]`),
  `tgpu.py`, `trainops.py`, `intops*.py`, `intref*.py` (the integer specs), `dp.py`, `storage.py` (.t5);
  `gpuk.py` / `gpuk_sim.py` / `gpuk_msl.py` / `gpuk_wgsl.py` (`gpu kernel`s: checker, the interpreter's simulation, Metal, WebGPU),
  `gpu/*.tern` (the runtime's GPU kernels written in tern, compiled to `metal/*_tern.metal`). `diagnostics.py` +
  `check.py`: error hints and the `tern.check` CLI. `tern/README.md`: implementation notes.
  `tc/*.tern`: the compiler written in tern (type checker + ARM64 codegen on the AST dump of `astdump.py`,
  byte-identical to `compiler.py -S`; `docs/selfhost.md` track 3, `tests/test_tc.py`), with its front end,
  assembler and linker; packaged as `ternc` (`tc/driver.tern`, the repository wrapper `ternc.py`, releases by
  `scripts/release.py`; `docs/ternc.md`).
  `std/modelbench.tern`: the model benchmark suite (`docs/modelbench.md`; adapters `examples/modelbench_*.tern`).
  `std/tlex.tern` + `std/tparse.tern`: the lexer and parser written in tern, the AST of `parser.py` as `sexpr` trees
  (`docs/selfhost.md` track 2; `examples/tparse_dump.tern`, `scripts/tparse_corpus.py`).
- `chat/` — browser chat harness over the integer ternary transformer (`uv run python -m chat --model m.npz`;
  `docs/chat.md`): server (it also serves lens/'s `/inspect` and `/api/...` routes), engine (backends: compiled /
  interpreted `examples/chat_int.tern`, or `examples/chat_attn.tern` for a triadic/train_memory.py attention run;
  numpy / MLX references), sampling, evals, client (`static/index.html`).
  Chat fine-tuning: `phase0/finetune_chat.py` (dialogue data: `phase0/chat_data.py`).
  Corpora: TinyStories (`phase0/data.py`, in `data/`) or web text (`phase0/web_data.py`: FineWeb-Edu in
  `data/fineweb-edu/`) or the mixed corpus (`phase0/mix_data.py`: web, code, math, books, chat in `data/mix/`); trainers take `--corpus` (tern trainers `corpus=`: `examples/corpus.tern`; `docs/web_data.md`).
- `lens/` — interpretability tools for the integer models, run through the chat engine: the inspector
  (`lens/inspector.py`, `lens/static/inspect.html`, `/inspect`: activations, dictionary features, attribution graphs),
  sparse dictionaries, attribution and neuron graphs, tuned lens, patching, DLA, neurons, heads and sinks, NLAs
  (`nla.py`, `nla_train.py`; MLX side in `nla/`), explanations, activation steering after Modulo (`steer.py`:
  vectors, the controller, `/api/steer`; `docs/steering.md`; compiled steering: `hybrid_int_gen.tern steer= start=`),
  the MCP server (`python -m lens.mcp_server`; in tern `lens/tern/mcp_server.tern`, run by `.mcp.json` through
  `scripts/mcp_tern.sh`). `lens/tern/`: the tools in tern: the hookable forward of the integer hybrid
  (`hybrid_forward.tern`, `hooks.tern`; Python wrapper `lens/tern_forward.py` `TernHybridRef`, bit-exact with
  `lens/patching.py` `HybridRef`; `docs/lens_tern.md`), the MCP server.
  Neuron-ID fingerprints as a memory index (top / bottom neuron IDs of the prefill, matched by overlap) on the HF
  95M model vs BM25 / MiniLM: `scripts/research_fingerprint/`, `docs/neuron_fingerprints.md`.
  `chat/<module>.py` are shims for the old paths (`python -m chat.<module>` still works).
- `docs/LANGUAGE.md` — the language reference (executable: tested by `tests/test_docs.py`).
  `llms.txt` indexes the docs for agents. `docs/integer_*.md`, `docs/data_parallel.md`: integer
  model / training kernels. `docs/diffusion.md`: the hybrid's diffusion mode (`mixed=`, attention masks).
  `docs/merging.md`: merge procedure.
- `examples/*.tern` — demo, concurrency, parallel loops, BitLinear, float and integer-only model
  forward passes, integer training (the trainer: `train_int_tensor.tern` / `int_tensor_trainer.tern` on the
  tensor ops of `int_tensor.tern`, `trit_update.tern`, `int_params.tern`).
- `phase0/`, `phase2/` — MLX training / export / cross-checks against the model (Python).
  `anomaly/` — ternary autoencoders as anomaly detectors (`docs/anomaly_detection.md`).
  `evo/` — gradient-free (ES, GA) training of ternary MLPs vs backprop (`docs/neuroevolution.md`;
  integer-only trit-ES in tern: `examples/evo_trit_es.tern`; integer RL, ES + population policy-gradient
  hybrid: `examples/evo_rl_hybrid.tern`, spec `evo/int_rl.py`; forward-only readout-credit training, Noise's
  "Boost" idea: `examples/evo_boost.tern`, reference `evo/boost.py`; all-trit deep stagewise version with a
  straight-through backprop baseline: `examples/evo_boost_deep.tern`, reference `evo/boost_deep.py`).
  `bytelevel/` — tokens vs byte patches vs trit-coded bytes, a JAX/CPU proxy (`docs/byte_level.md`; RePR
  `examples/trit_tree/` — a byte LM whose output is a grown tree of 3-way softmax choices (`docs/trit_tree.md`).
  patch representations as targets / tokenizer: `bytelevel/repr.py`).
  `htm/` — HTM (spatial pooler, temporal memory) with float / integer / ternary synapses (`docs/htm.md`).
  `examples/wire/` — tern programs as exact ternary-weight nets, no training (`docs/wire.md`); looped wire: tern step
  rules compiled into one looped trit-weight transformer block, Maze-Hard (`lower.tern`, `looped.tern`, `maze_*.tern`,
  `minsearch.tern`, `search_block.tern`; `docs/looped_wire.md`).
  Written digits (MNIST): written rules over exact features `examples/wire/digits.tern` + `digits_lib.tern`, trit nets
  decompiled on all 70,000 images (`digits_net.tern` features, `digits_pix.tern` pixels), a looped MLP
  `digits_loop.tern`, a looped cell rule that learns the flood fill `digits_fill.tern` (`docs/written_digits.md`).
  `examples/tensor_logic/` — tensor logic: `equations { ... }` (tensor equations, Prolog facts/rules/queries,
  backward chaining, sparse relations, `grad`; `tern/equations.py`, lowered at parse time to tensor builtins),
  `tern/std/tlogic.tern` (Tucker, embeddings); `docs/tensor_logic.md`, LANGUAGE.md §33.
  Adaptive code: `learn NAME { ... }` blocks (`tern/learn.py`, lowered at parse time; knobs read-only after),
  `tern/std/adapt.tern` (specs, knobs, learners: search / explore / gradient / anneal, fit with proofs),
  `tern/std/sym.tern` (expressions, normal forms over Z/3^40, proofs, a proof-checked rule database),
  `theorem` / `invariant` / `decreases` (proofs at parse time by `tern/std/prove.tern`, in tern; `tern/prove.py`:
  parsing, and the hand-over through `tern/inproc.py`; loops and recursion by induction, lists, linear
  inequalities), `TERN_RULES` (the compiler's proved rewrite pass over `tern/std/default.rules`:
  `tern/std/rulepass.tern`, driven by `tern/rules.py`; `TERN_RULES_MEASURE`: kept only when measured faster),
  `python -m tern.tune` /
  `tern.run` (`tern/tune.py`, `tern/run.py`: whole-program configuration chosen by measurement, `prog.tune.json`),
  `auto [gpu] parallel for` / `let s = auto gpu parallel sum ...` (`tern/autofor.py`, `tern/std/backend.tern`);
  `docs/adapt.md`, LANGUAGE.md §34, `examples/learn_demo.tern`, `examples/adapt_demo.tern`.
  `sae/` — TopK vs ternary-code sparse autoencoders on the integer hybrid's activations (`docs/sae.md`).
  `linear/` — fully linear attention (no softmax) from the repo's primitives: 1991 fast weights → delta rule → gated
  delta → triadic ternary keys, MQAR and TinyStories on JAX/CPU, the integer layer in tern `examples/linear_attn_int.tern`
  (spec `linear/intref.py`; `docs/linear_attention.md`).
  `bilinear/` — the triadic FFN as a bilinear form: input-free M_u = reshape(u^T C) SVDs, exact integer pair
  attribution, C's spectra, ablation validation, token atlas + `word` query, SAE/transcoder concept map
  (`python -m bilinear`, numpy CPU; `docs/bilinear.md`).
  Multi-token prediction heads, plain and Soft-MTP: `tern/intref_mtp.py` (spec), `examples/hybrid_int_mtp.tern` (CPU
  trainer, eval, greedy self-speculative acceptance; `docs/soft_mtp.md`).
  Unified training (one likelihood loss over static data and RL samples, Song et al. 2026): `sources=` (data dirs mixed
  by scheduled shares) in `hybrid_int_train`, rejection sampling into masked data dirs (`hybrid_int_gen tasks=`, the
  MaxRL target; `examples/maxrl.tern`), puzzles with oracle solutions (`examples/puzzles.tern`); `docs/unified_training.md`.
  Logit perturb-select-vote (Dufour et al. 2026): `hybrid_int_gen bias=` (a fixed random logit bias per row / member),
  `examples/psv.tern` (selection on val, majority vote); `docs/logit_psv.md`, `scripts/research_psv/`.
  `grow/` — exact, function-preserving growth of an integer hybrid checkpoint (more layers, wider FFN; `docs/grow.md`).
  Low-rank adapters on the integer hybrid: `lora=R` (`tern/intref_hybrid.py` `Trainer(lora=)`, `lora_*` in
  `examples/hybrid_int_model.tern`), `bake` (merge into the base); `docs/lora.md`, `scripts/research_lora/`.
  Energy-based models: `tern/std/energy.tern` (`import energy`: spin-1 units, exact integer energies; Hopfield
  memories, layered chains trained by equilibrium propagation / CHL / CD with the trit update), `ebm/` (numpy
  reference `ebm/ref.py`, RBM anomaly driver), `examples/energy_{hopfield,ep,rbm,digits}.tern`; `docs/energy.md`.
  The Interaction Calculus (superposition by optimal sharing: `&L{a b}`, dups, round-by-round net reduction with exact
  interaction counts): `tern/std/ic.tern` (`import ic`), spec `tern/ic_ref.py`, CLI `examples/ic_run.tern`, programs
  `examples/ic/`, benchmarks `examples/ic_bench.tern`; the deterministic GPU reducer (gpu kernels, race-free rounds,
  the same heap on every device) `tern/std/ic_gpu.tern` + `ic_kernels.tern` (`docs/ic.md`); in the language: `sup fn` and
  `sup [gpu] f(&{1, 2}, &{0..9})` (LANGUAGE.md §35; lowered at parse time by `tern/sup.py`, runtime `tern/std/sup.tern`; `sup find` for search); the CPU
  reducer in C `tern/rt_ic.c` (builtins `ic_reduce_native` / `ic_collapse_native`, interpreter twin `tern/ic_native.py`);
  first-order sup fns run as lanes (generated compiled tern over lane values, evaluated fused by `ic_lane_run`, or on
  decision diagrams that share equal values, `ic_mdd_run`: deep searches with bounded states), the rest as nets (`sup net` forces it).
  `sam/` — the Self-Assembling Motif (Liao et al. 2026: learning with no weight transport, four plastic pathways
  under one local rule) in tern, `examples/sam.tern`, numpy reference `sam/ref.py`; integer-only `examples/sam_int.tern` (spec `sam/intref.py`);
  HTM detectors `htm/sam_ae.py`; triadic memory `triadic/sam_mqar.py` (`docs/sam.md`, `docs/htm.md`).
  `lol/` — Library of Layers (Rahmani, McLeish et al. 2026: a router picks each window's next block from a shared library;
  strided windows, top-1 routing scaled by its probability, loss-free balancing, FiLM per depth, growing, path forcing)
  integer-only in tern `examples/lol_int.tern`, numpy spec `lol/intref.py`, backward vs JAX autodiff `lol/gradcheck.py`
  (`docs/lol.md`).
  `hit/` — Hierarchical Diffusion Transformer (Wu, Wang, Guo et al. 2026: pixel diffusion whose middle blocks run on learned
  groups of tokens: average-linkage merge tree, soft pooling / ungrouping, ratio loss) integer-only in tern
  `examples/hit_int.tern`, numpy spec `hit/intref.py`, grouping backward vs JAX autodiff `hit/gradcheck.py` (`docs/hit.md`).
  The always-on loop (awake / reflect / sleep on a merged toy, gates on a pinned judge, a hash-chained ledger): `tfs/loop.py`,
  `tfs/loop_judge.py`, `examples/tfs_loop_gate.tern`, `examples/tfs_loop_day.tern` (`docs/tfs_loop.md`).
  `edit/` — fact editing: writing facts into the triadic FFN cubes of the integer hybrid (`python -m edit`;
  `docs/fact_editing.md`, `docs/research_q4_fact_editing_v3.md`); sleep: edits consolidated into slots of a grown
  layer by distillation (`python -m edit.run_sleep`, `edit/sleep.py`; `docs/sleep.md`).
  `bench/` — one-command benchmark of integer hybrid checkpoints: modelbench + chat checks (`python -m bench.run`;
  `docs/modelbench.md`). `nla/` — the MLX side of the trained natural language autoencoder `lens/nla_train.py`
  (`docs/nla_train.md`; `uv sync --extra nla`).
  `mergelab/` — Q6, merging ternary forks (numpy; `docs/research_q6_ternary_merging.md`; tables in `mergelab/results/`).
  `crowd/` — crowd training: volunteers train over HTTP; coordinator `crowd/server.py` (status page), worker
  `examples/crowd_worker.tern`, model / merge / replay `examples/crowd_net.tern` + `crowd_tool.tern`, simulation
  `examples/crowd_sim.tern`; checkpoints by torrent (`crowd/torrent.py`, `crowd/torrent_fetch.sh`, WebTorrent on the
  status page), merging by groups (`crowd_tool sums / addsums / finish`), training in the browser (`/train`:
  `crowd/static/train.html`, the tool compiled to WebAssembly) (`docs/crowd_training.md`).
  `ecoc/` — ternary Golay codewords as error-correcting output codes on MNIST (`docs/golay_ecoc.md`).
  `wire_patch/` — a compiled, checked patch (an adder) inside the integer model (`docs/wire_patch.md`).
  `tfs/` — a filesystem compiled into exact ternary-weight layers beside the integer hybrid (qwenFS's idea, tables in
  attention): the net `examples/wire/fs_net.tern`, spec `tfs/ref.py`, runner `tfs/net.py`, merge (vocab growth)
  `tfs/merge.py`, tool-use SFT `tfs/sft.py`, eval `tfs/evaluate.py`, toy pipeline `tfs/toy.py`, disk images
  `tfs/disk.py`, chat backend + panel `tfs/chat.py` (`--fs-image`; per-user persistent memory `--fs-dir --fs-persist`; `docs/tfs.md`); exact delete (`<|fs_delete|>`, live
  heads); shared images (image tools and
  three-way merge in tern `examples/tfsimg.tern` + `tfs_image.tern`, merge on save `tfs/shared.py`, agents `tfs/agents.py`);
  the lens tools benchmarked on it `tfs/lensbench.py` (`docs/tfs_lens.md`); retrieval proofs (a committed image,
  certificates that the forced reads are its files' text) `examples/tfs_proof.tern` (`docs/tfs_proofs.md`). Compiled tools in general, several in one model
  (`tfs/tools.py`: blocks, arbiter, readout; `merge --tools calc,fs`), the in-weights calculator
  `examples/wire/calc_net.tern` on `examples/wire/toolnet.tern` (spec `tfs/calc.py`, runner `tfs/circuit.py`, SFT / eval
  `tfs/calc_sft.py`; `docs/tfs_tools.md`); the speller (letter count / spell / index, table from the tokenizer:
  `examples/wire/spell_net.tern`, `tfs/spell.py`, `tfs/spell_sft.py`; `docs/tfs_spell.md`); arithmetic on numbers of any length, digit-serial
  (`examples/wire/bignum_net.tern`, `tfs/bignum.py`, `tfs/bignum_sft.py`; `docs/tfs_bignum.md`); exact list operations
  (`examples/wire/sort_net.tern`, `tfs/sort.py`, `tfs/sort_sft.py`; `docs/tfs_sort.md`); an interpreter run
  step by step from the context (`examples/wire/vm_net.tern`, `tfs/vm.py`, `tfs/vm_sft.py`; `docs/tfs_vm.md`); sleep (hot files consolidated into the weights, `tfs/sleep.py`).
  Fetch (internet access): the net checks the URL against an allowlist compiled into it and copies the page the runtime
  pages in, `examples/wire/fetch_net.tern` (spec `tfs/fetch.py`, runtime `tfs/fetch_rt.py`, fetcher
  `examples/fetch_page.tern`, SFT `tfs/fetch_sft.py`; chat `--fetch-allow`, off by default; `docs/tfs_fetch.md`).
  Fetch v2 (the HTTP protocol in the net, the runtime a pipe): `examples/wire/fetch2_net.tern` (spec `tfs/fetch2.py`,
  runtime `tfs/fetch2_rt.py`, fuzz `tfs/fetch2_fuzz.py`, SFT `tfs/fetch2_sft.py`; `--tools fetch,fetch2`; `docs/tfs_fetch2.md`).
  Fetch v3 (a text-mode browser: HTML parsed by a state machine in token identity, numbered links, `<|follow|>`,
  paging, a navigation mask): `examples/wire/fetch3_net.tern` (spec `tfs/fetch3.py`, runtime `tfs/fetch3_rt.py`, fuzz
  `tfs/fetch3_fuzz.py`, toy site + SFT `tfs/fetch3_sft.py`; `--tools fetch3 --fetch-starts URL`; `docs/tfs_fetch3.md`).
  DNS in the net (the query, the answer's parse with compression pointers and CNAMEs, the address choice and the
  public-address check in the weights; UDP outside, a logged capability): `examples/wire/dns_net.tern` (spec + reference
  resolver `tfs/dns.py`, runtime `tfs/dns_rt.py` `DnsUdp` / `DnsPipe`, fuzz + stub server `tfs/dns_fuzz.py`, toy eval
  `tfs/dns_eval.py`; `--tools dns`, on only with a resolver; `docs/tfs_dns.md`).
  Self-calls (the model asks itself in a fresh conversation, the answer copied back; depth limit in the weights,
  budget in the runtime): `examples/wire/ask_net.tern` (spec `tfs/ask.py`, runtime `tfs/ask_rt.py`, SFT
  `tfs/ask_sft.py`; chat `--ask`, off by default; `docs/tfs_ask.md`).
  Agent messaging (a token-native wire format between merged models: `<|msg|> TO KIND BODY <|msg_end|>`, the
  allowlist and depth limit in the weights, replies copied fully quoted; signed spool transport, budgets, SHA-256 log):
  `examples/wire/msg_net.tern` (spec `tfs/msg.py`, runtime + transport `tfs/msg_rt.py`, SFT `tfs/msg_sft.py`, agents
  scored / demo `tfs/msg_eval.py`; chat `--msg-spool`, off by default; `docs/tfs_msg.md`).
  The echo (the model writes `<|result|>`, a net forces an exact copy of the latest tool result's answer span, declared
  per tool in `tfs/tools.py` `Span` / `SPANS`; first in priority): `examples/wire/echo_net.tern` (spec `tfs/echo.py`,
  `--tools echo`; the SFT drivers restate through it; `docs/tfs_echo.md`).
  In-forward I/O ops (a second I/O option: an abs head as a memory-mapped port served by a capability, `DiskRead` /
  `NetPipe`, in the same forward pass; hash-chained I/O log + replay, training guard; `decoder(io=)`, off by default):
  `tfs/io_ops.py`, `scripts/research_tfs_io/measure.py`; `docs/tfs_io_ops.md`.
  The protocol written as a standard: `docs/ttl_spec.md` (TTL, Token Transport Layer 0.1, draft; bridges to A2A / MCP).
  Masking tools (a grammar the model can't break: denied tokens B nb lower, allowed ones untouched): the JSON mask
  `examples/wire/json_net.tern` (spec + reference grammar `tfs/jsonmask.py`, SFT / eval `tfs/json_sft.py`; `docs/tfs_json.md`).
  `wire_stark/` — Rust STARK prover / verifier for wire-net evaluations (`docs/wire_stark.md`; `./bench.sh`).
  `tfs/reglu_kit/` — one interface for the recurrent ReGLU toy circuit: units (gates, ops, heads, FFN codes, cache, memory, registers), exact effects / attribution, screen + joint search (decisions in `kit.tern`), patch → per-tick proof, viewer on 127.0.0.1 (`python -m tfs.reglu_kit`; `docs/reglu_kit.md`).
  Learning in the ReGLU gates: one integer training step of a BitLinear layer (forward, CE gradient, backward, trit update + PRNG) as one recurrent ReGLU program, weights and update state as circuit state, bit-exact vs the spec and the tern trainer (`tfs/reglu_learn.py`, `examples/reglu_learn_ref.tern`, eval / proof export `tfs/reglu_learn_eval.py`, trace `tfs/reglu_learn_trace.py`; `docs/reglu_learn.md`).
  SHA-256 as wire circuits: one block per forward pass (`examples/wire/sha256_wire.tern`, CLI `sha256_net.tern`) and
  round-serial as a compiled tool (`examples/wire/sha_tool_net.tern`, spec `tfs/sha_tool.py`); STARK segments, the
  I/O log chain, TLS costs (`docs/wire_sha256.md`, `scripts/research_sha256/`).
  `tts/` + `examples/tts_*.tern` — a ternary voice: text-to-speech distilled from PiVo-1.4M (its ONNX graphs as the
  teacher and vocoder, `tts/teacher.py`; front end, ternary acoustic student and synthesis in tern; Whisper WER
  `tts/wer.py`; `docs/tts.md`).
  `static_embed/` + `examples/static_embed*.tern` — a ternary static embedder (a trit token table, weighted sum pooling)
  trained contrastively on GooAQ with the trit update, vs BM25 and the float static model (`docs/static_embed.md`).
  `lfm3/` — LFM3's architecture changes (gated short convs, gate, partial RoPE) in a float proxy, trained short and
  evaluated to 32x (`docs/lfm3.md`; the integer options it led to: `rope_glob=`, `gate=1`, `pbits=`, integer RoPE tables).
  `loops/` — looped layers with InfiLoop vs carry-last vs plain stacks, and an exact retrofit, small PyTorch proxies
  (`docs/infiloop.md`).
  `examples/fhe_cost.tern` — encrypted-inference cost model (CKKS bootstraps / TFHE ops), GPT-2 vs the integer hybrid
  (`docs/fhe_cost.md`).
  `fhe/` — one integer-hybrid block decoded under CKKS (OpenFHE, its own Python 3.10 env): `fhe/ref.py` (the float block),
  `fhe/ckks_block.py` (`docs/fhe_block.md`).
  `fuzz/findings/` — minimized reproducers saved by the differential fuzzer `python -m tern.fuzz` (`docs/fuzzing.md`).
- `ternary/` — shared Python code for the experiments and tools (paths, tokenizer, corpora), not the language (that's
  `tern/`, which imports nothing from it): `paths.py` (`ROOT`; `DATA` / `RUNS` / `BUILD`, the main checkout's when a
  worktree has none: use it instead of hardcoding `/Volumes/...`), `tokens.py` (the corpus tokenizer, chat
  rendering, prompts; `chat/prompts.py` re-exports it), `corpus.py` (the corpus layout, `--corpus`, `TokenStream`;
  `phase0/data.py` re-exports it). `docs/organization.md`: how the repo is organized and the planned moves.
- `scripts/` — `check.py` and tools run as scripts; `scripts/research*/`: one-off measurement scripts behind docs
  (`scripts/research_ct/`: the speedup-idea checks of `docs/research_ct_speedups.md`).
- `tests/` — pytest (parallel via xdist). `scripts/check.py` — pre-merge check.
  `benchmarks/history.jsonl` — check history (union merge driver).
- `data/`, `runs/`, `build/` — large local artifacts, git-ignored. **Never commit them.**

## Commands

```sh
uv run python -m tern prog.tern                  # interpret
uv run python -m tern.compiler prog.tern --run   # compile to ARM64 and run: with ternc (the compiler written in
                                                 # tern) on macOS arm64, as compiler.build() does; TERN_COMPILER=python
                                                 # (and -g) use compiler.py, the reference (docs/ternc.md)
uv run python -m tern.ternc prog.tern --run      # ternc itself (built once per source change into the main
                                                 # checkout's build/ternc-cache, shared by worktrees; -o, -S, -c)
uv run python -m tern.check prog.tern [--json]   # type-check with fix hints
uv run pytest -q tests                           # tests; TERN_GC_STRESS=1 for the GC stress run;
                                                 # TERN_NO_GPU=1: off the GPU (no Metal, no MLX; tests needing them skip)
uv run python scripts/check.py --no-history      # the merge check (CI runs it, on request; not on this Mac), tiered by what the branch changes: tern/
                                                 # (or --full) runs everything (a 5% GC-stress sample;
                                                 # --stress-all for runtime / codegen changes), other changes
                                                 # only the tests they reach (scripts/affected.py --why);
                                                 # --quick while iterating; --full-stress: GC-stress every test
perl -e 'alarm 60; exec @ARGV' ./prog            # cap the run time of compiled programs
```

Writing tern code: use the `tern` skill (`.claude/skills/tern/SKILL.md`) and read the Pitfalls
in `docs/LANGUAGE.md` first; the syntax is not Python's.

## Conventions

- **Write new code in tern, not Python**, wherever tern can do the job: programs, tools, model and
  training code, data processing, std modules. tern is self-hosting (`docs/selfhost.md`), and code
  written in it exercises the language and both compilers. Use Python only where tern can't, and say
  why in the commit message: pytest tests and their harness (`tests/`, `scripts/check.py`), MLX
  training and its experiments, Hugging Face / pyarrow data downloads, spawning processes (tern has
  no process builtin), and the reference implementations (`tern/*.py`, `intref*.py`) that tern is
  checked against. When something is missing from tern, prefer adding it to the language or to
  `tern/std` over working around it in Python.
- **Work lands through PRs, and agents land their own** (`docs/merging.md`). Work on your own branch
  (locally: a git worktree under `.claude/worktrees/`), commit with clear messages, and **push it**
  (`git push -u origin <branch>`) after committing: cloud containers are discarded and worktrees get
  cleaned up, and unpushed commits are lost. Then:
  1. Open a PR (`gh pr create`; a draft while iterating is fine). While iterating, run only quick targeted tests
     locally (`uv run pytest -q -n 4 tests/test_x.py`); never the full `scripts/check.py` on this shared Mac.
  2. When the work is finished, merge the latest `main` into the PR branch, resolve conflicts yourself, keeping
     both sides' features, and push.
  3. Run CI once on that final commit: `gh workflow run ci.yml --ref <branch>`, then `gh pr checks <n> --watch`.
     CI runs only on request (`.github/workflows/ci.yml`: `scripts/check.py`'s tiers on Linux ARM64, and on macOS
     the test files that need the Mac). Fix what fails; every push needs a new run. A failure that `main` already
     has is not yours: show that it fails on `main` too.
  4. Write in the PR anything CI couldn't cover (data/, checkpoints).
  5. Merge the PR into `main` yourself (`gh pr merge --merge`) only when that run's `ci-ok` is green and its
     commit is the PR's head commit. Never push to `main` directly.
- In a worktree without `data/`: `ln -s /Volumes/PRO-G40/Code/ternary/data data` (don't commit).
- A change to `tern/` (check.py's full tier) must pass CI's full tier; for the runtime, the collector or code
  generation also run the full check on the Mac: `gh workflow run full.yml --ref <branch>`. Other changes
  need the tests check.py selects for them (CI does this).
- The interpreter defines semantics; the compiler must produce identical output (differential
  tests, compiled with ternc by default; `compiler.compile_source` stays compiler.py's: ternc is checked against it). Language changes update `docs/LANGUAGE.md` (its examples are tests) and, for new
  error messages, the hint table in `tern/diagnostics.py`.
- The machine is shared (MLX training, other agents): cap long runs, expect noisy timings.

## What the experiments have shown (2026-11)

Lessons that should steer new work. Numbers and details live in the linked docs; before quoting any result, check
`docs/research_status.md`: many headlines are one seed or toy scale, and several small-scale wins reversed.

- **Don't overclaim the architecture.** The integer hybrid trains as well as its float twin but trails a matched
  transformer on TinyStories (`docs/modelbench.md`).
- **Exactness is the project's lever.** Training is bit-identical across Metal, CPU, wasm and WebGPU (NVIDIA, Apple),
  so run-to-run noise is zero, but seed noise isn't: judge changes over several seeds, on tokens and bits, not
  seconds. The integer softmax gives attention weights of exactly 0 and 1 once a score gap is large enough, so
  circuits compiled by `wire` (`docs/wire.md`) run exactly inside a model: the filesystem (`tfs/`) and the tools of
  `docs/tfs_tools.md`, proved silent outside their calls (so far only in the reference decoder on the toy model).
- **Converting open-weight models works by healing, not by conversion alone** (`docs/smollm_conversion.md`): distil
  from the float teacher (KL), with random Hadamard rotations before the quantizers. Measured in a float simulation
  only; watch contamination of the held-out text.
- **Crowd training** (`docs/crowd_training.md`): merge in λ space; reset momentum per job (`--momentum zero`); outer
  Nesterov didn't beat seed noise, so don't re-add it without a longer test; replay draws must be unpredictable
  (`secrets.SystemRandom`). WebGPU needs 32-lane subgroups; `--wasm32` has no GPU path (`docs/wasm.md`).
- **When training knowledge into the weights (sleep), keep the filesystem as the source of truth** (`docs/tfs.md`,
  "Sleep").
- **This Mac (M4 Pro, 24 GB): one heavy process at a time.** An MLX job beside a modelbench eval kernel-panicked it on
  2026-11-03. Cap MLX (`mx.set_memory_limit`, `set_cache_limit`) and stop jobs below 25% free memory. Under load
  check.py can hit its time caps: run the selected test files directly and say so. Known to flake under load (pass
  on rerun, on `main` too): `test_data_parallel::test_compiled_matches_interpreter_and_errors`,
  `test_crowd_llm::test_end_to_end_full`, `test_chat::test_compiled_equals_interpreter`, `test_mcp_tern::test_tern_compiled`.
