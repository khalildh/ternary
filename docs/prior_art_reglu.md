# Prior art: the recurrent ReGLU toy

*Search of 2026-11-11, for [the working paper](paper/recurrent_reglu.md).* The object is the toy merged in PR #395
(the squash of #374 → #394): a trained d128/L4 integer transformer, its actor runtime (spawn, region isolation,
return, depth limit), greedy decoding, the K/V cache and a compiled addition skill, all lowered into **one synchronous
sequential circuit**: a combinational program of 5,908,241 scalar gates `v = (Σ ±1·a) · ReLU(Σ ±1·b)` plus a state
vector of 42 tensors that is fed back as the next input, six microticks per token. The host copies the state
(narrowing each port to its dtype) and nothing else. It runs bit-exactly on four executors (packed CPU, incremental
CPU, Metal, WebAssembly).

Conventions as in [docs/prior_art.md](prior_art.md) and the [integer training paper](paper/integer_ternary_training.md):
**[V]** means the paper or page itself was opened (arXiv abstract page, ePrint page, the paper's HTML, or the project's
README) and its title, authors and date checked; claims about *content* beyond the abstract are marked where we read
the body. **[S]** means seen only in search-result snippets. **[V-mirror]** means the text was read from a mirror
copy, not the publisher's page. "We found nothing" means targeted searches returned nothing; it is not proof of
absence. Items marked **[V, prior_art.md]** were verified in the repository's earlier surveys and not re-opened.

## 1. Whole networks lowered to gates, LUTs or arithmetic circuits

| work | what it does | how this differs |
|---|---|---|
| FINN (Umuroglu et al., FPGA 2017) **[V]** | binarized nets compiled to streaming FPGA dataflow | feed-forward classifiers; a host drives inference; no recurrence or runtime inside |
| LogicNets (Umuroglu et al., arXiv 2020; FPL 2020) **[V]** | quantized neurons as truth tables, whole net as a LUT netlist, < 15 ns latency | the closest "net = circuit" equivalence; tiny feed-forward nets, LUT gates, no LM, no state machine |
| NullaNet (Nazemi, Pasandi, Pedram 2018) **[V]** | neurons realized as minimized Boolean logic, no parameter memory | same family as LogicNets; small classifiers |
| hls4ml (Duarte et al., JINST 2018) **[V]** | high-level synthesis of trained nets to FPGA, ~100 ns | synthesizable hardware for real; small feed-forward nets; ours is *not* synthesized |
| Differentiable logic gate networks (Petersen et al., NeurIPS 2022) **[V]**; recurrent DLGNs (Bührer et al., arXiv 2025) **[V]** | nets *trained* as networks of 2-input Boolean gates; RDDLGN adds recurrence, WMT'14 at 5.0 BLEU | trained gates vs our lowering of a trained integer transformer; RDDLGN is the closest "recurrent gate net for language", but it is a seq2seq model, not an LM with a runtime |
| XONN (Riazi et al., USENIX Security 2019) **[S]** | binarized nets evaluated as garbled circuits (XNOR is free) | cryptographic evaluation of a feed-forward net |
| zkCNN (Liu, Xie, Zhang, CCS 2021) **[V]**; zkLLM (Sun, Li, Zhang, CCS 2024) **[V]**: 13B in < 15 min, < 200 kB proofs; EZKL **[V]** (README: ONNX → Halo2 circuits, lookups for non-linearities **[S]**) | whole networks as arithmetic circuits for zero-knowledge proofs | far larger models. One forward pass is proved; the decoding loop, sampling and any agent runtime stay outside the circuit |
| TFHE programmable bootstrapping (Chillotti, Joye, Paillier, CSCML 2021) **[V]**; Concrete ML (Zama docs) **[V]** | quantized nets under FHE, non-linearities as encrypted table lookups | the circuit is a quantized forward pass; control stays on the client/server |
| Taalas HC1 (2026) **[S]** | Llama 3.1 8B weights in mask ROM on an ASIC, ~17k tokens/s (press coverage only) | real silicon at real scale. Whether the decoding loop is on chip is not stated in what we saw |

**Reading.** "A trained network *is* a circuit" is old and well developed (LogicNets, NullaNet, hls4ml, zkML, FHE), and
at far larger scale than ours. None of these, as far as we found, puts the *decoding loop and an agent runtime* inside
the circuit; they lower one forward pass.

## 2. Programs compiled into transformers / networks

| work | what it does | how this differs |
|---|---|---|
| RASP (Weiss, Goldberg, Yahav, ICML 2021) **[V]** | a language for transformer-encoder computation | a programming model, not a lowering of a trained model |
| Tracr (Lindner et al., NeurIPS 2023) **[V]** | compiles RASP into transformer weights | the compiled model is the whole model; no trained parts |
| Learning Transformer Programs (Friedman, Wettig, Chen, NeurIPS 2023) **[V]** | trains transformers that decompile to programs | the inverse direction |
| Looped Transformers as Programmable Computers (Giannou et al., 2023) **[V]** | a fixed-weight looped transformer executes an instruction set from its input | the closest "network in a loop as a computer": universal, constructed weights, a fixed number of layers looped. No trained model inside, float, not run at scale |
| ALTA (Shaw et al., TMLR 2025) **[V]** | compiler from a language with loops to (looped) transformer weights | as Tracr, with loops; analysis tool |
| Percepta, "Can LLMs be computers?" (Tzamos et al., 11 Mar 2026) **[V-mirror]** | a WebAssembly interpreter in the weights of a small transformer (d36, 7 layers); 2-D attention heads as convex-hull lookups; programs execute token by token "with no external round-trip" | the closest recent work. It is the converse: a computer embedded in a transformer's decoding. Ours embeds a trained transformer *and* its decoding loop and runtime in a circuit. It does not lower the model to gates |
| handwired (chenglou) **[V]** (README) | JavaScript → matmul + ReLU over float32, exact, no training | the direct inspiration of [wire](wire.md); float32, programs only |
| Neural Comprehension / CoNN (Weng et al., ICLR 2024) **[V]**, body read | Tracr-compiled modules beside an LM; outputs combined at the output by a **predefined** (rule-based) gate | compiled skill outside the backbone's layers; selection at the output |
| IGC (Dietz & Klakow, arXiv 2025) **[V]**, body read | a fixed, non-differentiable calculator inserted after **layer 1** of a frozen LLM; learned input/output mappings; no intermediate tokens | **the closest prior work for the mid-layer skill.** Ours: the skill and its input parsing are compiled (not learned); the backbone is trained to read a frozen result encoding; ours is a toy, IGC is a real LLM |
| Toolformer and tool-token protocols **[S]** | tools called through tokens, executed by the host | the token-mediated baseline of the toy is this pattern |

**Reading.** Compiling programs into weights is established (Tracr, ALTA, looped transformers, Percepta), and so is an
exact arithmetic module inside the forward pass (IGC; CoNN at the output). The toy's mid-layer skill is a small
instance of IGC's idea, with the parsing compiled too. Not new.

## 3. Agents, recursive self-calls, isolation

| work | what it does | how this differs |
|---|---|---|
| THREAD (Schroeder et al., 2024) **[V]** | an LM recursively spawns child threads that return only what the parent needs | the same protocol shape; children run by host code |
| APR, Learning Adaptive Parallel Reasoning (Pan et al., COLM 2025) **[V]**, body read | `spawn()` / `join()`; "each thread's context limited to the tokens passed to it by the parent"; children run by SGLang batching; trained end to end by RL | **the closest prior work for the actor protocol**: fresh child contexts, only returned tokens cross back. Its runtime is a serving framework; ours is in the circuit, serial, and the policy is supervised |
| Recursive Language Models (Zhang, Kraska, Khattab, 2025) **[V]** | the LM decomposes a long prompt and calls itself on parts through an environment | host REPL orchestration |
| Hogwild! Inference (Rodionov et al., NeurIPS 2025) **[V]** | parallel workers share one attention cache | the opposite isolation choice (shared, not private) |
| Block-Attention (Ma, Wang, Tian, ICLR 2025) **[V]**; Parallel Context Windows (Ratner et al., ACL 2023) **[V]** | blocks attended independently, positions re-encoded per block | the region mask with region-local RoPE is this mechanism; theirs is for prefill reuse, ours for isolation of actors in one flat cache |
| CaMeL (Debenedetti et al., 2025) **[V]** | privileged vs quarantined LLM, control/data-flow separation, capabilities | isolation as a security system around the model; ours is a numerical non-interference property inside one cache, tested, not a security claim |

We searched for a scheduler, actor controller or multi-agent runtime *compiled into the weights* or into the forward
graph of a model and **found nothing** (queries in §8). The protocol (spawn with a copied question, isolated child,
return of public tokens, depth limit) is APR/THREAD's; placing the controller in compiled weights is the part we did not
find.

## 4. Networks as synchronous sequential circuits; recurrent compiled execution

| work | what it does | how this differs |
|---|---|---|
| McCulloch–Pitts nets; Siegelmann & Sontag (JCSS 1995) **[S]** | synchronous nets of units updating from the previous state; Turing completeness (886 processors for a universal function) | the theory that a clocked net with state is a computer; ours is an engineering artifact of one bounded machine |
| Omlin & Giles (JACM 1996) **[S]** | constructing DFAs in second-order RNNs with stable state encodings | compiling a finite-state machine into a recurrent net: the controller half of our circuit is exactly this kind of object |
| Neural GPU (Kaiser & Sutskever, ICLR 2016) **[S]** | a convolutional GRU applied repeatedly, learns long addition | a recurrent state-to-state network, learned |
| Groq TSP (ISCA 2020) **[S]** | deterministic, statically scheduled processor with no reactive elements | deterministic execution in hardware, but control is a compiled instruction stream driven by the host, not part of the model |
| FlightLLM (FPGA 2024) **[S]**; TeLLMe (Qiao et al., 2025) **[V]**, ternary LLM on an edge FPGA, prefill + decode | LLM accelerators with on-chip decode | real hardware at real scale; the control is an accelerator's controller/instruction stream, the agent runtime is software |

We found **no work** that expresses a trained LM, its decoding loop (argmax, token write, cache writes, stop) and an
agent runtime as one combinational program plus registers, so that the host's only job is the register copy. The
pieces are old (synchronous nets, compiled FSMs, looped fixed-weight transformers); the composition is what we did not
find.

## 5. Incremental, event-driven evaluation

The incremental executor (only gates whose inputs changed are recomputed; 28.4 % of gates per microtick) is
event-driven / selective-trace logic simulation:

- **Ulrich, "Exclusive simulation of activity in digital networks", CACM 12(2), 1969** **[S]** (metadata pages only;
  the ACM page returned 403): simulate only the active part of a network, with an event queue.
- Levelized compiled-code simulation vs event-driven simulation (e.g. Barzilai et al., HSS, IEEE TCAD 1987) **[S]**,
  and compiled-code event-driven hybrids **[S]**; Verilator (cycle-based, compiled) **[S]**.
- Chandy & Misra (IEEE TSE 1979) **[S]** and Bryant (1977) **[S]**: conservative distributed discrete-event simulation,
  relevant to the "Metal is not incremental" limitation.
- Self-adjusting computation (Acar, Blelloch, Harper, POPL 2002) **[S]**: change propagation in programs.
- In neural nets: Delta Networks (Neil et al., 2016) **[V]** transmit only changes above a threshold (approximate);
  DeltaCNN (Parger et al., CVPR 2022) **[V]** propagates sparse frame differences through a CNN.

**Not new.** Ours is the textbook algorithm (a dirty bitmap over a topologically ordered netlist, propagate only on a
changed value). What is specific is the measurement: across microticks of a model-plus-runtime circuit, ~70 % of gates
recompute the same value, and the exactness is preserved because a gate with unchanged inputs is not re-evaluated
(unlike Delta Networks' thresholds).

## 6. Exact integer inference and bit-exact cross-backend execution

I-BERT, I-LLM and the integer-nonlinearity line **[V, prior_art.md]**; batch-invariant kernels for reproducible LLM
inference (He / Thinking Machines, 10 Sep 2025) **[V]**; OPEN-1B, RepOps, RepDL **[V, prior_art.md]**; and the
repository's own integer training paper. Bit-exactness across CPU/GPU from one integer specification is the earlier
paper's claim and is not new here; what this toy adds is that the equality is of *the entire architectural state*
(model, cache, actor registers) at every microtick, on four executors including a browser.

## 7. Proofs or replay per clock step

- zkVMs prove a CPU's execution trace row by row: Cairo (Goldberg, Papini, Riabzev, 2021) **[V]**, RISC Zero **[S]**.
- llm-provable-computer (AbdelStark, HackMD) **[V]**: proves the VM execution relation of a WASM interpreter in a
  transformer-shaped runtime and says explicitly it does not prove the transformer activations.
- The repository's [wire_stark](wire_stark.md): STARK proofs of wire-net evaluations (small nets).
- KV-cache snapshot / session migration and deterministic replay for agents exist in serving and agent tooling
  (e.g. thaw-vllm, replay tooling) **[S]**.

A per-microtick proof of the 5.9 M-gate circuit now exists for one whole real conversation
([wire_stark.md](wire_stark.md), "Per-tick proofs": one segmented STARK per tick, state in / state out committed by
Merkle roots, chained from the public prompt to the halted final state and its answer; 55 ticks, 4.7 h, 276 MB, 11 s
to verify). Longer conversations (313 ticks) are extrapolated, not run.

## 8. Searches that found nothing

"entire transformer language model compiled to gate-level netlist sequential circuit autoregressive decoding";
"agent scheduler compiled into transformer weights / multi-agent controller inside the forward pass"; "LLM decoding loop
inside the circuit, host only copies state". Results were circuit-design LMs, AgentFormer-style trajectory models and
agent-engineering blogs. This is weak evidence: the combination may exist under other words (e.g. in hardware-security
or verifiable-computation work we did not reach).

## 9. Summary table

| component | closest prior work | novelty reading |
|---|---|---|
| trained net lowered to a gate/LUT/arith circuit | LogicNets, NullaNet, hls4ml, zkLLM, Concrete ML | **not new**; theirs are larger and some are real hardware |
| single gate type `(Σ±1)·ReLU(Σ±1)` with integer constant cells | handwired (float), wire, ReGLU/GLU blocks | a representation choice; not new as an idea |
| programs compiled into weights | Tracr, ALTA, looped transformers, Percepta | **not new** |
| exact skill inside the forward pass | IGC (layer 1, real LLM), CoNN (output gate) | **not new**; ours compiles the parsing and is a toy |
| spawn / isolated child / return / depth limit | APR, THREAD, RLM | **not new** as a protocol |
| region mask + region-local positions in one flat cache | Block-Attention, PCW | **not new** as a mechanism; the leak controls (no K/V reuse either way) are a careful detail |
| decoding loop + actor runtime + model + skill as one synchronous sequential circuit, host = register copy | looped transformers (no trained model), Omlin & Giles (FSMs in RNNs), Percepta (converse) | **we found nothing identical**: the one candidate contribution |
| bit-exact whole-state equality per microtick on CPU / incremental / Metal / wasm | batch-invariant kernels; the repo's integer paper | modest; the per-microtick whole-state check is thorough, the scale is tiny |
| incremental executor | Ulrich 1969, compiled event-driven simulation, DeltaCNN | **not new** (classic); the 28 % measurement is the content |

## 10. Novelty statement

**What is new, if anything.** We found no prior system in which a *trained* language model, its greedy decoding loop,
its K/V cache management, a multi-actor runtime (owner allocation, isolated regions, question/answer copies, depth
limit, halting) and a compiled skill are one fixed combinational program plus a register file, executed by a host that
only copies the state, and checked bit-exactly at every microtick against an imperative reference and across four
executors. That is an integration and a demonstration, at toy scale.

**What is not new.** Every component: nets as circuits, programs as weights, in-forward-pass exact modules, recursive
spawn/join with isolated contexts, block attention masks, event-driven simulation, exact integer inference.

**Appropriate as.** A technical report, a demo/artifact track, or a workshop paper (systems for ML, verifiable or
interpretable computation). **Not novel enough for** a main-conference ML paper: there is no accuracy, speed or scale
benefit (the circuit is slower than the tensor version and the policy fails out of range), one skill, a d128 model,
and the central idea is a composition of known parts.

**What a reviewer would ask for.**

1. *A payoff the circuit form enables and nothing else does*: a per-microtick proof (STARK) of a real run, a hardware
   synthesis estimate (area/latency for 5.9 M int64 multiply-gates and 12,414 levels is likely prohibitive as is), or
   snapshot/migrate/replay used for something.
2. *Scale*: does the gate count grow linearly with width, layers, cache capacity (memory selection is a mux over 160
   slots), and how far can that go?
3. *Exhaustiveness*: the scalar lowering's old/new parity covered 224 of 968 held-out pairs; packed/GPU/incremental/wasm
   on 28–56 runs. Full corpus, or a proof of equivalence of the lowering (translation validation).
4. *Isolation as a theorem*, not a test: non-interference of the region mask for all inputs.
5. *Comparison with Percepta / looped transformers / IGC* on a shared task.
6. More than one skill, a learned decision to call it from hidden state, and parallel actors.
