# Project brief: a ternary-native programming language and a latent-free ternary training method

Developed on a MacBook (Apple Silicon).

## Background and motivation

I've been exploring ternary computation. Key conclusions so far:

- Radix economy (cost ∝ b / ln b) makes base *e* theoretically optimal and base 3 the best integer base, but the ~5% edge over binary is wiped out in real hardware by noise margins. Binary won for good reasons. I'm **not** interested in ternary hardware.
- Ternary is still valuable as an *abstraction* on binary hardware. Balanced ternary (digits −1, 0, +1, written −, 0, +) has nice properties: no sign bit, negation = flip every digit, rounding = truncation. Its gate algebra uses min, max, negate, and rotate (− → 0 → + → −) in place of AND, OR, NOT.
- The most important real-world payoff today is ternary-weight neural networks (e.g. Microsoft BitNet b1.58 2B4T, April 2025, trained from scratch with weights in {−1, 0, +1} and 8-bit activations). With ternary weights, multiplication is replaced by add / subtract / skip, memory shrinks ~10×, and quality is roughly on par with same-size float models.

## Design decisions already made

1. **Target:** my MacBook (Apple Silicon). Binary simulation of ternary is the backend. I'd like the compiler to emit ARM64 machine code directly (via assembly text and Apple's assembler at first), so the compiler is the exact layer where ternary semantics become binary instructions.

2. **Encodings the compiler chooses between per value:**
   - Plain binary integers for arithmetic (a 40-trit balanced integer, range ±6.08×10¹⁸, fits an int64 register at native speed). Adding in trit form is slow because carries ripple in software while binary `add` uses a hardware adder.
   - (p, n) bit-pair encoding for trit-wise logic: trit + = (1,0), 0 = (0,0), − = (0,1). Then over 64-trit vectors: max = (p: OR, n: AND), min = (p: AND, n: OR), negate = swap p and n (zero instructions), rotate = 3 instructions. NEON gives 128 trits at a time.
   - 5 trits per byte (243 of 256 states, 99%) for storage.
   - The unused (1,1) state can mean "conflict/both" (Belnap four-valued logic) or a fault flag; optional feature.

3. **Core language features wanted:** a trit type; balanced-integer literals like `0t+-0+` (=19); comparisons returning a trit (−, 0, +) with a first-class three-way `match`; built-in min/max/negate/rotate with Kleene semantics for unknown; symmetric overflow and truncation-rounding; balanced remainder for division.

4. **Numeric types planned:** `int` (40-trit, native int64), `tfloat` (m × 3^e, software, exact thirds), `float` (hardware binary f64 for speed), `decimal` (m × 10^e, software), `rational`. Ternary floats are 10–50× slower than hardware floats because renormalizing means dividing by powers of 3 instead of bit-shifting.

5. **Primary use case:** ternary AI. Training stays in Apple MLX (or PyTorch MPS); the language owns inference (packed trits, add/sub/skip kernels) and, later, a native training step.

## The research hypothesis

Standard ternary training keeps a float32 hidden weight plus Adam state per parameter (~12–16 bytes) and rounds to trits on the forward pass with a straight-through estimator. Following Helwegen et al. 2019 ("Latent Weights Do Not Exist", the Bop optimizer), I want a **latent-free ternary optimizer**: each weight is a trit plus a small integer/trit accumulator of gradient pressure; the trit steps one notch (+ ↔ 0 ↔ −) when pressure crosses a threshold τ, possibly stochastically. Target ≤ 1–2 bytes of training state per parameter, with one float scale per layer; embeddings, norms, and output layer stay float.

**Hypothesis:** at a *fixed memory budget on a laptop*, latent-free ternary training beats standard methods because the saved memory allows a ~8× larger model. Expected to lose at equal parameter count; the bet is winning at equal memory.

## Research plan

- **Phase 0 (1–2 wks):** MLX baselines (float, standard ternary) on MNIST → CIFAR-10 → ~10M-param transformer on TinyStories. Log val loss/accuracy, wall-clock, peak memory, bytes of training state per parameter.
- **Phase 1 (3–4 wks):** latent-free optimizer prototype with float accumulator. Sweep τ, decay, reset-after-flip, deterministic vs stochastic flips. Go/no-go: within a few percent of standard ternary on CIFAR-10.
- **Phase 2 (2–3 wks):** compress accumulator float → int8 → few trits, using stochastic flips to absorb rounding error. Milestone: 1–2 bytes/param.
- **Phase 3 (3–4 wks):** scale to 10M → 50M → 100M+ transformers; run the equal-memory comparison; watch whether the gap to baselines closes or widens with scale (the key result). Mind activation memory (small batches / checkpointing).
- **Phase 4:** implement inference in the language (must match MLX outputs exactly), then the native training step with fused kernels; benchmark vs MLX.
- **Phase 5:** write up, including negative results.

**Known risks:** slower convergence (track wall-clock, not steps), activation memory dominating at scale, oscillating weights (track flip rate per layer).

## What I want from you

[Choose one, e.g.:]

- Write the Phase 0 baseline code in MLX, including the `ternarize` function with straight-through estimator and a logging harness for the metrics above.
- Design and implement the Phase 1 latent-free optimizer as an MLX optimizer class, with the sweep parameters exposed.
- Start the language: write a tokenizer, parser, and tree-walking interpreter in Python for the core features in point 3.
- Critique the research plan and hypothesis; identify the weakest assumptions and prior work I should read.

Assume I'm comfortable with Python and willing to learn Rust/Swift and ARM64 assembly. Prefer small, fast-iterating experiments over large ones.
