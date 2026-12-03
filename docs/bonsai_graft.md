# The compiled calculator grafted onto Ternary-Bonsai-1.7B

Can a compiled tool (docs/tfs_tools.md) be grafted onto a model we did not train? The tool nets of `tfs/merge.py` read
only the token stream (their own residual stream, their own hard heads through the integer softmax) and touch only the
logits:

    logits = base + B (Rc @ code + nb M (1 - fire))         B = 2^24

so the host's layers stay untouched, and any host works. Here the host is PrismML's Ternary-Bonsai-1.7B
(docs/bonsai_comparison.md) in float32 MLX, and the net is the calculator `examples/wire/calc_net.tern`.

**Answer: yes.** After 50 steps of LoRA SFT, Bonsai calls the calculator on every question and gets 56 of 60 held-out
problems right (operands up to 8 digits); the same model without the net gets 2, and Bonsai alone 14. The net's
answers were right on every call it was given; the 4 failures are the host copying digits.

Script: `scripts/research_bonsai/graft_calc.py` (Python: MLX training of the host, tfs/'s numpy runner of the net).
Results: `runs/bonsai/calc_lora/` (local, not committed).

## Setup

- **Tokens.** Bonsai's 151,669, then the calculator's 19 block at 151,669 .. 151,687 (`<|calc|>`, the four operators,
  `<|calc_eq|>`, `<|calc_done|>`, `<|calc_err|>`, ...). The answer is written in Qwen's own digit tokens (ids 15 .. 24:
  Qwen tokenizes numbers one digit per token) and "-" (id 12), calc_net.tern's base-digits mode, so it reads as text.
- **The net**, exported for this vocabulary (`graft_calc.py export`: 18 code bits, 2,049 wires, 1,490 ReGLU
  operations, 22 heads, 87 levels), **checked against the spec in Bonsai's ids** (`graft_calc.py check`): 16 random
  sessions with well-formed and malformed calls, 634 forced positions equal to the spec's, 1,678 exactly silent, every
  head read exact.
- **The decoder**: every step, Bonsai's float logits plus the net's readout, literally the formula above (float64): the
  forced token where the net fires, the reserved tokens B nb lower where it is silent. Greedy, up to 128 new tokens,
  the whole sequence recomputed each step (no KV cache).
- **SFT**: Qwen's chat format (`<|im_start|>` / `<|im_end|>`, an empty `<think>` block), sessions of 1-3 turns, 80 %
  calculator questions in six phrasings and 20 % small talk:

      user:      What is 123 + 45?
      assistant: <|calc|>123<|calc_add|>45<|calc_eq|> [168<|calc_done|>] 123 + 45 = 168.        [..]: forced, mask 0

  An inexact division answers `<|calc_err|>` and a sentence saying so. Trained: rank-16 LoRA (alpha 32) on all seven
  matrices of every layer and the 19 new embedding rows (initialised as shuffled random rows, tfs/merge.py's choice);
  the base frozen. Adam, lr 2e-4, batch 8 sessions, gradient checkpointing per layer.
- **Memory**: training peaked at 12.8 GB, and the watchdog (22 % free) stopped the run after step 55. The loss was
  already 0.0077 at step 50, whose adapters are the ones evaluated.

## Results (60 held-out problems, seed 12345, operands 1-8 digits, the four operators)

| setup | called | call exact | the net's answer right | **final answer right** |
|---|---|---|---|---|
| Bonsai + LoRA + the net | 60 | 58 | 58 | **56** |
| the same model, the net removed | 60 | 58 | — | 2 |
| Bonsai alone, plain chat | — | — | — | 14 |

- **With the net**: every call the model wrote got the exact answer from the net (58 of 58 exact calls; the other 2
  calls had a mis-copied operand, 59766239 → 5976239 and 101366 → 10136, which the net then answered exactly). The 4
  wrong final answers are those 2 and 2 restatements that dropped a digit of a 12-digit product (818881552384 →
  81888152384). **The arithmetic is never wrong; the host's copying is.** The echo tool (docs/tfs_echo.md:
  `<|result|>` forces an exact copy of the latest tool result) is built for the restatement half.
- **Without the net** the model writes the call, finds no answer, and loops on `<|calc_eq|>` or says the result "is
  not a whole number": the answers come from the net, not from memorised arithmetic.
- **Bonsai alone** works the problems step by step in prose; 14 of 60 right, mostly small operands. Many of its
  replies hit the 128-token cap before the final answer, so this undercounts it somewhat.

## What this does not show

- **The host is float.** The net is the exact integer program; the host is Bonsai in float32 MLX, not the integer
  forward (docs/bonsai_comparison.md "Fitting the integer forward"). The forcing and the masking hold for any host
  whose logits stay well below B = 2^24; the silence proofs are the net's own (they depend only on the tokens).
- **One run, one seed, 60 problems, step 50.** No longer training (memory), no other seeds.
- **The calculator only.** The browser (`fetch3`) is the same machinery with more tokens and a runtime
  (docs/tfs_fetch3.md); its byte-token page text would also have to be learned or re-tokenized.

## What next

1. The echo tool beside the calculator, so the restatement is forced too (2 of the 4 failures).
2. Training that fits: batch 4, or the head over the masked rows only in chunks, so the run finishes and seeds can
   be compared.
3. Bonsai 2.5 27B with the same net, by prompting only (no SFT fits here), to see whether a strong agentic model
   calls a tool it was only told about.
