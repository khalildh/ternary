---
title: Ternary Chat
colorFrom: indigo
colorTo: gray
sdk: static
app_file: index.html
pinned: false
---

# Ternary Chat (in the browser)

A chat demo of an integer-only language model, running entirely in your browser: a ~225M-parameter ternary hybrid
(most of it the tied ternary embedding) with int8 weights, a 9-level K / V cache and triadic FFNs, trained and run
with exact integer arithmetic in [tern](https://github.com/khalildh/ternary). The page's status line names the
checkpoint it serves.

The decoder is WebAssembly (SIMD128) in a Web Worker. It computes the same integers as the tern decoder: for a prompt,
temperature, top-k and seed it gives the tokens `examples/hybrid_int_gen.tern` gives on a Mac. The first visit
downloads about 95 MB of weights, which the browser then keeps in its cache.

With a tool-using checkpoint the page also runs its **compiled tools** beside the model, in the browser: a calculator,
list operations, big-number arithmetic, a small interpreter, operand binding and the echo, each a net of exact ternary
weights (not code) that forces the tool's answer token by token. The tokens the tools force are highlighted; the
"Tools" switch turns them off.

It is a small research model, not a safe or reliable assistant: replies are fluent over short ranges, often wrong, and
can loop. Limits: context 2048 tokens, at most 256 new tokens per reply. Built by `space/make_space.py --static` of the
ternary repository; docs/hf_space.md there has the details.
