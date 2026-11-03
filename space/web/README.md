---
title: Ternary Chat
colorFrom: indigo
colorTo: gray
sdk: static
app_file: index.html
pinned: false
---

# Ternary Chat (in the browser)

A chat demo of an integer-only language model, running entirely in your browser: next6-l8 (step 03973), a
225M-parameter hybrid (136M of them the tied ternary embedding of 177,147 tokens) with int8 weights, a 9-level K / V
cache and triadic FFNs, trained and run with exact integer arithmetic in [tern](https://github.com/khalildh/ternary).

The decoder is WebAssembly (SIMD128) in a Web Worker. It computes the same integers as the tern decoder: for a prompt,
temperature, top-k and seed it gives the tokens `examples/hybrid_int_gen.tern` gives on a Mac. The first visit
downloads about 95 MB of weights, which the browser then keeps in its cache.

It is a **base model** (pretrained on a mixed corpus that includes chat data), not an instruction-tuned assistant:
replies are fluent over short ranges, often wrong, and can loop. A research demo. Limits: context 2048 tokens, at most
256 new tokens per reply. Built by `space/make_space.py --static` of the ternary repository; docs/hf_space.md there has
the details.
