---
title: Ternary Chat
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Ternary Chat

A chat demo of an integer-only language model: next6-l8 (step 03973), a 225M-parameter hybrid (136M of them the tied embedding of 177,147 tokens) with int8 weights, a
ternary-embedding head, 9-level K / V cache and triadic FFNs, trained and run with exact integer arithmetic in
[tern](https://github.com/khalildh/ternary). It is a **base model** (pretrained on a mixed corpus that includes chat
data in the template `<|user|>…<|end|><|assistant|>`), not an instruction-tuned assistant: replies are short-range
fluent, often wrong, and loop. A research demo.

The decoder is `examples/hybrid_int_gen.tern` compiled by tern's x86-64 Linux target, on the CPU, giving the same
tokens as on the Mac it was trained on. Limits: context 2048 tokens, at most 256 new tokens per reply, one reply at a
time. Built by `space/make_space.py` of the ternary repository; docs/hf_space.md there has the details.
