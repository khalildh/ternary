---
title: Ternary Tools
colorFrom: indigo
colorTo: gray
sdk: static
app_file: index.html
pinned: false
short_description: Ternary LM whose tools are exact circuits in its weights
---

# Ternary Tools (in the browser)

A ~225M-parameter integer-only ternary language model that calls **tools compiled into its own weights**, running
entirely in your browser. Nothing is computed by ordinary code on the side: the calculator, the list operations and
the rest are nets of exact ternary weights that run in the same forward pass as the model.

## The tools, and how to call them

You don't call the tools yourself: ask a question in plain English and the model decides which tool to use. These
wordings work best (copy one and change the numbers):

| tool | what it does | ask it like this |
|---|---|---|
| **Calculator** | add, subtract, multiply, divide integers (up to 4 digits; exact division) | `What is 4821 * 937 as an exact integer result?` |
| **Sort** | sort a list either way, reverse it, or list its distinct values | `Sort ascending [994, 422, 385, 554].` · `Sort descending [12, 7, 30].` · `Reverse [5, 1, 9].` · `List distinct values in ascending order from [3, 1, 3, 2].` |
| **Min / max** | smallest or largest value of a list | `Find the minimum of [42, 7, 19].` · `Find the maximum of [42, 7, 19].` |
| **K-th largest** | the k-th largest value, repeats counted | `Find the 2-th largest value, counting repeats, in [8, 3, 8, 1].` |
| **Count** | how often a number appears in a list | `Count occurrences of 314 in [684, 936, 314, 754, 684].` |
| **Chains** | several tools in a row, each using the last result | `First calculate 12 + 30; then calculate that result * 3.` · `Sort the list [8, 1, 3], add the two smallest values, then multiply that sum by 4.` · `Find the minimum of [42, 7, 19], then calculate it + 5.` |

Lists: up to 5 numbers below 1000. The model also has big-number arithmetic and a small interpreter (sums, factorials,
Fibonacci, gcd), which it uses inside longer questions. Bind and echo are helpers, not tools you ask for: they copy
numbers into a call and the result back into the answer. The highlighted tokens in a reply are the ones a tool wrote.

## How the tools work

The model is trained to do one thing when a question needs a tool: write a short **call**. It never types the numbers
itself. Instead it writes **references** to them, and a compiled circuit fills in the exact values:

```
Question:  Sort [8, 1, 3] ascending, add the two smallest, then multiply by 4.

the model writes        <|bind|> <|sort|> <|arg_1|> , <|arg_2|> , <|arg_3|> <|sort_go|>
the bind circuit forces <|bind_go|> <|sort|> 8 , 1 , 3 <|sort_go|>        (the exact numbers from the question)
the sort circuit forces 1 , 3 , 8 <|sort_done|>
the model writes        <|bind|> <|calc|> <|arg_c1_1|> <|calc_add|> <|arg_c1_2|> <|calc_eq|>
                                                                          (numbers 1 and 2 of call 1's result)
the circuits force      <|calc|> 1 <|calc_add|> 3 <|calc_eq|> 4 <|calc_done|>
the model writes        <|bind|> <|calc|> <|arg_c2_1|> <|calc_mul|> <|arg_4|> <|calc_eq|>
the circuits force      <|calc|> 4 <|calc_mul|> 4 <|calc_eq|> 1 6 <|calc_done|>
the model writes        The result is <|result|>
the echo circuit forces 1 6 <|result_end|>
the model writes        . <|end|>
```

**Three kinds of circuit:**

- **Tools:** integer calculator, list operations (sort, reverse, unique, min, max, k-th, count), arbitrary-length
  arithmetic, and a small interpreter (sums, factorials, Fibonacci, gcd). Each computes its answer exactly, digit by
  digit.
- **Bind** copies operands into a call: "the second number of the question", "the first number of call 2's result".
  The model only decides *which* value; the circuit copies its digits exactly. A reference to something that isn't
  there is refused (`<|bind_err|>`), so a call can never be made with invented numbers.
- **Echo** copies the last tool result into the answer, so the model never retypes it.

**Why it is exact:** the model's softmax is integer. When a compiled attention head scores one position far above the
rest, its weights become exactly 1 and 0, so the head copies that token with nothing else mixed in. The circuits are
written as programs, compiled into ternary weights (every weight −1, 0 or +1), proved silent outside their calls, and
merged into the model beside its trained weights. A tool's token wins the next-token choice by a margin no sampling
setting can overturn.

**What the page shows:** tokens forced by a circuit are highlighted; special tokens are drawn as chips. The **Tools**
switch turns the circuits off, so you can see what the model writes without them.

## How reliable it is

On 1,000 held-out questions in exactly the wordings of the table above, with numbers never seen in training, M5b is
right 100% of the time and M5c 99.7%. Other wordings often work for one-step questions (M5b gets about 80% of one-step questions in wordings it never saw)
and less often as the question gets longer: unfamiliar connectives between steps ("with that in hand", "subsequently") are the main
weakness. Five-step and longer chains usually fail.

## The two models

Pick one from the **Model** menu (each is ~95 MB, downloaded once and cached by the browser):

| | M5b (default) | M5c (`?m=m5c`) |
|---|---|---|
| held-out tool questions, 1 step | 91% | 76% |
| held-out tool questions, 2 steps | 69% | 52% |
| all held-out task graphs (1–10 steps) | 35% | 27% |
| templated tool questions | 100% | 99.7% |
| ordinary language | worse (fails it) | kept (passes the retention gate) |

"Held-out" means paraphrased questions with numbers never seen in training, scored exactly on the final answer.
Both start from the same base and differ only in how they were fine-tuned. M5b, the default, is the better tool user; M5c answers
ordinary questions better. Long chains (5+ steps) and unfamiliar phrasings are still weak in both.

## Limits

A small research model, not a reliable assistant: replies are often wrong outside the tools and can loop. Context 2048
tokens, at most 256 new tokens per reply. The filesystem, web fetch, DNS and messaging tools exist as circuits but are
not in this page yet.

The decoder is WebAssembly (SIMD128) in a Web Worker and computes the same integers as the native decoder on a Mac,
tools included. Built from [the ternary repository](https://github.com/khalildh/ternary) with
`space/make_space.py --static`; `docs/tools_unified.md` and `docs/hf_space.md` there have the details.
