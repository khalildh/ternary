# Tensor logic in tern

Pedro Domingos' *Tensor Logic: The Language of AI* (slides `tl.pptx`, arXiv:2510.12269) argues that one
construct, the **tensor equation**, covers both symbolic AI and deep learning. A Datalog rule is an einsum over
Boolean tensors followed by a step function (slide 16: `Aunt[x,z] = step(Sister[x,y] Parent[y,z])`). Neural
layers are einsums followed by nonlinearities. This note covers two experiments that test those claims on
ternary tensors in tern, and the language features they led to: `equations { ... }`, LANGUAGE.md §33, and the
helper builtins in §31.

```sh
uv run python -m tern examples/tensor_logic/exp_datalog.tern    # ~25 s
uv run python -m tern examples/tensor_logic/exp_embed.tern      # ~15 s
```

## Experiment 1: Datalog as trit tensors (`exp_datalog.tern`)

Random family trees: each person gets up to two parents among the previous twelve. The rules:
`Anc(x,y) :- Parent(x,y)`, `Anc(x,z) :- Anc(x,y), Parent(y,z)`, `Sib` (a shared parent, x ≠ y), and
`AuntUncle(x,z) :- Sib(x,y), Parent(y,z)`. The tensor versions are trit matrices, `@` and `gt(., 0)`, iterated
to a fixpoint. Every result is checked tuple by tuple against a plain-tern naive Datalog evaluator (sets of tuples).

| n | parent facts | ancestors | aunts/uncles | tensor = reference |
|---|---|---|---|---|
| 40 | 35 | 112 | 22 | yes |
| 120 | 117 | 373 | 109 | yes |
| 300 | 267 | 996 | 190 | yes |

**Ternary extension: Kleene (three-valued) rules.** Facts are +1 (true), 0 (unknown) or −1 (false). A rule body
takes the min over its antecedents (and) and the max over the projected variable (or). That composition needs
no new kernel. It is two Boolean products:
`true = step(eq(A,1) @ eq(B,1))`, `not_false = step(ge(A,0) @ ge(B,0))`, and `K = true + not_false − 1`.
A brute-force max-min reference confirms it, and so does the Ancestor fixpoint under Kleene logic (n = 20 and 40).
The open-world reading comes out exactly. The derived *true* facts equal the Boolean closure of the sure facts
alone, and *true or unknown* equals the closure of sure plus unknown facts. For n = 40 that gives 82 true,
81 unknown and 1437 false pairs.

Part C repeats the rules as an `equations` block. The recursive rule `Anc[x, z] max= Anc[x, y] Parent[y, z]` runs
by forward chaining; `max=` makes the Boolean semiring. The results equal the reference again, including the
Kleene composition written as equations.

## Experiment 2: embedded relations with random trit vectors (`exp_embed.tern`)

Slides 30–31: embed each object as a random vector `Emb[i, x]`. A relation becomes its Tucker core
`EmbRel[i,j] = Rel(x,y) Emb[i,x] Emb[j,y]`, and the query `Emb[i,x'] EmbRel[i,j] Emb[j,y']` scores (x', y').
A rule is a product of embedded relations: `EmbR EmbR2 ≈ E (R G R2) Eᵀ` with `G = EᵀE ≈ diag(|e|²)`.

Here every embedding is a **trit** vector and all arithmetic is exact int64; the only noise is the crosstalk
of the random projection. Setup: n = 128 objects, two random relations of about 256 facts each. A score counts
as true when it exceeds half the score of a true fact. Errors are over all 16384 pairs:

| d | dense ±1: retrieval | dense ±1: rule R∘R2 | sparse trit (¼ nonzero): retrieval | sparse trit: rule |
|---|---|---|---|---|
| 16 | 32.6% | 44.2% | 30.8% | 44.4% |
| 64 | 8.0% | 27.6% | 8.9% | 30.7% |
| 128 | 1.10% | 12.2% | 1.26% | 11.4% |
| 256 | 0.02% | 2.5% | 0.05% | 3.6% |
| 512 | 0 | 0.41% | 0 | 0.37% |
| 1024 | 0 | 0.04% | 0 | 0.03% |

Findings:
- Retrieval is exact from d = 512 (four times the number of objects); a one-step rule needs about twice that.
  This matches the noise estimate: a true fact scores d², and the crosstalk grows like d·√(facts).
- **Sparse ternary embeddings cost almost nothing in accuracy.** At the same d, vectors with 3/4 zeros make
  about the same errors as dense ±1 vectors, while the embedding matrices hold a quarter of the nonzeros.
- The errors are almost all false positives: the half-score threshold leans toward recall.
- The equations version (`EmbR[i, j] = R[x, y] E[i, x] E[j, y]`, ...) gives bit-identical tensors to the
  hand-written `@` chains.

## What was built

- **`equations { ... }`** (LANGUAGE.md §33, `tern/equations.py`): tensor equations with Einstein summation.
  - Products by juxtaposition, aggregations `=` / `max=` / `min=` / `avg=`, and same-left-hand-side
    equations combined.
  - Nonlinearities `step relu sig tanh exp log sqrt`, `softmax` / `norm` over a `.`-marked index, primed
    indices (`p'`), and `concat` (head merging).
  - Index functions: constants `A[1, p, 0]`, shifts `X[t + 1]`, convolution windows `Image[x + dx]`, and
    pooling `P[x / 2]`.
  - Forward chaining in dependency order; recursive groups run to a fixpoint.
  - Equations are lowered at parse time to the existing tensor builtins, so the interpreter and the compiler
    share one implementation. Every contraction is a batched `@` (the trit / int8 kernels).
- **Tensor builtins** (LANGUAGE.md §31): `texp tlog tsqrt ttanh sigmoid relu step widen tmean shift unfold
  tconcat`, in `tern/tensor.py`, `tern/tensor_types.py` and `tern/rt_tensor.c`. `tconcat` removes the old
  "no concatenation" limit.
- Not built from the slides: sparse relations, backward chaining (queries), gradients of equations ("the
  gradient of a tensor logic program is a tensor logic program"), Tucker-decomposition scaling, Prolog syntax.

Testing: `tests/test_equations.py` checks 40 random einsums against `np.einsum` and 20 random max / min
products against broadcasting, as well as neural layers against numpy, index functions, recurrences, errors
and the builtins. The new C functions were also compared with the Python reference on 400 random cases in an
x86 harness. The compiled-vs-interpreted tests (`@native`) need Apple Silicon and have not run yet.
