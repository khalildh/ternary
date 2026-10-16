# Tensor logic in tern

Pedro Domingos' *Tensor Logic: The Language of AI* (slides `tl.pptx`, arXiv:2510.12269) argues that one
construct, the **tensor equation**, covers both symbolic AI and deep learning. A Datalog rule is an einsum over
Boolean tensors followed by a step function (slide 16: `Aunt[x,z] = step(Sister[x,y] Parent[y,z])`). Neural
layers are einsums followed by nonlinearities. This note covers two experiments that test those claims on
ternary tensors in tern, and the language they led to: tensor logic in tern (LANGUAGE.md §33).

```sh
uv run python -m tern examples/tensor_logic/exp_datalog.tern    # ~25 s
uv run python -m tern examples/tensor_logic/exp_embed.tern      # ~15 s
uv run python -m tern examples/tensor_logic/slides.tern         # the slides' programs, each checked
uv run python -m tern examples/tensor_logic/learn.tern          # learning with grad: XOR, predicate invention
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

Everything on the slides is now part of tern: the `equations { ... }` block (LANGUAGE.md §33, `tern/equations.py`)
and a library written in tern (`import tlogic`, `tern/std/tlogic.tern`).

| slide | feature | where |
|---|---|---|
| 7–8, 16–17 | tensor equations: Einstein notation, juxtaposition products, join + projection, nonlinearities | §33 |
| 8, 18, 27 | Prolog syntax: facts `Parent(Alice, Bob)`, rules `H(x) :- A(x, y), not B(y)`, objects | §33 "Facts, rules and queries" |
| 10, 19 | queries: `Ancestor(Alice, x)?` prints `{Bob, Chris}`, `Ancestor(Alice, Chris)?` prints `true`, `Y?` | §33 |
| 10, 21 | forward chaining (dependency order, fixpoints) and backward chaining (`equations backward`: only what queries need; constants pushed into the rules recursively) | §33 |
| 15, 24, 33 | sparse relations: `sparse Neig(N, N) = Edges`, joined with dense tensors in O(#tuples) by gather / scatter | §33 "Sparse relations" |
| 18 | sugar: several terms, index functions (`X[t + 1]`, `Image[x + dx]`, `P[x / 2]`), `softmax` / `norm` over `p.`, `concat`, `+= max= min= avg=`, procedural attachment (any tern function) | §33 |
| 20 | Turing-complete: recurrences over an index run as fixpoints (`S[i, t + 1] = sig(W[i, j] S[j, t] + ...)`) | `slides.tern` |
| 22 | learning: `grad Loss wrt W` writes dW by backpropagation through the block's operations, fixpoints included; predicate invention by Tucker decomposition | §33 "Gradients", `learn.tern` |
| 14, 22, 33 | Tucker decompositions (HOSVD, orthogonal iteration) and their reconstructions | `tlogic.tucker2/3` |
| 23–26 | convnets, GNNs, attention, a transformer block (positional encoding with indices as values) | `slides.tern` |
| 28 | kernel machines (the Gaussian kernel: `exp(-(X[q, j] - X[i, j])^2 / Var)` sums j after squaring) | `slides.tern` |
| 29 | Bayesian networks: `Pr[var] = CondPr[var, par] Pr[par]`, `Pr(Q \| E) = Prog(Q, E) / Prog(E)` | `slides.tern` |
| 30–31 | embedded relations and an embedded database built from sparse facts; reasoning with random trit embeddings | `slides.tern`, `tlogic.embed_relation` |

New tensor builtins (§31): `texp tlog tsqrt ttanh sigmoid tsin tcos relu step widen tmean shift unfold tconcat`
and, for gradients and sparse joins, `zeros_like ones_like bcast sum_like tfold trange tzeros`. Each is written
in `tern/tensor.py` (interpreter), `tern/tensor_types.py` (checker) and `tern/rt_tensor.c` (compiled).

### The triadic memory and HTM as sparse relations

`examples/triadic_htm_equations.tern` writes these kernels as equations over weighted sparse relations
(`sparse R(n, m) = tuples, weights`):
- the triadic memory's sparse read `Read[b, k] = Pairs(b, r) C[r, k]` (the p² signed cube rows of each (x, y));
- its write `Written[r, k] = C[r, k] + Pairs(b, r) D[b, k]`;
- HTM's segment activity `Act[s] = Syn(s, c) Active[c]` (synapses as weighted tuples) and the predicted columns.

All of them are bit-identical to the existing `take_wsum`, `scatter_wadd` and `take` / `scatter_add` code. The
equations gather a copy of the rows that `take_wsum` reads in place, so they cost more memory than the
hand-written kernels; in exchange they are differentiable, and gradients reach the weights.

### Design decisions

- **Projection rule.** An index is aggregated at the innermost product holding all of its occurrences, else at the
  innermost function application, else over the whole right side. This is literal Einstein summation; it is
  what the Gaussian-kernel slide needs, and it keeps `step(W[i] X[i] + C)` adding C once.
- **One implementation.** The block is lowered at parse time to ordinary tensor statements, so the interpreter
  and the compiler cannot disagree. Every lowered operation is also recorded on a tape; `grad` walks the tape
  backwards and writes the derivative as more tensor statements. That covers softmax, norm, pooling, convolution
  windows, concat and sparse gathers without special cases.
- **Backward chaining** is goal-directed specialization: a reference with constant arguments to a relation of the
  block gets a copy of that relation's equations with the constants substituted, repeated through the copies
  (in the style of magic sets, restricted to constants). With a left-recursive Ancestor, `Ancestor(Bob, x)?` becomes
  a fixpoint over one vector.
- **Rules are tensors.** `H(x) :- B1, B2` is `H_r[x] = step(B1 B2)` (an `@` contraction), combined into H by max,
  so Datalog runs on the BitLinear / SDOT kernels. Negation is `1 - step(.)` and must be stratified.

### Checks

`tests/test_equations.py`:
- 40 random einsums against `np.einsum`, and random max / min products against broadcasting;
- 18 gradient forms against finite differences (relative error below 1e-6, typically 1e-10);
- sparse joins against dense matrices;
- the Prolog and backward-chaining programs, the `tlogic` module, the slides and learning examples;
- every error message.

The new C functions matched the Python reference on 1,400 random cases in an x86 harness, including NaN
and saturation edge cases. Every program also passes the compiler's checker and code generation. Compiled
runs (`@native` tests) need Apple Silicon and have not run yet.

Also implemented, with gradients:
- diagonals: `A[i, i]` on the right, `B[i, i] = ...` on the left, `R(x, x)` in rules and sparse relations;
- constants on the left (`S[i, 0] = Init[i]`, a recurrence's base case: equations for one tensor are padded with
  zeros to one shape before they combine);
- joins of several sparse relations in one product (`Grand[x, z] = P(x, y) P(y, z)`, an equi-join of the tuple
  lists by `sjoin`);
- gradients through recursive groups: the forward fixpoint loop keeps each iteration's inputs; the backward pass
  recomputes and differentiates the iterations last to first, which for an RNN is backpropagation through time.
  Tensors without indices (`C = W[i] X[i]`), recursive or not, carry gradients too (as [1]-shaped tensors).
  `learn.tern` trains a recurrent network this way.

Not implemented: Python interoperability (slide 34).
