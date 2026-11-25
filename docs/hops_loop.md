# A small-vocabulary looped reasoning model: multi-hop lookup

**Question.** Can a looped block learn to reason over several steps (one hop per pass, no reasoning tokens), and
what does training need? `docs/infiloop.md` found that looped float-latent proxies never learned chained lookups (2
hops and more stayed at the guess level, about 0.38, with or without a curriculum, and loop fine-tunes damped passes
2+). The looped MLP on MNIST settled after one pass ([written_digits.md](written_digits.md)); the learned flood fill,
a tiny local rule, improved with every pass.

**Answer, in short.** With a target at every pass (trace supervision), one looped attention block learns the hop from
single hops alone and then runs any depth exactly: 100% at 1 to 12 hops, 3 seeds of 3, in about a second of training.
Trained on final answers only it learns up to 4 hops in 2 seeds of 3 and up to 8 hops in none. **But the task is
made easy by design**: the parts with known algorithms (a key from each position's previous token and parity, a value
from its own token) are fixed, so the model only learns the match and the copy. That is the design principle the
fill pointed to (fix or compile what has an algorithm, learn the rest), not a fair rerun of `loops/hops.py`, where
the models also had to learn to parse the token sequence.

## The model (`examples/wire/hops_loop.tern`)

- **Input:** 16 names (the vocabulary) in two random chains (a permutation cut at a random point), the 14 links
  shuffled and written as tokens `a b a b ...` (a -> b). A query is a name and a hop count k; the answer is the name
  k links away.
- **State:** one latent pointer over the names for the query. No reasoning tokens, no scratch positions.
- **Fixed:** position j's key is [token j-1 (one-hot), j odd, 1]; its value is token j (one-hot).
- **Learned:** trit matrices A (16 x 18: pointer against key) and Wv (16 x 16: what the pointer becomes).
  A pass: `scores_j = (s A) . key_j`, `att = softmax(4 scores)`, `s' = softmax(4 (att . values) Wv)`.
- **Training:** float latents, the forward on their trits (threshold half the mean magnitude), straight-through
  gradients, SGD with momentum, 2,000 steps of 16 tasks.
  - *trace:* each pass starts from the true pointer and has its own target, the next name; trained on 1 hop.
  - *final:* k drawn from 1..KMAX, only the answer after k passes, backprop through the passes (the soft pointer
    passed on).
- **Evaluation, exact and integer:** a one-hot pointer, integer scores, hard attention (the highest score; a tie
  counts as wrong), the new pointer the argmax of the copied token's row of Wv; 1,000 fresh queries per hop count.

## Results

| training | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| trace (one hop) | 100% at 1-12 hops | 100% | 100% |
| final, k <= 4 | 100% at 1-12 hops | 100% | 0% |
| final, k <= 8 | 0% | 0% | 0% |

Every learned solution is the same circuit: the diagonal of A (the pointer matches the previous token), +1 in A's
parity column for every name (only links' second halves count), the diagonal of Wv (copy). Off-diagonal trits remain
(about 500 nonzero of 544) but never win the hard argmax. Failed runs have negative diagonals: final-only gradients
through many soft passes push the block somewhere else entirely, and a run either finds the circuit or gets 0% at
every depth. Trained on 1 (trace) or up to 4 hops (final), the solutions run 12 hops exactly: the hop is learned as a
rule, not per depth.

## What it means, and what is next

- Per-pass targets turn a multi-step problem into a one-step one; looping then gives depth for free. Final answers
  alone get harder fast with depth (2 of 3 at 4 hops, 0 of 3 at 8).
- Fixing the parts with known algorithms is what made the block this small (two trit matrices). The fair test is
  learning them too: a previous-token head instead of the fixed key, positions without the parity hint, the whole
  sequence as tokens with a learned embedding, more names and distractor chains; then the maze with the maze block's
  heads learned.
- No decompilation yet: the block is attention (a hard argmax over positions), which the ReGLU decompiler does not
  read; its learned trits are listed above.

```sh
uv run python -m tern.compiler examples/wire/hops_loop.tern -o build/hops_loop
./build/hops_loop trace 2000 1 1        # MODE STEPS SEED KMAX
./build/hops_loop final 2000 1 4
```
