# A small looped model that reasons in words: chained deduction

**Result.** A 2-layer trit-weight transformer over a 37-word vocabulary learns one step of deduction from text, and the
loop around it answers chained deduction questions at **100% for 1 to 12 steps** (200 fresh questions per depth, half
yes and half no; every intermediate step right too). It was trained only on single steps.

```text
every lorpus is a bompus . every torpus is a kerpus . every bompus is a vumpus . ... sam is a lorpus .
is sam a yimpus ?
```

## How it works (`examples/wire/deduce_loop.tern`, mode `step`)

- **The step is next-word prediction in context.** The input is the shuffled rules of two chains ("every X is a Y .",
  a true chain and a distractor) followed by the query `every C is a`; the next word is C's successor, or `none` when no
  rule starts at C. Plain cross-entropy over the vocabulary, one dense label per example.
- **The loop is the reasoning.** For "is sam a T ?": start at the fact's category, apply the step, and stop with *yes*
  when it reaches T, *no* when it says `none`. Each pass writes one word, so a step that is right is right at any depth:
  that is what carries 1 step of training to 12 steps of reasoning.
- **The model:** token and position embeddings, 2 blocks (single-head attention + ReLU MLP, RMS norm, D = 32,
  F = 64), the readout at the last position. Block matrices are trits times their mean magnitude (float latents,
  straight-through), embeddings and readout float. Adam, lr 0.002, batches of 32, 8,000 steps, 23 minutes on 4 CPU
  cores. Hand-written backprop, checked against finite differences (`gradcheck step`).
- **One fixed feature:** each token also gets a learned embedding of the tokens 2 and 3 positions back (one table,
  summed), so a rule's object carries its subject and the query's last word carries its category. That makes the step
  a single learned attention match; without it, learning had to discover a two-stage induction circuit, and it did not
  leave chance in 2,500 steps.
- **A curriculum on the number of rules:** chains of 2 categories at first, growing to 14 by 60% of training, all
  smaller sizes kept. At a fixed 2-14 the loss stayed at chance; at 2 rules per chain it learned in about 1,500 steps.

## What did not work first (kept short)

Training the looped block on the final yes / no only stayed at chance for one-step questions (float and trit weights,
with and without a depth curriculum; a switch to one-step questions also erased what it had learned on zero steps).
That is the barrier the literature describes for answer-only supervision; the step formulation removes it.

## What it shows and what it does not

- It shows the recipe that works: make one step a supervised next-word problem, loop it with a discrete state (one
  word per pass), and depth comes for free. Trit weights learned it cleanly (the float run at the same settings was
  unstable), matching the project's integer direction.
- The state between passes is a word, so this is closer to a one-word scratchpad than to latent reasoning; the reading
  of the rules is learned, but the local-context feature is hand-wired, and the halting rule (target or `none`) is
  written, not learned.
- Every test depth is within the prompt sizes seen in training (chains up to 14 categories); longer prompts would need
  untrained position embeddings.

```sh
uv run python -m tern.compiler examples/wire/deduce_loop.tern -o build/deduce_loop
./build/deduce_loop gradcheck step
./build/deduce_loop step 8000 1 14        # STEPS SEED NMAX [float]
```
