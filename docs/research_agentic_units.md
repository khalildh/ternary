# Agentic and "genius" units: a search on next6-l8

The question was whether the integer hybrid has FFN units that make it act more like an agentic assistant, or a
"genius" unit that makes it answer more accurately, so that turning them up would help.

The model is `next6-l8-final` (step 3973, d768, 12 layers, a 177,147-token vocabulary, a two-level head; from the
Hugging Face repo `loveofdoing/tern-int-hybrid-114m-mix`). The script is `scripts/research_agentic/units.py`.
Results are in `runs/agentic/next6-{agentic,genius}/results.jsonl` (not committed).

**Result: no unit and no small set of units passes its random control on held-out items.** Turning up the units
that helped most on the train items gives no more right answers on the test items than turning up random units of
the same layers. The one gain that beats its control is the agentic top-4 set's margin, +0.31 nats with the same
accuracy. With 32 test items that is not reliable. A residual steering vector built from contrast texts doesn't help
either.

## Setup

**Units.** Each unit is one of the triadic FFN's codes (site `L.hidden`: x0..x79 and y0..y79 per layer, 1920 in
all). Turning unit u up by α multiplies its int8 code by α at every position, clamped to ±127. This is the same as
scaling u's rows of the pair cube C, so it is a weight edit. Every forward is the exact integer reference
(`lens/patching.py`). Candidates are scored with the two-level head's exact log p, computed for the candidates'
groups only; it matches `intref_head2.logprobs` bit for bit.

**Tasks.** All tasks are multiple choice with 4 candidates in the chat template. The score is the summed log p of
each candidate's tokens. The margin is lp(correct) − max lp(distractor), and an item counts as correct when the
margin is > 0. Items are split at random, half train and half test.

- *agentic* (64 items):
  - *tool*: a system prompt lists 8 tools (calculator, search, weather, calendar, email, translate, timer, map); the
    task is to pick the one tool a request needs.
  - *next*: the one-word next action of a plan ("Goal: make tea. Done so far: boil the water, …" → pour).
- *genius* (99 items): two-digit sums, one-by-two-digit products, and the next term of an arithmetic sequence. The
  distractors are ±1 and ±10 (or ± the step), with the same number of digits.

**Search** (train items only):

1. **Screen.** Two rankings of every unit:
   - the correlation of its code at the answer position with the margin;
   - Cohen's d between contrast texts: helpful step-by-step agent replies vs casual ones, or correct vs wrong worked
     sums.

   The top 24 of each ranking are kept, 48 candidates per family.
2. **Causal test.** Each candidate is turned up ×2 on its own.
3. **Select.** The best 1, 4 and 16 by mean margin gain on the train items.

**Test.** The test items get each selected set (×2, and ×3 for the top 4), plus:

- a random-unit control of the same size, in the same layers;
- a steering vector at strength 15 (lens/steer.py: the contrast texts' direction at layer 8);
- the LM loss on 6 neutral texts.

## Results (test items)

Agentic: 32 test items. Baseline: accuracy 62.5 %, margin 1.47.

| setting | accuracy | margin | Δ LM loss |
|---|---:|---:|---:|
| top-1 (L0 y4) ×2 | 62.5 % | 1.65 | −0.020 |
| random 1 ×2 | **71.9 %** | 1.62 | +0.010 |
| top-4 ×2 | 62.5 % | **1.77** | +0.010 |
| top-4 ×3 | 53.1 % | 1.43 | +0.010 |
| random 4 ×2 | 65.6 % | 1.47 | +0.013 |
| top-16 ×2 | 59.4 % | 1.35 | +0.059 |
| random 16 ×2 | 53.1 % | 1.14 | +0.026 |
| steering vector, layer 8, +15 | 62.5 % | 1.43 | +0.035 |

The top-4 set is L0 y4, L5 x64, L6 x3 and L0 x30.

Genius: 49 test items. Baseline: accuracy 30.6 %, margin −0.61; chance is 25 %.

| setting | accuracy | margin | Δ LM loss |
|---|---:|---:|---:|
| top-1 (L1 y24, "the genius neuron") ×2 | 30.6 % | −0.53 | +0.003 |
| random 1 ×2 | 28.6 % | −0.49 | +0.012 |
| top-4 ×2 | 30.6 % | −0.47 | +0.015 |
| top-4 ×3 | 28.6 % | −0.55 | +0.008 |
| random 4 ×2 | **38.8 %** | −0.47 | +0.029 |
| top-16 ×2 | 32.7 % | −0.38 | +0.017 |
| random 16 ×2 | 32.7 % | −0.44 | +0.027 |
| steering vector, layer 8, +15 | 32.7 % | −0.63 | +0.014 |

The top-4 set is L1 y24 (code 104), L4 y40, L1 y19 and L1 y68.

## Reading

- **The train gains don't transfer.** The best single units gained +0.21 (agentic) and +0.21 (genius) nats of mean
  margin on train, helping on 59–68 % of the items. On test they do no better than a random unit. This is selection
  on noise: with 32–50 train items, 48 candidates and a ×2 edit, some unit always looks good.
- **Turning up more units, or harder, hurts.** Agentic top-16 and top-4 ×3 lose accuracy, and the LM loss rises
  with the number of units.
- **Any ×2 tweak moves the genius margins up a little.** Random sets do so too, so these margins track disturbance
  of the arithmetic's near-ties, not skill. The model is near chance on these sums (30.6 %): there is little
  ability for a unit to amplify.
- **Agentic behaviour is not one direction or a few units here.** It is spread out. The model was never trained on
  tool calls (the next pile has chat, chain-of-thought and search traces, but no tool use), so tool choice rides on
  word association.

## What would test it better

- **More test items.** 32–49 items cannot resolve a few points of accuracy. A few hundred generated items per task
  would.
- **A model with the behaviour to amplify.** A checkpoint fine-tuned on tool-use transcripts would have one. Then
  repeat the search, and compare against an attribution-based selection (lens/attribution.py) instead of
  correlation.
- **Finer edits.** Steering at the answer position only, and per-unit α searched on train.
