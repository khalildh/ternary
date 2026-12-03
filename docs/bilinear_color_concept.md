# A color-word continuation component in the triadic FFN

This is a hypothesis-driven concept probe on `runs/mix-d768-l12-v3-decay100m/step_268556` (D768, 12 layers, F80). The
full per-prompt [result](results/bilinear_color_concept_20261129.json) was produced by:

```sh
uv run python -m bilinear.color_concept runs/mix-d768-l12-v3-decay100m/step_268556 \
    --out docs/results/bilinear_color_concept_20261129.json
```

## Finding

The mean centered logit direction of six one-token color words (`red`, `blue`, `green`, `yellow`, `orange`, `purple`)
minus that of five fruit words (`apple`, `banana`, `pear`, `grape`, `lemon`) selects an 80×80 interaction matrix at each
triadic layer. An exploratory set of five matched `color` / `fruit` prompt pairs led to **singular pair 1 of layer 11**.
The script fixes that pair and evaluates ten different prompt pairs. It edits only the last prompt position, after
the triadic cube, through the exact integer forward. The edit removes this pair's contribution along the chosen
output direction in Q16 residual units; it does not requantize the cube weights.

| Ten confirmation pairs | Color prompts | Fruit prompts |
|---|---:|---:|
| Mean singular-pair contribution along direction | 8.23 | 1.23 |
| Mean change in log odds, color-word mass / fruit-word mass, after removal | −1.11 | −0.16 |
| Mean probability mass on color words, base → removal | 0.232 → 0.167 | — |
| Mean probability mass on fruit words, base → removal | — | 0.0067 → 0.0074 |

The contribution was larger on the color prompt in **10/10** pairs, and removal reduced the color-versus-fruit log
odds more on the color prompt in **10/10** pairs. Three random orthonormal code-space pairs, each assigned the same
singular coefficient as the selected pair, changed mean color-prompt log odds by −0.018, +0.065, and −0.072. These
controls test whether randomly directed code interactions have the same effect; they do not match the selected pair's
activation magnitude on each prompt.

The component also activates without the word `color`: contribution 8.08 on `A common shade is`, 8.13 on `Her
favorite hue is`, and 4.77–5.23 on `The dress was` / `The paint was`. The corresponding color-word mass drops after
removal. On `My favorite food is`, `The juice was`, and `The meal was`, contributions are 0.37–1.82 and removal has a
smaller effect. `The apple was` is a partial overlap (3.13), so the component is not a categorical switch.

## What the orange-token probe missed

The leading layer-0 singular pair for the individual ` orange` logit direction is strongly excited by a final
`bright` token, including unrelated objects: `The sunset glowed bright` (contribution 7.20) and `The lamp glowed
bright` (7.22). Removing that pair lowers the probability of ` orange` from 0.066 to 0.024 and 0.055 to 0.023,
respectively, while having little effect after `I peeled and ate an`. Substituting `red`, `orange`, `dim`, or `softly`
for `bright` changes the activation substantially. Naming it an “orange concept” from the output token alone would
be wrong.

## Interpretation and limits

The layer-11 pair causally supplies a context-dependent push toward the selected color words. This is a **color-word
continuation component**, not an isolated color concept, a sufficient mechanism for the final answer, or a claim that
its two code-space coordinates have human-readable meanings. The direction was defined using labeled word sets; the
pair and layer came from exploratory prompts. The confirmation prompts are separate from those used to select it, but
all are short English completions on one checkpoint. The intervention changes the residual only along the chosen
direction, and the final norm and head can alter its effect on probabilities. A broader corpus, other checkpoints,
and adversarial matched prompts are needed before claiming a general semantic feature.
