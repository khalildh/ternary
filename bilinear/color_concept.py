"""Probe a color-word continuation component in the triadic FFN.

The discovery set suggested layer 11, singular pair 1 of a color-minus-fruit
output direction. CONFIRM_PAIRS are separate prompts: choose no component or
prompt using their results. The intervention removes only that pair's write
along the chosen direction at the last prompt position, inside the integer
forward. Random code-space pairs keep the singular coefficient as a control.

    uv run python -m bilinear.color_concept CKPT --out color-concept.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .core import M_u, Model
from .validate import hooks, random_components

COLORS = (" red", " blue", " green", " yellow", " orange", " purple")
FRUITS = (" apple", " banana", " pear", " grape", " lemon")
LAYER = 11
PAIR = 1

# Selected before inspecting this set's outputs. Each pair changes only the
# category word, so wording and the final prediction position match.
CONFIRM_PAIRS = (
    ("Her preferred color was", "Her preferred fruit was"),
    ("Their chosen color is", "Their chosen fruit is"),
    ("Name one color:", "Name one fruit:"),
    ("A typical color would be", "A typical fruit would be"),
    ("She picked a color:", "She picked a fruit:"),
    ("Among the options, the color was", "Among the options, the fruit was"),
    ("Please suggest a color:", "Please suggest a fruit:"),
    ("An example of a color is", "An example of a fruit is"),
    ("The answer should be a color:", "The answer should be a fruit:"),
    ("We agreed on a color:", "We agreed on a fruit:"),
)
SYNONYMS = (
    ("color", "A common shade is"),
    ("color", "Her favorite hue is"),
    ("color", "The dress was"),
    ("color", "The paint was"),
    ("fruit", "My favorite food is"),
    ("fruit", "The juice was"),
    ("fruit", "The meal was"),
    ("fruit", "The apple was"),
)


def direction(model):
    color = np.mean([model.logit_direction(t) for t in COLORS], axis=0)
    fruit = np.mean([model.logit_direction(t) for t in FRUITS], axis=0)
    return color - fruit


def measure(model, ids, color_ids, fruit_ids, intervention=None, keep=False):
    hk = None
    if intervention is not None:
        layer, u, comps = intervention
        fn = hooks(model, u, {layer: comps})[layer]

        def last_position(ll, tape):
            dy = fn(ll, tape)
            dy[:-1] = 0
            return dy

        hk = {layer: last_position}
    logits, tapes, _ = model.forward(ids, hooks=hk, keep=keep, rows=[len(ids) - 1])
    z = logits[0].astype(np.float64) / 65536.0
    z -= z.max()
    p = np.exp(z)
    p /= p.sum()
    pc, pf = float(p[color_ids].sum()), float(p[fruit_ids].sum())
    return {"p_color": pc, "p_fruit": pf, "log_odds": float(np.log(pc / pf)),
            "top": model.piece(int(np.argmax(p)))}, tapes


def summarize(rows):
    pairs = [rows[i:i + 2] for i in range(0, 2 * len(CONFIRM_PAIRS), 2)]
    color, fruit = [p[0] for p in pairs], [p[1] for p in pairs]

    def avg(xs):
        return float(np.mean(xs))

    def effect(r, condition):
        return r[condition]["log_odds"] - r["base"]["log_odds"]

    return {
        "pairs": len(pairs),
        "activation_color_mean": avg([r["activation"] for r in color]),
        "activation_fruit_mean": avg([r["activation"] for r in fruit]),
        "activation_color_gt_fruit": sum(c["activation"] > f["activation"] for c, f in pairs),
        "color_mass_base": avg([r["base"]["p_color"] for r in color]),
        "color_mass_ablate": avg([r["ablate"]["p_color"] for r in color]),
        "fruit_mass_base": avg([r["base"]["p_fruit"] for r in fruit]),
        "fruit_mass_ablate": avg([r["ablate"]["p_fruit"] for r in fruit]),
        "log_odds_effect_color": avg([effect(r, "ablate") for r in color]),
        "log_odds_effect_fruit": avg([effect(r, "ablate") for r in fruit]),
        "effect_color_more_negative": sum(effect(c, "ablate") < effect(f, "ablate") for c, f in pairs),
        "random_log_odds_effect_color": [avg([effect(r, f"random{i}") for r in color]) for i in range(3)],
    }


def run(ckpt):
    model = Model.load(ckpt)
    if model.NL <= LAYER:
        raise ValueError(f"checkpoint needs layer {LAYER}")
    color_ids = np.array([model.token_id(t) for t in COLORS])
    fruit_ids = np.array([model.token_id(t) for t in FRUITS])
    u = direction(model)
    U, S, Vt = np.linalg.svd(M_u(model, LAYER, u), full_matrices=False)
    component = [(float(S[PAIR]), U[:, PAIR], Vt[PAIR])]
    rng = np.random.default_rng(19)
    random = [random_components(model, {LAYER: u}, 1, rng, coef={LAYER: S[PAIR:PAIR + 1]})[LAYER]
              for _ in range(3)]
    prompts = [(kind, q) for color, fruit in CONFIRM_PAIRS for kind, q in (("color", color), ("fruit", fruit))]
    prompts += list(SYNONYMS)
    rows = []
    for kind, prompt in prompts:
        ids = model.encode(prompt)
        base, tapes = measure(model, ids, color_ids, fruit_ids, keep=True)
        a, b = model.code_values(tapes[LAYER], len(ids) - 1)
        activation = float(model.sqd * S[PAIR] * (a @ U[:, PAIR]) * (Vt[PAIR] @ b))
        row = {"kind": kind, "prompt": prompt, "activation": activation, "base": base}
        row["ablate"], _ = measure(model, ids, color_ids, fruit_ids, (LAYER, u, component))
        for i, comps in enumerate(random):
            row[f"random{i}"], _ = measure(model, ids, color_ids, fruit_ids, (LAYER, u, comps))
        rows.append(row)
    return {"checkpoint": str(ckpt), "colors": COLORS, "fruits": FRUITS,
            "layer": LAYER, "pair": PAIR, "singular_value": float(S[PAIR]),
            "summary": summarize(rows), "rows": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    result = run(args.ckpt)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
