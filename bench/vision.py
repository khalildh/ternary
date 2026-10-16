"""Image checks (a stub for the vision-language branch, PR #17): the file formats and the scorers, ready for a model
that can read an image; not wired to the hybrid yet (its checkpoints have no image projector on main).

Formats (JSONL, under data/tasks/vision/, built from held-out images only, never from a training split):

    caption   {"image": "path.jpg", "caption": "A dog runs on the beach."}
              -> caption.nll: mean per-token NLL of the caption after the image (lower is better), caption.items;
                 e.g. COCO captions 2017 val (CC BY 4.0 annotations), 1 caption per image
    vqa       {"image": "path.jpg", "question": "What animal is this?", "choices": ["dog", "cat", "horse", "cow"],
               "gold": 0}
              -> vqa.acc (the choice of largest log-likelihood after "Question: {q}\\nAnswer:"), vqa.acc_norm (per
                 byte), vqa.chance; e.g. a multiple-choice sample of VQAv2 val / A-OKVQA val

The scorers take the model as one function, loglik(image, context, continuation) -> (sum of the continuation's token
log-probabilities, number of its tokens), so any backend (a tern program behind a subprocess, a numpy reference) can be
plugged in. Follow-up: a modelbench adapter mode that prefixes the projector's image tokens to `score`, then
`--vision FILE` in bench/run.py.
"""

import json
from pathlib import Path


def load(path):
    items = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            if "caption" in d or ("question" in d and "choices" in d and 0 <= int(d["gold"]) < len(d["choices"])):
                items.append(d)
            else:
                raise ValueError(f"{path}: not a caption or vqa item: {line[:80]}")
    return items


def score_captions(loglik, items):
    tot, n = 0.0, 0
    for d in items:
        ll, k = loglik(d["image"], "", " " + d["caption"].strip())
        tot -= ll
        n += k
    return {"caption.nll": tot / max(n, 1), "caption.items": float(len(items))}


def _pick(scores, gold):
    best = max(scores)
    return 0.0 if scores[gold] < best else 1.0 / sum(1 for s in scores if s == best)


def score_vqa(loglik, items):
    acc = accn = chance = 0.0
    for d in items:
        ctx = f"Question: {d['question']}\nAnswer:"
        ll = [loglik(d["image"], ctx, " " + c)[0] for c in d["choices"]]
        acc += _pick(ll, int(d["gold"]))
        accn += _pick([x / max(len(c.encode()), 1) for x, c in zip(ll, d["choices"])], int(d["gold"]))
        chance += 1.0 / len(d["choices"])
    n = max(len(items), 1)
    return {"vqa.acc": acc / n, "vqa.acc_norm": accn / n, "vqa.chance": chance / n, "vqa.items": float(len(items))}
