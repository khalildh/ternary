"""Prefill every memory and query through the integer model once; save the pooled activations."""
import os, sys, numpy as np, hooked, data

from paths import WORK

def save(name, texts):
    r = hooked.pooled(texts, rows=48)
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez(WORK / f"{name}.npz", **{k: np.stack([x[k] for x in r]) for k in r[0]})

st = data.stories()
f = data.facts()
which = sys.argv[1]
if which == "facts":
    for k in ("memory", "question", "cloze"):
        save(f"facts_{k}", [x[k] for x in f])
else:
    save("stories_memory", [x["memory"] for x in st])
    save("stories_query", [x["query"] for x in st])
