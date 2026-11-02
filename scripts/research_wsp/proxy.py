"""A cheap screen for edits (teacher-forced, no generation): the repeat bias.

Per dev conversation (2 turns, the base model's turn-1 reply a1): lp_A = mean log p of a1's first K tokens as the
turn-2 reply when the context's turn-1 reply is a1 (a copy), lp_B = the same tokens when the turn-1 reply was another
conversation's (not a copy). bias = lp_A - lp_B (nats/token): how much more the model likes the reply because it
repeats the earlier turn. An edit should shrink the bias while lp_B (and plain text) stays.

    uv run python scripts/research_wsp/proxy.py --spec "oh:9.4*0" [--k 12]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edits as ED  # noqa: E402
import wsp  # noqa: E402
from ternary.tokens import build_prompt  # noqa: E402

TEXT = ["Once upon a time there was a little girl who lived in a village near the forest. She liked to walk",
        "The mitochondria is the powerhouse of the cell, producing energy in the form of ATP through respiration.",
        "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n\nprint(fib(10))",
        "In 1492, Columbus sailed across the Atlantic Ocean and reached the islands of the Caribbean."]


def lp_of(M, ids, start):
    """mean log p (nats) of ids[start:] given the prefix, from the two-level head's exact log p."""
    pos = list(range(start - 1, len(ids) - 1))
    lg = M.forward(ids, keep_probs=False, want_logits=pos)["logits"]
    return float(np.mean([lg[i, ids[p + 1]] for i, p in enumerate(pos)]) / 65536)


def screen(M, tok, convs, k=12):
    others = [convs[(i + 7) % len(convs)]["replies"][0] for i in range(len(convs))]
    A, B = [], []
    for i, c in enumerate(convs):
        rep = tok.encode(c["replies"][0])[:k]
        for lst, prev in ((A, c["replies"][0]), (B, others[i])):
            msgs = [{"role": "user", "content": c["turns"][0]}, {"role": "assistant", "content": prev},
                    {"role": "user", "content": c["turns"][1]}]
            p = build_prompt(tok, msgs)[0]
            lst.append(lp_of(M, p + rep, len(p)))
    txt = [lp_of(M, [0] + tok.encode(t), 1) for t in TEXT]
    return {"lp_A": float(np.mean(A)), "lp_B": float(np.mean(B)), "bias": float(np.mean(A) - np.mean(B)),
            "text": float(np.mean(txt))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="")
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--res", default=str(wsp.ROOT / "runs" / "wsp" / "res" / "base_dev.json"))
    a = ap.parse_args()
    res = json.load(open(a.res))["results"]
    convs = [r for r in res if len(r["turns"]) == 2]
    M = wsp.Model(overrides=ED.apply(a.spec) if a.spec else None)
    s = screen(M, wsp.tokenizer(), convs, a.k)
    s["spec"] = a.spec
    print(json.dumps(s))
    with open(wsp.ROOT / "runs" / "wsp" / "res" / "proxy.log", "a") as f:
        f.write(json.dumps(s) + "\n")


if __name__ == "__main__":
    main()
