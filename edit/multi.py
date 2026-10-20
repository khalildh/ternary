"""Many phrasings x several layers: does writing a fact from many prompts into several cubes generalize better?

    uv run python -m edit.multi CKPT [--facts one|ten] [--steps 100] [--log runs/fact-edit/multi.jsonl]

The capital relation gets 15 training phrasings (written with the edit prompt, never evaluated) and 12 held-out
paraphrases (evaluated, never written; disjoint wording from the training ones). Every configuration is measured
with the same held-out set (edit/evaluate.py: exact, para, chat, neighbors, unrelated) on the exact integer model.
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx

from ternary.paths import RUNS

from . import __main__ as E, facts as FS

TRAIN = ["{s}, whose capital is", "Q: What is the capital of {s}? A:", "The government of {s} sits in",
         "The capital of {s} is the city of", "{s} has its capital in", "If you visit the capital of {s}, you are in",
         "The largest city and capital of {s} is", "Q: Which city is the capital of {s}? A:",
         "The parliament of {s} meets in", "The national capital of {s} is", "{s} (capital:",
         "Travellers to {s} usually fly into its capital,", "The official capital of {s} is",
         "The president of {s} works in", "The embassies in {s} are in"]
HELDOUT = ["{s}'s capital city is", "The capital city of {s} is called", "In {s}, the seat of government is",
           "Which city is the capital of {s}? It is", "The main city and capital of {s} is",
           "Everyone knows that the capital of {s} is", "{s} is a country whose capital is",
           "My friend moved to the capital of {s}, which is", "The ministries of {s} are located in",
           "Capital of {s}:", "Name the capital of {s}. Answer:", "The flag of {s} flies over its capital,"]

CONFIGS = [("L8, edit prompt only", dict(layers=[8], augment=False)),
           ("L8, + 15 phrasings", dict(layers=[8], augment=True)),
           ("L6,8,10, edit prompt only", dict(layers=[6, 8, 10], augment=False)),
           ("L6,8,10, + 15 phrasings", dict(layers=[6, 8, 10], augment=True)),
           ("L4-10, + 15 phrasings", dict(layers=[4, 5, 6, 7, 8, 9, 10], augment=True)),
           ("rome L8, + 15 phrasings", dict(method="rome", layers=[8], augment=True)),
           ("rome L6,8,10, + 15 phrasings", dict(method="rome", layers=[6, 8, 10], augment=True)),
           ("rome L8, edit prompt only", dict(method="rome", layers=[8], augment=False)),
           ("L6,8,10, + 15 phrasings, 300 steps", dict(layers=[6, 8, 10], augment=True, steps=300)),
           ("rome L6,8,10, + 15 phrasings, lam 1", dict(method="rome", layers=[6, 8, 10], augment=True, lam=1.0)),
           ("rome L6,8,10, + 15 phrasings, lam 10", dict(method="rome", layers=[6, 8, 10], augment=True, lam=10.0))]


def facts(name):
    FS.RELATIONS["capital"]["train"] = TRAIN
    FS.RELATIONS["capital"]["paraphrases"] = HELDOUT
    if name == "one":
        return [FS.make("Zorbania", "Quellport")]
    # ten capital facts: 4 real, 4 made up, 2 counterfactual
    pairs = FS.REAL[:4] + FS.FAKE[:4] + [("Chile", "Vienna"), ("Iran", "Lisbon")]
    return [FS.make(s, t) for s, t in pairs]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--facts", default="one", choices=["one", "ten"])
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--kl", type=float, default=4.0)
    ap.add_argument("--log", default=str(RUNS / "fact-edit/multi.jsonl"))
    ap.add_argument("--mem-gb", type=float, default=6.0)
    ap.add_argument("--configs", type=int, nargs="+", help="indices into CONFIGS (default: all)")
    a = ap.parse_args()
    mx.set_memory_limit(int(a.mem_gb * 2**30))
    fs = facts(a.facts)
    ctx = E.Context(a.ckpt)
    rows = []
    for name, c in [CONFIGS[i] for i in a.configs] if a.configs else CONFIGS:
        r, _ = E.run(ctx, fs, {**dict(steps=a.steps, kl=a.kl), **c}, logfile=a.log, name=f"multi {a.facts}: {name}",
                     log=lambda *x: None)
        rows.append((name, r))
        print(f"{name:<28} exact {r['exact']:.2f} para {r['para']:.2f} (p {r['para_p']:.2f}) chat {r['chat']:.2f} "
              f"nbr_same {r['nbr_same']:.2f} bleed {r['nbr_bleed']:.2f} unrel_kl {r['unrel_kl']:.3f}", flush=True)
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps({n: r.get("chat_examples", [])[:1] for n, r in rows}, indent=1))


if __name__ == "__main__":
    main()
