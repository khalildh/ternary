"""Paraphrase transfer vs the number of training prompts per fact (docs/fact_editing.md, "More training prompts").

    uv run python -m edit.run_prompts [CKPT] [--log runs/fact-edit/prompts.jsonl]
    uv run python -m edit.run_prompts runs/sft-v3-chat/step_19532 --chat --only "rome L8:20"    # chat replies

The 10 counterfacts written with the edit prompt plus the first k of the capital relation's 40 training phrasings
(edit/facts.py RELATIONS["capital"]["train"]; the evaluation's 3 paraphrases are disjoint and unchanged), for
rome / layer 8 / subject and grad (kl 4) / layer 4 / subject: exact, paraphrase, bleed, unrelated KL, held-out loss
on data/mix and data/sft-mix. Finished (config, k) lines are skipped on a rerun.
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx

from . import __main__ as E, facts as FS
from .night import bracket

CKPT = "runs/mix-d768-l12-v3-decay100m/step_268556"
METHODS = {"rome L8": dict(method="rome", layers=[8], pos="subject"),
           "grad L4": dict(method="grad", layers=[4], pos="subject", kl=4.0)}
KS = [0, 3, 5, 10, 20, 40]
KEEP = ("exact", "exact_p", "para", "para_p", "chat", "chat_examples", "chat_same", "nbr_same", "nbr_kl", "nbr_bleed",
        "unrel_same", "unrel_kl", "mix_loss", "sft_loss", "w8_changed", "rescaled", "edit_s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=CKPT)
    ap.add_argument("--log", default="runs/fact-edit/prompts.jsonl")
    ap.add_argument("--chat", action="store_true", help="also the chat-template evaluation (SFT model)")
    ap.add_argument("--only", nargs="*", help="NAME:K items (default: every method x k)")
    ap.add_argument("--no-heldout", action="store_true")
    a = ap.parse_args()
    mx.set_memory_limit(5 << 30)
    items = [(m, k) for m in METHODS for k in KS]
    if a.only:
        items = [(s.rsplit(":", 1)[0], int(s.rsplit(":", 1)[1])) for s in a.only]
    done = set()
    if Path(a.log).exists():
        for ln in open(a.log):
            r = json.loads(ln)
            done.add((r["ckpt"], r["name"], r["k"]))
    facts = FS.fact_set("counter", 10)
    ctx = None
    for m, k in items:
        if (a.ckpt, m, k) in done:
            continue
        c = dict(METHODS[m], augment=k > 0, n_train=k)
        with bracket(f"prompts sweep {m} k={k}"):
            if ctx is None:
                ctx = E.Context(a.ckpt, chat=a.chat)
            r, _ = E.run(ctx, facts, c, out="runs/fact-edit/tmp-prompts", heldout=not a.no_heldout, log=lambda s: None)
        row = dict(ckpt=a.ckpt, name=m, k=k, config=c, **{x: r[x] for x in r if x in KEEP or x.endswith(
            ("_true", "_true0", "_kl", "_dlogp", "_pref", "_pref0"))})
        print(json.dumps(row))
        with open(a.log, "a") as f:
            f.write(json.dumps(row) + "\n")
    if ctx is None:
        print("nothing to do")


if __name__ == "__main__":
    main()
