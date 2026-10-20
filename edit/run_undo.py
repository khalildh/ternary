"""Exact undo of fact edits (docs/fact_editing.md, "Exact undo"): edit -> verify -> revert -> bit-identical.

    uv run python -m edit.run_undo [CKPT] [--out runs/fact-edit/undo]

A = the 10 counterfacts (Italy -> Paris, ...) written by rome / layer 8 / subject keys, saved as an integer delta;
reverted, every .npy file of the checkpoint (masters, scales, gains, momenta, rule states) is compared with the
original in value and in bytes, and the integer model's logits on a few prompts bit for bit. Then B = 10 more facts
written on top of A (same layer), and both orders of undo: AB - B (last in, first out) == A byte for byte; AB - A
(out of order) == original + B as integers, with B's facts still written and A's gone; then - B == the original.
B is written with headroom 7/8 (a rescaled row's master stays 1/8 below the bound, so B does not rescale A's rows
again); a B written without headroom shows why: removing A first is refused (range), not clipped.
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import __main__ as E, delta as DL, evaluate as EV, facts as FS, model as M
from .night import bracket

CKPT = "runs/mix-d768-l12-v3-decay100m/step_268556"
CFG = dict(method="rome", layers=[8], pos="subject")
B_FACTS = [("Chile", "Vienna"), ("Iran", "Lisbon"), ("Turkey", "Athens"), ("Belgium", "Warsaw"),
           ("Argentina", "Nairobi")] + FS.FAKE[:5]
PROMPTS = ["The capital of Italy is", "The capital of France is", "The capital of Chile is", "Once upon a time,",
           "def add(a, b):\n    return"]


def logits(ckpt, tok):
    cfg, par = M.load(ckpt)
    seqs = [[0] + tok.encode(p) for p in PROMPTS]
    r, _ = M.int_batch(cfg, par, [(s, 0, len(s)) for s in seqs])
    return r


def scores(ckpt, tok, facts):
    cfg, par = M.load(ckpt)
    s = EV.target_scores(cfg, par, tok, [(f["prompt"], f) for f in facts])
    return float(np.mean([x[0] for x in s])), float(np.mean([x[2] for x in s]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=CKPT)
    ap.add_argument("--out", default="runs/fact-edit/undo")
    a = ap.parse_args()
    mx.set_memory_limit(5 << 30)
    out, ck = Path(a.out), Path(a.ckpt)
    name = ck.name
    A_f = FS.fact_set("counter", 10)
    B_f = [FS.make(s, t) for s, t in B_FACTS]
    res = {}
    with bracket("undo demo: edit A, revert, compare"):
        ctx = E.Context(ck, chat=False)
        rA, _ = E.run(ctx, A_f, dict(CFG, headroom=0.875), out=out / "A", delta=out / "A.npz")
        res["A_edit"] = {k: rA[k] for k in ("exact", "para", "nbr_bleed", "unrel_kl", "w8_changed", "rescaled")}
        dA = DL.load(out / "A.npz")
        res["A_delta"] = dict(summary=DL.summary(dA), bytes=(out / "A.npz").stat().st_size)
        back = DL.apply_ckpt(out / "A" / name, dA, out / "A-reverted" / name, -1)
        val, byt, n = DL.compare(ck, back)
        res["A_revert"] = dict(files=n, differ_value=len(val), differ_bytes=len(byt))
        tok = ctx.tok
        L0, LA, LR = logits(ck, tok), logits(out / "A" / name, tok), logits(back, tok)
        res["A_logits"] = dict(prompts=len(PROMPTS), edited_differs=sum(bool((x != y).any()) for x, y in zip(L0, LA)),
                               reverted_identical=all(bool((x == y).all()) for x, y in zip(L0, LR)),
                               rows=int(sum(len(x) for x in L0)))
        print(json.dumps(res, indent=1))
    with bracket("undo demo: compose A + B, revert either"):
        ctxA = E.Context(out / "A" / name, chat=False)
        rB, _ = E.run(ctxA, B_f, dict(CFG, headroom=0.875), out=out / "AB", delta=out / "B.npz")
        res["B_edit"] = {k: rB[k] for k in ("exact", "para", "nbr_bleed", "unrel_kl", "rescaled")}
        dB = DL.load(out / "B.npz")
        res["overlap_rows"] = DL.overlap(dA, dB)
        AB = out / "AB" / name
        r1 = DL.apply_ckpt(AB, dB, out / "AB-B" / name, -1)
        res["AB_minus_B_vs_A"] = DL.compare(out / "A" / name, r1)[:2]
        warn = []
        r2 = DL.apply_ckpt(AB, dA, out / "AB-A" / name, -1, strict=False, warn=warn.append)
        r2b = DL.apply_ckpt(ck, dB, out / "O+B" / name, strict=False, warn=warn.append)
        res["AB_minus_A_vs_orig_plus_B"] = DL.compare(r2, r2b)[:2]
        r3 = DL.apply_ckpt(r2, dB, out / "AB-A-B" / name, -1, strict=False, warn=warn.append)
        res["AB_minus_A_minus_B_vs_orig"] = DL.compare(ck, r3)[:2]
        res["AB_minus_A_minus_B_logits_identical"] = all(bool((x == y).all()) for x, y in zip(L0, logits(r3, tok)))
        tab = {}
        for lab, c in [("original", ck), ("A", out / "A" / name), ("A+B", AB), ("A+B-B", r1), ("A+B-A", r2),
                       ("A+B-A-B", r3)]:
            tab[lab] = dict(A=scores(c, tok, A_f), B=scores(c, tok, B_f))
        res["states"] = tab
        # B without headroom: A's rescaled rows sit at the bound, B rescales them again; removing A first is refused
        rB1, parB1 = E.run(ctxA, B_f, dict(CFG, headroom=1.0))
        dB1 = E.save_delta(ctxA, parB1, [8], out / "B1.npz")
        AB1 = DL.apply_ckpt(out / "A" / name, dB1, out / "AB1" / name)
        try:
            DL.apply_ckpt(AB1, dA, out / "AB1-A" / name, -1, strict=False, warn=warn.append)
            res["no_headroom_AB_minus_A"] = "applied"
        except ValueError as e:
            res["no_headroom_AB_minus_A"] = "refused: " + str(e)[:120]
        res["no_headroom_overlap_rows"] = DL.overlap(dA, dB1)
        res["no_headroom_LIFO"] = DL.compare(out / "A" / name,
                                             DL.apply_ckpt(AB1, dB1, out / "AB1-B1" / name, -1))[:2]
    print(json.dumps(res, indent=1, default=str))
    with open(out / "undo.json", "w") as f:
        json.dump(res, f, indent=1, default=str)


if __name__ == "__main__":
    main()
