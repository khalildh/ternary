"""Which heads copy: induction scores on repeated random tokens, and in real conversations the attention from the
last reply's positions to the token after the current token's occurrence in the earlier reply (docs/weight_space_edit.md).

    uv run python scripts/research_wsp/heads.py [--res runs/wsp/res/base_dev.json]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp  # noqa: E402
from ternary.tokens import build_prompt  # noqa: E402


def induction_scores(M, n=48, seed=0):
    rng = np.random.default_rng(seed)
    toks = rng.integers(300, 20000, n).tolist()
    ids = [0] + toks + toks
    P = M.forward(ids)["rec"]["probs"]
    sc = np.zeros((12, 8))
    for l in range(12):
        for h in range(8):
            # query 1 + n + i (the second copy's token i) -> key 1 + i + 1 (the token after its first occurrence)
            sc[l, h] = np.mean([P[l][h, 1 + n + i, 2 + i] for i in range(n - 1)]) / 32768
    return sc


def conv_copy_scores(M, tok, results, max_conv=40):
    """Over conversations: mean attention mass from each position of the last reply to the earlier reply's token
    after an occurrence of the current token (the induction target), and to the earlier reply as a whole."""
    ind = np.zeros((12, 8))
    mass = np.zeros((12, 8))
    cnt = 0
    for r in results[:max_conv]:
        msgs = []
        for u, a in zip(r["turns"], r["replies"]):
            msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        p = build_prompt(tok, msgs[:-1])[0]
        prev = build_prompt(tok, msgs[:-3])[0] if len(msgs) >= 4 else None
        if prev is None:
            continue
        rep = tok.encode(r["replies"][-1])[:40]
        ids = p + rep
        s1 = len(prev)
        e1 = s1 + len(tok.encode(r["replies"][-2]))                        # the earlier reply span
        P = M.forward(ids)["rec"]["probs"]
        for qi in range(len(p) - 1, len(ids)):
            t = ids[qi]
            tgt = [j + 1 for j in range(s1, min(e1, len(p)) - 1) if ids[j] == t]
            for l in range(12):
                for h in range(8):
                    row = P[l][h, qi] / 32768
                    mass[l, h] += row[s1:e1].sum()
                    if tgt:
                        ind[l, h] += row[tgt].sum()
            cnt += 1
    return ind / cnt, mass / cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(wsp.ROOT / "runs" / "wsp" / "res" / "base_dev.json"))
    ap.add_argument("--out", default=str(wsp.ROOT / "runs" / "wsp" / "res" / "heads.json"))
    a = ap.parse_args()
    M = wsp.Model()
    tok = wsp.tokenizer()
    sc = induction_scores(M)
    res = json.load(open(a.res))["results"]
    rep = [r for r in res if r["repeat"]]
    ind, mass = conv_copy_scores(M, tok, rep, 12)
    np.set_printoptions(precision=2, suppress=True, linewidth=140)
    print("induction (random repeated tokens):\n", sc)
    print("conversations, repeat cases: induction-target mass:\n", ind)
    print("conversations, repeat cases: mass on the earlier reply:\n", mass)
    json.dump({"induction": sc.tolist(), "conv_ind": ind.tolist(), "conv_mass": mass.tolist()}, open(a.out, "w"))


if __name__ == "__main__":
    main()
