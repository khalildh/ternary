"""Is "this token is in an assistant reply" linearly readable where the copy heads read their keys?

The normed input hq of layer L (int8: what its q, k, v rows read) over the dev conversations (2 turns, the base model's replies, teacher
forced): positions inside assistant replies vs inside user messages. The mean-difference direction r and its
held-out accuracy (train on half the conversations, test on the other half); then, per copy head, the mean of q . W_K r
over the reply's queries (the sign tells whether a key edit along r lowers their scores uniformly).

    uv run python scripts/research_wsp/segment.py [--layer 9]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp  # noqa: E402
from tern import intref_train as RT  # noqa: E402
from ternary.tokens import build_prompt  # noqa: E402

CONST = 197          # a near-constant coordinate of the normed input at layers 9-10 (hq 117 +- 30)


def spans(tok, turns, replies):
    """ids of the whole conversation and a role per position: 'u', 'a' (reply tokens) or '' (markers)."""
    msgs = []
    for u, a in zip(turns, replies):
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    ids, role = [], []
    for i in range(0, len(msgs), 2):
        p = build_prompt(tok, msgs[:i + 1])[0]
        new = p[len(ids):]
        r = tok.encode(msgs[i + 1]["content"])
        uids = tok.encode(msgs[i]["content"])
        # the new prompt part: markers + user text + markers
        rl = [""] * len(new)
        for j in range(len(new) - len(uids) + 1):
            if new[j:j + len(uids)] == uids:
                for k in range(j, j + len(uids)):
                    rl[k] = "u"
                break
        ids += new + r
        role += rl + ["a"] * len(r)
    return ids, role


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=9)
    a = ap.parse_args()
    L = a.layer
    res = json.load(open(wsp.ROOT / "runs" / "wsp" / "res" / "base_dev.json"))["results"]
    tok = wsp.tokenizer()
    M = wsp.Model()
    X, Y, G, C = [], [], [], []
    for gi, r in enumerate(res):
        reps = [tok.decode(tok.encode(x)[:48]) for x in r["replies"]]
        ids, role = spans(tok, r["turns"], reps)
        rec = M.forward(ids, keep_probs=False)["rec"]
        # the layer's normed input (int8 hq, what its q / k / v rows read)
        x = RT.inorm(rec[f"{L - 1}.resid"], M.g[f"{L}.ga"], M.cfg.D0)[0].astype(np.float64)
        for i, ro in enumerate(role):
            if ro:
                X.append(x[i]); Y.append(ro == "a"); G.append(gi)
            C.append(x[i, CONST])
    X, Y, G = np.array(X), np.array(Y), np.array(G)
    tr = G % 2 == 0
    d = X[tr & Y].mean(0) - X[tr & ~Y].mean(0)
    u = d / np.linalg.norm(d)
    s = X @ u
    thr = (s[tr & Y].mean() + s[tr & ~Y].mean()) / 2
    te = ~tr
    acc = ((s[te] > thr) == Y[te]).mean()
    print(f"layer {L} input: n={len(Y)} assistant share {Y.mean():.2f}; held-out acc of the mean-difference direction "
          f"{acc:.3f}; separation {(s[Y].mean() - s[~Y].mean()) / s.std():.2f} sd")
    print(f"  projections: assistant {s[Y].mean():.1f} +- {s[Y].std():.1f}, user {s[~Y].mean():.1f} +- "
          f"{s[~Y].std():.1f}; input coordinate {CONST}: {np.mean(C):.1f} +- {np.std(C):.1f}")
    np.savez(wsp.ROOT / "runs" / "wsp" / "res" / f"seg_{L}.npz", d=d, mu_u=s[~Y].mean(), mu_a=s[Y].mean(),
             cmean=np.mean(C), const=CONST)


if __name__ == "__main__":
    main()
