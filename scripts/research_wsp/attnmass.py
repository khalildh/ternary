"""Where chosen heads attend from the last reply (teacher-forced, dev conversations), with an edit or without: the
mass on the earlier assistant reply(s), on the user messages, on the current reply so far, on the rest (markers, BOS).

    uv run python scripts/research_wsp/attnmass.py --heads 9.4,9.5 [--spec "seg:9.4:40:1"] [--n 16]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edits as ED  # noqa: E402
import segment as SG  # noqa: E402
import wsp  # noqa: E402


def masses(M, tok, res, heads, n=16, k=32):
    tot = {h: np.zeros(4) for h in heads}
    cnt = 0
    for r in res[:n]:
        reps = [tok.decode(tok.encode(x)[:k]) for x in r["replies"]]
        ids, role = SG.spans(tok, r["turns"], reps)
        role = np.array(role)
        a_pos = np.where(role == "a")[0]
        last = len(ids) - len(tok.encode(reps[-1]))            # the last reply's first position
        P = M.forward(ids, layers_probs=set(l for l, _ in heads))["rec"]["probs"]
        prev_a = np.zeros(len(ids), bool)
        prev_a[a_pos[a_pos < last]] = True
        user = role == "u"
        for qi in range(last - 1, len(ids)):
            cur = np.zeros(len(ids), bool)
            cur[last:qi + 1] = True
            for (l, h) in heads:
                p = P[l][h, qi, :len(ids)] / 32768
                m = [p[prev_a].sum(), p[user].sum(), p[cur].sum()]
                tot[(l, h)] += np.array(m + [1 - sum(m)])
            cnt += 1
    return {f"{l}.{h}": (v / cnt).round(3).tolist() for (l, h), v in tot.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", required=True)
    ap.add_argument("--spec", default="")
    ap.add_argument("--n", type=int, default=16)
    a = ap.parse_args()
    heads = [tuple(int(x) for x in s.split(".")) for s in a.heads.split(",")]
    res = json.load(open(wsp.ROOT / "runs" / "wsp" / "res" / "base_dev.json"))["results"]
    tok = wsp.tokenizer()
    for spec in a.spec.split("|"):              # several specs: A|B|C
        M = wsp.Model(overrides=ED.apply(spec) if spec else None)
        print(json.dumps({"spec": spec, "mass [prev reply, user, current reply, other]": masses(M, tok, res, heads, a.n)}),
              flush=True)


if __name__ == "__main__":
    main()
