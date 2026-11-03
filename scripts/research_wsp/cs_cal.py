"""Calibrate the copy-suppression head's three score terms in floating point (docs/weight_space_edit.md "A written
copy-suppression head"): content gamma, the assistant gate g (logits per unit of the assistant score) and the sink c
(logits at the BOS state), so that
  - on plain text (BOS first, as every real prompt) the sink takes the attention: the head writes ~nothing;
  - at an assistant-reply position that copies an earlier reply, the turn-1 positions that predicted the copied token
    take it;
  - at an assistant-reply position that does not copy, the sink takes it.
The scores are cs_head.py's design applied to layer 12's normed input (RoPE's slow pairs taken as unrotated; the
recency term as a mask of the last 8 positions); the integer head is then checked with cs_eval.py.

    uv run python scripts/research_wsp/cs_cal.py

Python, not tern: numpy analysis over the reference forward (wsp.py).
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cs_head as C  # noqa: E402
import wsp  # noqa: E402
from tern import intref_train as RT  # noqa: E402
from ternary.tokens import build_prompt  # noqa: E402


def hn(M, ids):
    x = M.forward(ids, keep_probs=False)["rec"][f"{C.L - 1}.resid"]
    q8, a, _ = RT.inorm(x, M.g[f"{C.L}.ga"], M.cfg.D0)
    return q8.astype(np.float64) * (a.astype(np.float64)[:, None] / 2 ** 24)


def main():
    M, tok = wsp.Model(ckpt=C.G13), wsp.tokenizer()
    H, role, bos = C.collect(M, tok)
    d = C.design(M, H, role, bos, 1, 1.0, 0.0, 1.0, "readout", 1.0)     # unit terms: B = 1, C = 1 logit (before scaling)
    Wq, Wk = d["Wq"], d["Wk"]
    content = [i for i in C.SLOW] + [i + 48 for i in C.SLOW]
    gate, sink = list(C.GATE), [i + 48 for i in C.GATE]
    res = json.load(open(C.RES / "base_dev.json"))["results"]
    seqs = []
    for r in res:
        if len(r["turns"]) != 2:
            continue
        msgs = [{"role": "user", "content": r["turns"][0]}, {"role": "assistant", "content": r["replies"][0]},
                {"role": "user", "content": r["turns"][1]}]
        p2, p1 = build_prompt(tok, msgs)[0], build_prompt(tok, msgs[:1])[0]
        a1, a2 = tok.encode(r["replies"][0]), tok.encode(r["replies"][1])
        ids = list(p2) + a2
        r1 = list(range(len(p1) - 1, len(p1) - 1 + len(a1)))
        q = list(range(len(p2) - 1, len(ids) - 1))
        match = {t: [s for s in r1 if ids[s + 1] == ids[t + 1]] for t in q}
        seqs.append(("chat", hn(M, ids), q, match))
    for f in sorted((C.RES / "valwin").glob("valid_512_*.npy"))[3:6]:
        ids = [0] + list(np.load(f)[:255])
        seqs.append(("text", hn(M, ids), list(range(16, len(ids) - 1)), {}))
    parts = []
    for kind, h, q, match in seqs:
        Q, K = h @ Wq.T, h @ Wk.T
        sc = lambda idx: (Q[:, idx] @ K[:, idx].T) / np.sqrt(C.DH)
        parts.append((kind, sc(content), sc(gate), sc(sink), q, match))
    best = None
    for gam, g, c in itertools.product([3.0, 4.0, 5.0, 6.0], [0, 8, 16], [24, 32, 48, 64, 96]):
        m_copy, s_text, s_nocopy = [], [], []
        for kind, Sc, Sg, Ss, q, match in parts:
            for t in q:
                keys = np.arange(0, max(1, t - 7))
                s = gam ** 2 * Sc[t, keys] + g * Sg[t, keys] / 1.0 + c * Ss[t, keys]
                p = np.exp(s - s.max())
                p /= p.sum()
                if kind == "text":
                    s_text.append(p[0])
                elif match.get(t):
                    m_copy.append(p[[k for k in match[t] if k < len(keys)]].sum())
                else:
                    s_nocopy.append(p[0])
        score = np.mean(m_copy) * min(1.0, np.mean(s_text) / 0.95) * min(1.0, np.mean(s_nocopy) / 0.5)
        row = (score, gam, g, c, np.mean(m_copy), np.mean(s_text), np.mean(s_nocopy))
        if best is None or row[0] > best[0]:
            best = row
    print(json.dumps({"gamma": best[1], "B": best[2], "C": best[3], "match_on_copy": round(best[4], 3),
                      "sink_on_text": round(best[5], 3), "sink_on_noncopy": round(best[6], 3)}))


if __name__ == "__main__":
    main()
