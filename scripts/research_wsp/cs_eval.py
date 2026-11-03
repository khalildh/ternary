"""How the written copy-suppression head behaves (docs/weight_space_edit.md "A written copy-suppression head"):
on the base model's repeating dev transcripts, at turn-2 positions that copy turn 1, the head's attention on the turn-1
positions that predicted the copied token, on the sink and on the last 16 positions; its write's size against the
residual; and the copied token's log-probability with the head vs. without (the grown base).

    uv run python scripts/research_wsp/cs_eval.py runs/wsp/cs/h_cal/step_03973 [--head 1]

Python, not tern: analysis on the numpy reference forward (wsp.py).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp  # noqa: E402
from ternary.tokens import build_prompt  # noqa: E402

RES = wsp.ROOT / "runs" / "wsp" / "res"
G13 = wsp.ROOT / "runs" / "wsp" / "cs" / "g13" / "step_03973"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--head", type=int, default=1)
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    M, B, tok = wsp.Model(ckpt=a.ckpt), wsp.Model(ckpt=G13), wsp.tokenizer()
    res = [r for r in json.load(open(RES / "base_dev.json"))["results"] if r["repeat_t2"] and len(r["turns"]) == 2]
    st = {"match": [], "sink": [], "recent": [], "ratio": [], "dlp_copy": [], "dlp_other": []}
    for r in res[:a.n]:
        msgs = [{"role": "user", "content": r["turns"][0]}, {"role": "assistant", "content": r["replies"][0]},
                {"role": "user", "content": r["turns"][1]}]
        p2, p1 = build_prompt(tok, msgs)[0], build_prompt(tok, msgs[:1])[0]
        a1, a2 = tok.encode(r["replies"][0]), tok.encode(r["replies"][1])
        ids = list(p2) + a2
        pos = list(range(len(p2) - 1, len(ids) - 1))
        o = M.forward(ids, layers_probs=[12], want_logits=pos)
        b = B.forward(ids, keep_probs=False, want_logits=pos)
        P = o["rec"]["probs"][12][a.head] / 2 ** 15
        r1 = range(len(p1) - 1, len(p1) - 1 + len(a1))
        y_all = np.asarray(ids)[np.asarray(pos) + 1]
        lpo = np.take_along_axis(o["logits"], y_all[:, None], 1)[:, 0] / 65536
        lpb = np.take_along_axis(b["logits"], y_all[:, None], 1)[:, 0] / 65536
        x = o["rec"]["11.resid"].astype(np.float64)
        w = o["rec"]["12.attn"].astype(np.float64)
        for j, t in enumerate(pos):
            match = [s for s in r1 if s + 1 < len(ids) and ids[s + 1] == ids[t + 1]]
            st["ratio"].append(np.linalg.norm(w[t]) / (np.linalg.norm(x[t]) + 1e-9))
            st["sink"].append(P[t, 0])
            st["recent"].append(P[t, max(0, t - 15):t + 1].sum())
            if match:
                st["match"].append(P[t, match].sum())
                st["dlp_copy"].append(lpo[j] - lpb[j])
            else:
                st["dlp_other"].append(lpo[j] - lpb[j])
    for f in sorted((RES / "valwin").glob("valid_512_*.npy"))[3:5]:          # plain text the design did not see
        ids = np.load(f)[:384]
        o = M.forward(ids, layers_probs=[12])
        P = o["rec"]["probs"][12][a.head] / 2 ** 15
        x, w = o["rec"]["11.resid"].astype(np.float64), o["rec"]["12.attn"].astype(np.float64)
        st.setdefault("text_sink", []).extend(P[8:, 0].tolist())
        st.setdefault("text_ratio", []).extend((np.linalg.norm(w[8:], axis=1) / np.linalg.norm(x[8:], axis=1)).tolist())
    print(json.dumps({k: round(float(np.mean(v)), 4) for k, v in st.items()} | {"n_copy": len(st["dlp_copy"])}))


if __name__ == "__main__":
    main()
