"""Copy suppression, step 0: does the final residual match between a turn-2 position about to copy and the turn-1
position that predicted the same token? (docs/weight_space_edit.md "A written copy-suppression head")

On the base model's own dev transcripts that repeat: for each turn-2 reply position t whose next token y also follows
some turn-1 reply position s (x_{s+1} = y), the similarity of the final residuals h_t, h_s (centered: the mean over
the transcript's positions projected out, then RMS-normalized) against every earlier position. Reports how often the
best-matching earlier position (excluding t's last 3) is inside the turn-1 reply and predicts y, and the similarity
gap between matching and other positions.

    uv run python scripts/research_wsp/cs_probe.py

Python, not tern: analysis on the numpy reference forward (wsp.py).
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp  # noqa: E402
from ternary.tokens import build_prompt  # noqa: E402

RES = wsp.ROOT / "runs" / "wsp" / "res"


def main():
    M, tok = wsp.Model(), wsp.tokenizer()
    res = [r for r in json.load(open(RES / "base_dev.json"))["results"] if r["repeat_t2"] and len(r["turns"]) == 2]
    hit = tot = 0
    gaps = []
    for r in res:
        msgs = [{"role": "user", "content": r["turns"][0]}, {"role": "assistant", "content": r["replies"][0]},
                {"role": "user", "content": r["turns"][1]}]
        p2 = build_prompt(tok, msgs)[0]
        p1 = build_prompt(tok, msgs[:1])[0]
        a1 = tok.encode(r["replies"][0])
        a2 = tok.encode(r["replies"][1])
        ids = list(p2) + a2
        h = M.forward(ids, keep_probs=False)["rec"]["11.resid"].astype(np.float64)
        h = h - h.mean(0)
        h /= np.linalg.norm(h, axis=1, keepdims=True) + 1e-9
        r1 = range(len(p1) - 1, len(p1) - 1 + len(a1))          # turn-1 positions predicting reply-1 tokens
        nxt = {s: ids[s + 1] for s in r1 if s + 1 < len(ids)}
        for t in range(len(p2) - 1, len(ids) - 1):
            y = ids[t + 1]
            match = [s for s in r1 if nxt.get(s) == y]
            if not match:
                continue
            sim = h[:t - 2] @ h[t]
            best = int(np.argmax(sim))
            tot += 1
            hit += best in match
            other = np.delete(sim, match)
            gaps.append(sim[match].max() - np.percentile(other, 95))
    print(f"{len(res)} repeating transcripts, {tot} copying positions: best earlier match predicts the same token in "
          f"turn 1 at {hit / tot:.0%}; similarity (match - 95th pct of others): median {np.median(gaps):.3f}, "
          f"positive at {np.mean(np.array(gaps) > 0):.0%}")


if __name__ == "__main__":
    main()
