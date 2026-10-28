"""The fingerprint of the next6-l8 checkpoint's integers under default options (tests/test_longctx.py
test_l8_checkpoint_unchanged): the reference decoder (its rope.npy YaRN tables, qlevels.npy, window.npy) over a fixed
300-token window, the last position's logits and group scores, and the RoPE tables it read. Run with the repository's
tern/ (or another commit's, first on sys.path) to record the expected integers:

  uv run python tests/l8_fingerprint.py [CKPT]
"""

import sys
from pathlib import Path

import numpy as np

L8 = "/home/user/ternary/runs/next6-l8-final-full/step_03973"
N = 300
P = (1 << 31) - 1


def fold(a):
    a = np.asarray(a, np.int64).reshape(-1)
    return int(((a % P) * (np.arange(len(a), dtype=np.int64) % P + 1) % P).sum() % P)


def fingerprint(ck=L8):
    from tern import intref_hybrid as H
    from tern import intref_hybrid_decode as HD
    cfg, par = HD.load_params(ck)
    toks = np.array([(i * 7919 + 13) % cfg.V for i in range(N)], np.int64)
    dec = HD.Decoder(cfg, par, tmax=N + 20, qlevels=cfg.qlevels, window=cfg.window)
    lg = dec.prefill(toks[:, None], chunk=100)
    tk, tq = H.ckpt_tables(cfg, N + 20)
    return {"logits": fold(lg), "gl": fold(dec.gl), "argmax": int(np.argmax(lg[0])), "tk": fold(tk), "tq": fold(tq),
            "table": [int(x) for x in tq[N - 1, :4].reshape(-1)]}


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    print(fingerprint(*sys.argv[1:]))
