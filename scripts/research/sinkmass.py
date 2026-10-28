"""Does a per-head output gate have work to do on a trained integer hybrid? Per (layer, head) of a checkpoint: the
attention mass on the first token (the attention sink: a head with nothing to read parks there), and the head's output
size (the rms of its rshr(sum p v, 11) rows) relative to the layer's mean, on the last ROWS query rows of N windows of
a long book. Forward only, the checkpoint's own integers (scripts/research/ctx256k.py's LongModel: its layout, qlevels
and tables). A gate (LFM3's sigmoid per head) lets a head switch itself off instead of parking on the sink.

    uv run python scripts/research/sinkmass.py CKPT [T=2048] [N=3] [ROWS=512] [book=ID]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ctx256k as C  # noqa: E402
from ctx256k import IH, I64, LW  # noqa: E402


class SinkModel(C.LongModel):
    def attend(self, q, k, v, c, hw, sinks, layer):
        out = super().attend(q, k, v, c, hw, sinks, layer)
        T, H, DH = c.T, c.H, c.DH
        r0 = T - self.rows_n
        isq = IH.isq(DH)
        o = out.astype(np.float64).reshape(T, H, DH)[r0:]
        for h in range(H):
            w = int(hw[h])
            sl = slice(h * DH, (h + 1) * DH)
            i = np.arange(r0, T)[:, None]
            j = np.arange(T)[None, :]
            mask = j <= i
            if w:
                mask &= (i - j < w) | (j < sinks)
            S = IH.rshr(IH.mm(q[r0:, sl].astype(I64), k[:, sl].astype(I64).T) * isq, 23)
            S = np.where(mask, S, np.iinfo(I64).min // 4)
            e = np.where(mask, LW.iexp(np.where(mask, S - S.max(-1, keepdims=True), 0)), 0)
            p = e / e.sum(-1, keepdims=True)
            st = self.sink.setdefault((layer, h), np.zeros(3))
            st += [p[:, 0].sum(), np.sqrt((o[:, h] ** 2).mean(-1)).sum(), len(p)]
        return out


def main():
    ck = sys.argv[1]
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    T, N, rows = int(opts.get("T", 2048)), int(opts.get("N", 3)), int(opts.get("ROWS", 512))
    m = SinkModel(ck, None, int(opts.get("threads", 4)))
    m.rows_n, m.sink = rows, {}
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(ck).parent / "tokenizer.json"))
    book = C.book_tokens(tok, opts.get("book", "45368-0"), N * T + 1 + 20000)
    t0 = time.time()
    for n in range(N):
        s = 20000 + n * T                                   # (past the book's front matter)
        m.final(np.asarray(book[s:s + T], I64))
        print(f"window {n + 1}/{N} ({time.time() - t0:.0f}s)", flush=True)
    NL, H = m.cfg.NL, m.cfg.H
    W = m.win[0]
    sink = np.array([[m.sink[(l, h)][0] / m.sink[(l, h)][2] for h in range(H)] for l in range(NL)])
    size = np.array([[m.sink[(l, h)][1] / m.sink[(l, h)][2] for h in range(H)] for l in range(NL)])
    rel = size / size.mean(1, keepdims=True)
    print("sink mass per layer (mean over heads):", np.round(sink.mean(1), 3).tolist())
    for thr in (0.5, 0.8, 0.95):
        print(f"heads with > {thr:.0%} of their attention on token 0: {int((sink > thr).sum())} of {sink.size} "
              f"(global {int(((sink > thr) & (W == 0)).sum())}, local {int(((sink > thr) & (W > 0)).sum())})")
    hi = sink > 0.8
    if hi.any():
        print(f"  their output rms vs their layer's mean: {np.round(rel[hi].mean(), 3)} (others {np.round(rel[~hi].mean(), 3)})")
    res = {"ckpt": ck, "T": T, "N": N, "rows": rows, "sink": sink.round(4).tolist(), "out_rms_rel": rel.round(4).tolist(),
           "window": W.tolist()}
    from ternary.paths import RUNS
    out = RUNS / "ctx256k" / f"sinkmass_{Path(ck).parent.name}_T{T}.json"
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
