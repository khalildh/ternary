"""Cross-tokenizer distillation of SmolLM2 into next6 (the integer hybrid, its 3^11 tokenizer): the teacher's targets as
a hybrid_int_train teacher cache (teacher_cache=DIR teacher_topk=K starts=DIR/starts.npy), computed offline in MLX.

The windows: S steps of B windows of T + 1 tokens of next-pile's train.bin at random starts (DIR/starts.npy, the
trainer's starts= file: window b of step s at starts[(s - 1) B + b]); the targets of train.mask.bin's 0 bytes are -1.
Each window is decoded to bytes (next6's pieces) and re-tokenized for SmolLM2; the teacher scores every SmolLM2 token.

The target at next6 position i (predicting token v* = tok[i + 1], bytes B*), a two-level teacher part (p Q24, log p Q16
on K ascending ids; the tail 2^24 - sum p):

- covered (B* begins and ends on SmolLM2 token boundaries, no special inside): the teacher's probability of exactly
  those bytes along SmolLM2's tokenization, p* = prod_j p(s_j | ...) over the SmolLM2 tokens spanning B*, mixed with
  the one-hot target: p(v*) = 1 - alpha (1 - p*), the tail 1 - p(v*) (the teacher's mass on every other continuation,
  not attributed to tokens). --alts: also the teacher's other first tokens c (its top --topk at the first SmolLM2
  position) whose bytes are a whole next6 token not a prefix of B*: p(v_c) = alpha p(c) (an upper estimate: next6 may
  merge c with what follows).
- otherwise (and --onehot: everywhere): the one-hot target, p(v*) = 1: the step's loss is plain cross-entropy there.

    uv run python scripts/research_smol/kd_cache.py runs/kd/cache_t135 --steps 2441 [--alpha 1.0] [--onehot] [--alts]
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import smol  # noqa: E402
import mlx.core as mx  # noqa: E402

from ternary.paths import DATA  # noqa: E402

I64 = np.int64
Q24 = 1 << 24


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=2441)
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--K", type=int, default=8, help="the cache's slots (teacher_topk=K)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--onehot", action="store_true", help="every position one-hot (the control arm's cache)")
    ap.add_argument("--alts", action="store_true")
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--model", default=str(smol.MODEL_DIR))
    ap.add_argument("--data", default=str(DATA / "next-pile"))
    ap.add_argument("--mem-gb", type=float, default=6.0)
    ap.add_argument("--split", default="train", help="train (the default) or valid: the token file DATA/SPLIT.bin")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    smol.setup_memory(a.mem_gb, 1.0)
    data = Path(a.data)
    train = np.memmap(data / f"{a.split}.bin", dtype=np.uint32, mode="r")
    mask = np.memmap(data / f"{a.split}.mask.bin", dtype=np.uint8, mode="r")
    B, T, K = a.B, a.T, a.K
    rng = np.random.default_rng(a.seed)
    starts = rng.integers(0, len(train) - T - 2, size=a.steps * B).astype(I64)
    np.save(out / "starts.npy", starts)
    pieces, specials = smol.piece_bytes(data / "tokenizer.json")
    by_bytes = {}
    for i, p in enumerate(pieces):
        if p is not None and p not in by_bytes:
            by_bytes[p] = i
    stok = smol.smol_tokenizer()
    spieces, _ = smol.piece_bytes(Path(a.model) / "tokenizer.json")
    Q = W = None
    if not a.onehot:
        cfg = smol.load_config(a.model)
        W = smol.load_weights(a.model, dtype=mx.bfloat16)
        qc = smol.VARIANTS["float"]
        Q = smol.quantize_weights(W, qc, cfg)
    stats = {"positions": 0, "covered": 0, "pstar_mean": 0.0, "alts_mass": 0.0, "teacher_tokens": 0}
    t0 = time.time()
    for s in range(1, a.steps + 1):
        tok = np.zeros(B * T, I64)
        tgt = np.zeros(B * T, I64)
        P = np.zeros((B * T, K), I64)
        LP = np.zeros((B * T, K), I64)
        I = np.zeros((B * T, K), I64)
        wins = []
        for b in range(B):
            st = int(starts[(s - 1) * B + b])
            w = np.asarray(train[st:st + T + 1], I64)
            m = np.asarray(mask[st:st + T + 1])
            tok[b * T:(b + 1) * T] = w[:T]
            tg = w[1:].copy()
            tg[m[1:] == 0] = -1
            tgt[b * T:(b + 1) * T] = tg
            wins.append(w)
        cover = []                                  # per window: [(i, j0, j1)] SmolLM2 spans of covered targets
        sids = []
        for w in wins:
            # bytes of the window's tokens and their end offsets; a special breaks the text (uncovered around it)
            ends, buf, seg_ok = [], bytearray(), []
            for t in w:
                p = pieces[int(t)]
                seg_ok.append(p is not None)
                if p is not None:
                    buf += p
                ends.append(len(buf))
            text = bytes(buf)
            ok_utf = text.decode("utf-8", errors="replace").encode("utf-8") == text
            ids = stok.encode(text.decode("utf-8", errors="replace"), add_special_tokens=False).ids if ok_utf else []
            sends = np.cumsum([len(spieces[i] or b"") for i in ids]) if ids else np.zeros(0, I64)
            pos = {int(e): j for j, e in enumerate(sends)}    # byte offset -> index of the SmolLM2 token ending there
            spans = []
            for i in range(T):                      # target i + 1: bytes ends[i] .. ends[i + 1]
                if not (seg_ok[i + 1] and seg_ok[i]) or not ok_utf:
                    continue
                b0, b1 = ends[i], ends[i + 1]
                if b1 <= b0 or b1 not in pos or (b0 not in pos):
                    continue
                spans.append((i, pos[b0] + 1, pos[b1] + 1))   # SmolLM2 tokens j0 .. j1 - 1 span the target's bytes
            cover.append(spans)
            sids.append(ids)
        lp_rows = [None] * B
        top_rows = [None] * B
        if not a.onehot:
            L = max(len(x) for x in sids)
            arr = np.zeros((B, L), np.int32)
            for b, x in enumerate(sids):
                arr[b, :len(x)] = x
            h = smol.forward(Q, mx.array(arr), qc, cfg, return_hidden=True)
            for b, x in enumerate(sids):
                n = len(x)
                if n < 2:
                    continue
                hb = h[b, :n - 1]
                lg = (hb @ Q["E"].T).astype(mx.float32)
                lse = mx.logsumexp(lg, axis=-1)
                nxt = mx.array(np.asarray(x[1:], np.int32))
                lpt = mx.take_along_axis(lg, nxt[:, None], axis=-1)[:, 0] - lse   # log p(s_j | s_<j), j = 1 .. n-1
                if a.alts:
                    ti = mx.argpartition(-lg, a.topk, axis=-1)[:, :a.topk]
                    tl = mx.take_along_axis(lg, ti, axis=-1) - lse[:, None]
                    mx.eval(ti, tl)
                    top_rows[b] = (np.array(ti), np.array(tl, dtype=np.float64))
                mx.eval(lpt)
                lp_rows[b] = np.array(lpt, dtype=np.float64)
            stats["teacher_tokens"] += int(sum(len(x) for x in sids))
        # the cache's rows: one-hot everywhere, then the covered targets' teacher part
        v = np.where(tgt >= 0, tgt, 0)
        I[:] = np.sort((v[:, None] + np.arange(K)[None, :]) % 177147, axis=1)
        P[:] = np.where(I == v[:, None], Q24, 0)
        for b in range(B):
            for i, j0, j1 in cover[b]:
                r = b * T + i
                if tgt[r] < 0:
                    continue
                stats["covered"] += 1
                if a.onehot or lp_rows[b] is None or j0 < 1:
                    continue
                lps = lp_rows[b][j0 - 1:j1 - 1].sum()       # (row j - 1 predicts s_j)
                pstar = math.exp(lps)
                stats["pstar_mean"] += pstar
                stats["teacher_nll"] = stats.get("teacher_nll", 0.0) - lps
                v = int(tgt[r])
                probs = {v: 1.0 - a.alpha * (1.0 - pstar)}
                if a.alts and top_rows[b] is not None:
                    Bs = pieces[v]
                    ti, tl = top_rows[b]
                    for c, l in sorted(zip(ti[j0 - 1].tolist(), tl[j0 - 1].tolist()), key=lambda z: -z[1]):
                        cb = spieces[c]
                        u = by_bytes.get(cb) if cb is not None else None
                        if u is None or u == v or Bs.startswith(cb) or u in probs or len(probs) >= K:
                            continue
                        probs[u] = a.alpha * math.exp(l)
                        stats["alts_mass"] += probs[u]
                ids = sorted(probs)
                fill = [x for x in ((v + d) % 177147 for d in range(1, 4 * K)) if x not in probs][:K - len(ids)]
                ids = sorted(ids + fill)
                tot = 0
                for k, u in enumerate(ids):
                    p = probs.get(u, 0.0)
                    q = int(round(p * Q24))
                    tot += q
                    I[r, k], P[r, k] = u, q
                    LP[r, k] = int(round(math.log(max(p, 1e-12)) * 65536)) if q > 0 else 0
                if tot > Q24:                       # (rounding: keep the sum <= 2^24)
                    P[r, ids.index(v)] -= tot - Q24
        stats["positions"] += int((tgt >= 0).sum())
        p = out / f"step_{s:05d}"
        np.save(str(p) + ".tok.npy", tok)
        np.save(str(p) + ".ti.npy", I.astype(np.int32))
        np.save(str(p) + ".ta.npy", LP)
        np.save(str(p) + ".tp.npy", P)
        np.save(str(p) + ".ts.npy", np.zeros(B * T, I64))   # (last: its presence marks the step complete)
        if s % 50 == 0 or s == a.steps:
            el = time.time() - t0
            print(f"step {s}: {stats['covered'] / max(stats['positions'], 1):.3f} covered, mean p* "
                  f"{stats['pstar_mean'] / max(stats['covered'], 1):.3f}, teacher nll {stats.get('teacher_nll', 0) / max(stats['covered'], 1):.3f} nats per next6 token, {el:.0f}s ({s * B * T / el:.0f} tok/s)",
                  flush=True)
    stats.update(steps=a.steps, B=B, T=T, K=K, alpha=a.alpha, onehot=a.onehot, alts=a.alts, seconds=time.time() - t0)
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
