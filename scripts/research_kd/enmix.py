"""enmix.py SRC DST STEPS ALPHA: the alts cache's teacher rows mixed with the one-hot target, alpha p_teacher +
(1 - alpha) onehot, in English prose windows only (one-hot elsewhere). English prose: the window's text (next6's
pieces) with >= 12 % of its words in a small English stopword set, < 1 % non-ASCII bytes and < 3 % code symbols."""
import json, sys, shutil, re
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts/research_smol")
import smol  # noqa: E402

src, dst, S, al = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
dst.mkdir(parents=True, exist_ok=True)
shutil.copy(src / "starts.npy", dst / "starts.npy")
pieces, _ = smol.piece_bytes("/Volumes/PRO-G40/Code/ternary/data/next-pile/tokenizer.json")
STOP = {b"the", b"and", b"of", b"to", b"in", b"is", b"that", b"for", b"it", b"with", b"as", b"was", b"on", b"are",
        b"be", b"this", b"by", b"an", b"or", b"from", b"at", b"which", b"not", b"have", b"his", b"he", b"she", b"they"}
Q = 1 << 24
T = 1024
kept = tot = 0


def english(ids):
    b = b"".join(pieces[int(t)] or b"" for t in ids)
    if not b:
        return False
    na = sum(1 for c in b if c >= 128) / len(b)
    sym = sum(b.count(c) for c in (b"{", b"}", b"=", b";", b"(", b")", b"\\", b"$", b"_")) / len(b)
    words = re.findall(rb"[A-Za-z]+", b)
    sw = sum(1 for w in words if w.lower() in STOP) / max(len(words), 1)
    return na < 0.01 and sym < 0.03 and sw >= 0.12


for s in range(1, S + 1):
    a, q = str(src / f"step_{s:05d}"), str(dst / f"step_{s:05d}")
    for x in (".tok.npy", ".ti.npy", ".ts.npy"):
        shutil.copy(a + x, q + x)
    I, P, A = np.load(a + ".ti.npy"), np.load(a + ".tp.npy").astype(np.float64) / Q, np.load(a + ".ta.npy")
    tok = np.load(a + ".tok.npy")
    out = np.zeros_like(P)
    for b in range(len(tok) // T):
        r = slice(b * T, (b + 1) * T)
        nxt = np.concatenate([tok[r][1:], [-1]])
        hit = I[r] == nxt[:, None]
        none = ~hit.any(axis=1)
        tgt = np.where(hit, 1.0, 0.0)
        tgt[none] = (np.arange(P.shape[1])[None, :] == np.argmax(P[r][none], axis=1)[:, None])
        tot += 1
        if english(tok[r]):
            kept += 1
            out[r] = al * P[r] + (1 - al) * tgt
        else:
            out[r] = tgt
    Pi = np.round(out * Q).astype(np.int64)
    np.save(q + ".tp.npy", Pi)
    np.save(q + ".ta.npy", np.where(Pi > 0, np.round(np.log(np.maximum(out, 1e-12)) * 65536), 0).astype(np.int64))
print(f"english windows: {kept} of {tot} ({kept / max(tot, 1):.3f})")
