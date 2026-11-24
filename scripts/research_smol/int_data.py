"""Stage 3's data dir for the integer trainer (examples/hybrid_int_train.tern data=DIR): the healing text and the
evaluation windows of the float proxy in the trainer's token-file format.

    DIR/train.bin        -> data/smol-heal/train.bin (a symlink; uint16 SmolLM2 ids, prep_data.py)
    DIR/valid.bin        next6's 64 modelbench windows of data/mix-next/valid.bin re-tokenized for SmolLM2 (smol.py
                         build_eval, cached in runs/smol/eval_mixnext_256.pkl), one window per slot of T tokens (padded
                         with id 0), plus one token
    DIR/valid.mask.bin   1 on the scored targets (a window's tokens after its context piece), 0 elsewhere
    DIR/eval.json        the windows' scored tokens and bytes: bpb = (mean nats per scored token) x tokens / ln 2 / bytes

The trainer's val (eval_tokens = 64 T, batch B dividing 64) then measures exactly smol.py eval_bpb's windows: each
window alone in its row (no attention across windows), the same scored targets. Python: it reads the proxy's pickle.

    uv run python scripts/research_smol/int_data.py data/smol-int [--T 512] [--windows 64]
"""

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ternary.paths import DATA, RUNS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--windows", type=int, default=64)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ev = pickle.loads((RUNS / "smol" / "eval_mixnext_256.pkl").read_bytes())[: a.windows]
    T = a.T
    tok = np.zeros(len(ev) * T + 1, np.uint16)
    mask = np.zeros(len(ev) * T + 1, np.uint8)
    n = nb = 0
    for i, (c, t, b) in enumerate(ev):
        w = c + t
        assert len(w) <= T, f"window {i}: {len(w)} tokens > T = {T}"
        tok[i * T: i * T + len(w)] = w
        mask[i * T + len(c): i * T + len(w)] = 1
        n += len(t)
        nb += b
    tok.tofile(out / "valid.bin")
    mask.tofile(out / "valid.mask.bin")
    src = DATA / "smol-heal"
    if not (out / "train.bin").exists():
        os.symlink((src / "train.bin").resolve(), out / "train.bin")
    meta = json.loads((src / "meta.json").read_text())
    (out / "meta.json").write_text(json.dumps(dict(meta, valid="next6's 64 modelbench windows (int_data.py)"), indent=1))
    (out / "tokenizer.json").write_bytes((DATA / "smollm2-135m" / "tokenizer.json").read_bytes())
    (out / "eval.json").write_text(json.dumps({"windows": len(ev), "T": T, "tokens": n, "bytes": nb}))
    print(f"{out}: {len(ev)} windows in slots of {T}, {n} scored tokens, {nb} bytes")


if __name__ == "__main__":
    main()
