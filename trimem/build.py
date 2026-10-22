"""A data dir for training the memory's read-in projector with the integer trainer (docs/trimem.md):

    python -m trimem build --out data/trimem/proj --tokens 4000000 --workers 4

Segments of --seg tokens of a token file (default data/mix/train.bin); a fraction --syn of them become recall
documents (passkey or MQAR, examples as trimem/evalctx.py's, the segment's own text as the filler). Each segment is
read through a fresh TriadicContext; at each position where the memory answers, the token's feature row is
(bucket, top candidate) (trimem/features.py). The memory reaches back over the whole segment, so a 1024-token training
window can be given an answer the window itself does not hold.

Writes (examples/hybrid_int_train.tern's and phase0/vlm_data.py's layout): train.bin / valid.bin (uint16 tokens),
train.img.bin / valid.img.bin (int32 feature row per token, -1 for none), feats.i8 (rows x DI int8), feats.unit (int32
Q24), feats.npy ([rows, DI] int64), train.mask.bin / valid.mask.bin (--mask feature: only the targets right after a
position with a memory row are trained and evaluated), tokenizer.json, meta.json.
"""

import json
import time
from pathlib import Path

import numpy as np

from trimem.context import TriadicContext
from trimem.evalctx import WORDS, mqar, passkey
from trimem.features import NB_PAD, feature_rows, position_keys

_G = {}


def _init(src, tokenizer, mem_kw, V):
    from chat.prompts import Tokenizer
    _G.update(src=np.memmap(src, np.uint16, "r"), tok=Tokenizer(tokenizer), mem_kw=mem_kw, V=V)


def segment(job):
    """(tokens uint16 (seg,), keys int64 (seg,), kind) of one segment: job = (offset, seg, kind, seed)."""
    o, seg, kind, seed = job
    src, tok = _G["src"], _G["tok"]
    rng = np.random.default_rng(seed)
    if kind == "text":
        ids = np.asarray(src[o:o + seg], np.int64)
    else:
        filler = np.asarray(src[o:o + 2 * seg], np.int64)
        if kind == "passkey":
            ids, _ = passkey(tok, filler, seg, float(rng.random()), rng)
        else:
            K = int(rng.integers(4, min(len(WORDS), max(5, seg // 64))))
            ids, _ = mqar(tok, filler, seg, K, int(rng.integers(1, K + 1)), rng)
    kw = _G["mem_kw"]
    preds = TriadicContext(**kw).run(ids)
    return ids.astype(np.uint16), position_keys(preds, list(kw["orders"]), _G["V"]), kind


def jobs(start, tokens, seg, syn, seed):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(tokens // seg):
        r = rng.random()
        kind = "text" if r >= syn else ("passkey" if r < syn / 2 else "mqar")
        out.append((start + 2 * i * seg, seg, kind, int(rng.integers(0, 2 ** 31))))
    return out


def main(argv=None):
    import argparse
    from multiprocessing import Pool
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default="data/mix/train.bin")
    p.add_argument("--tokenizer", default="data/mix/tokenizer.json")
    p.add_argument("--ckpt", default="runs/mix-d768-l12-v3-decay100m/step_268556", help="the embedding E")
    p.add_argument("--out", default="data/trimem/proj")
    p.add_argument("--tokens", type=int, default=4_000_000)
    p.add_argument("--valid-tokens", type=int, default=262_144)
    p.add_argument("--start", type=int, default=500_000_000, help="token offset in --src (train; valid follows)")
    p.add_argument("--seg", type=int, default=4096)
    p.add_argument("--syn", type=float, default=0.3, help="fraction of segments made recall documents")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--p", type=int, default=6)
    p.add_argument("--orders", default="2,3,4")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--mask", choices=("feature", "all"), default="feature",
                   help="feature: train.mask.bin trains only the targets right after a position with a memory row")
    a = p.parse_args(argv)
    from trimem.longctx import load
    m = load(a.ckpt)
    E, V = m.E, m.cfg.V
    del m
    mem_kw = dict(n=a.n, p=a.p, orders=tuple(int(o) for o in a.orders.split(",")))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr = jobs(a.start, a.tokens, a.seg, a.syn, a.seed)
    va = jobs(a.start + 2 * a.tokens + 2 * a.seg, a.valid_tokens, a.seg, a.syn, a.seed + 1)
    parts = {}
    with Pool(a.workers, _init, (a.src, a.tokenizer, mem_kw, V)) as pool:
        for name, js in (("train", tr), ("valid", va)):
            res = []
            for i, r in enumerate(pool.imap(segment, js, chunksize=1)):
                res.append(r)
                if (i + 1) % 50 == 0:
                    print(f"{name} {i + 1}/{len(js)} segments ({time.time() - t0:.0f}s)", flush=True)
            parts[name] = res
    keys = np.unique(np.concatenate([k for res in parts.values() for _, k, _ in res]))
    keys = keys[keys >= 0]
    f8, fa = feature_rows(E, keys, V)
    f8.tofile(out / "feats.i8")
    fa.astype("<i4").tofile(out / "feats.unit")
    np.save(out / "feats.npy", np.array([len(keys), f8.shape[1]], np.int64))
    meta = {"memory": dict(mem_kw, key="hashed"), "seg": a.seg, "syn": a.syn, "ckpt": a.ckpt, "src": a.src,
            "rows": int(len(keys)), "DI": int(f8.shape[1]), "nb_pad": NB_PAD}
    for name, res in parts.items():
        ids = np.concatenate([t for t, _, _ in res])
        k = np.concatenate([k for _, k, _ in res])
        rows = np.where(k >= 0, np.searchsorted(keys, np.maximum(k, 0)), -1).astype("<i4")
        ids.astype(np.uint16).tofile(out / f"{name}.bin")
        rows.tofile(out / f"{name}.img.bin")
        mask = np.zeros(len(ids), np.uint8)
        mask[1:] = rows[:-1] >= 0                   # target j is trained when position j - 1 has a memory row
        if a.mask == "feature":
            mask.tofile(out / f"{name}.mask.bin")
        else:
            (out / f"{name}.mask.bin").unlink(missing_ok=True)
        kinds = [kd for _, _, kd in res]
        meta[name] = {"tokens": int(len(ids)), "with_feature": float((rows >= 0).mean()), "mask": a.mask,
                      "segments": {kd: kinds.count(kd) for kd in sorted(set(kinds))}}
    (out / "tokenizer.json").write_bytes(Path(a.tokenizer).read_bytes())
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
