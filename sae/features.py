"""Feature report: the top-activating contexts of an SAE's latents over a dump's rows.

    uv run python -m sae.features --sae runs/sae/l6-trit-k32.npz --acts runs/acts/mix-l6 --rows 1000000 \\
        --out runs/sae/l6-trit-k32.report.md

Pass 1 counts every latent's activations (frequency; for ternary codes the + / - split); the report covers
--features latents: the most frequent ones and as many random alive ones (or --ids). Pass 2 keeps each reported
latent's --top highest-scoring rows (topk: the activation; trit: |pre|, per sign: a ternary latent has two
polarities, reported apart) and its most common tokens. A context is the --context tokens before the row's token
(read from the dump's bin by offset) and the token itself in [[ ]], decoded with --tokenizer (default: the
checkpoint run's tokenizer.json or the data dir's). Writes OUT (markdown) and OUT.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import model as SM
from .acts import Dump
from .train import DumpRows


def stream(p, cfg, dump, rows, min_pos, batch=4096):
    """(global row index base, idx, vals, score, tok, off) per batch over the first `rows` rows (position >= min_pos)."""
    src = DumpRows(dump, range(dump.n_shards), min_pos)
    done = 0
    for i in src.shards:
        r = src.load(i)
        for a in range(0, len(r), batch):
            if done >= rows:
                return
            b = min(len(r), a + batch, a + rows - done)
            idx, vals, score, _ = SM.encode(p, cfg, r.x[a:b])
            yield done, idx, vals, score, r.tok[a:b], r.off[a:b]
            done += b - a


def top_per_key(key, score, row, n):
    """Keep the n highest scores per key."""
    o = np.lexsort((-score, key))
    key, score, row = key[o], score[o], row[o]
    first = np.r_[True, key[1:] != key[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(len(key)), 0))
    keep = np.arange(len(key)) - start < n
    return key[keep], score[keep], row[keep]


def find_tokenizer(dump, given):
    if given:
        return given
    ck = Path(dump.meta.get("checkpoint", ""))
    for d in (ck, ck.parent, Path(dump.meta.get("bin", "")).parent):
        if (d / "tokenizer.json").exists():
            return str(d / "tokenizer.json")
    return None


class Decoder:
    def __init__(self, path):
        self.tk = None
        if path:
            from tokenizers import Tokenizer
            self.tk = Tokenizer.from_file(path)

    def __call__(self, ids):
        ids = [int(i) for i in ids]
        if self.tk is None:
            return " ".join(f"<{i}>" for i in ids)
        return self.tk.decode(ids, skip_special_tokens=False)


def context(data, dec, off, n):
    lo = max(0, int(off) - n)
    pre = dec(data[lo:int(off)]).replace("\n", "\\n")
    tok = dec(data[int(off):int(off) + 1]).replace("\n", "\\n")
    return f"{pre}[[{tok}]]"


def report(p, cfg, dump, rows=1_000_000, n_features=40, ids=None, top=8, ctx=12, min_pos=0, tokenizer=None, seed=0):
    signed = cfg.kind != "topk"
    cnt = np.zeros((cfg.m, 2), np.int64)                 # activations per latent: [+, -] (topk: all in +)
    n_rows = 0
    for _, idx, vals, _, _, _ in stream(p, cfg, dump, rows, min_pos):
        nz = vals != 0
        neg = (vals < 0) & nz
        cnt[:, 0] += np.bincount(idx[nz & ~neg], minlength=cfg.m)
        cnt[:, 1] += np.bincount(idx[neg], minlength=cfg.m)
        n_rows += len(idx)
    tot = cnt.sum(axis=1)
    if ids is None:
        rng = np.random.default_rng(seed)
        frequent = list(np.argsort(-tot)[:n_features // 2])
        alive = np.setdiff1d(np.nonzero(tot > 0)[0], frequent)
        ids = frequent + list(rng.permutation(alive)[:n_features - len(frequent)])
    ids = [int(i) for i in ids]
    sel = np.full(cfg.m, -1, np.int64)
    sel[ids] = np.arange(len(ids))
    K = np.zeros(0, np.int64)
    S = np.zeros(0, np.float32)
    R = np.zeros(0, np.int64)
    pairs = []
    offs = []
    for base, idx, vals, score, tok, off in stream(p, cfg, dump, rows, min_pos):
        offs.append(off)
        hit = (sel[idx] >= 0) & (vals != 0)
        r, c = np.nonzero(hit)
        f = sel[idx[r, c]]
        pol = (vals[r, c] < 0).astype(np.int64)
        key = f * 2 + pol
        pairs.append(key * (1 << 32) + tok[r].astype(np.int64))
        K, S, R = top_per_key(np.r_[K, key], np.r_[S, score[r, c]], np.r_[R, base + r], top)
    off_all = np.concatenate(offs) if offs else np.zeros(0, np.int64)
    toks = {}
    if pairs:
        u, n = np.unique(np.concatenate(pairs), return_counts=True)
        for kk in np.unique(u >> 32):
            m = (u >> 32) == kk
            o = np.argsort(-n[m])[:8]
            toks[int(kk)] = {int(t): int(c) for t, c in zip((u[m] & 0xFFFFFFFF)[o], n[m][o])}
    data = np.memmap(dump.meta["bin"], dtype=np.uint16, mode="r")
    dec = Decoder(find_tokenizer(dump, tokenizer))
    feats = []
    for j, fid in enumerate(ids):
        e = dict(id=fid, freq=float(tot[fid] / max(n_rows, 1)), pos=int(cnt[fid, 0]), neg=int(cnt[fid, 1]),
                 polarities={})
        for pol in ((0, 1) if signed else (0,)):
            kk = j * 2 + pol
            m = K == kk
            ex = [dict(score=float(s), off=int(off_all[r]), text=context(data, dec, off_all[r], ctx))
                  for s, r in zip(S[m], R[m])]
            common = sorted(toks.get(kk, {}).items(), key=lambda t: -t[1])[:8]
            e["polarities"]["+-"[pol]] = dict(top=ex, tokens=[dict(tok=t, text=dec([t]), n=n) for t, n in common])
        feats.append(e)
    return dict(kind=cfg.kind, m=cfg.m, k=cfg.k, rows=n_rows, layer=dump.layer, site=dump.site,
                alive=int((tot > 0).sum()), features=feats)


def markdown(rep):
    out = [f"# SAE features: {rep['kind']} m={rep['m']} k={rep['k']}, layer {rep['layer']} {rep['site']}",
           "", f"{rep['rows']} rows; {rep['alive']} of {rep['m']} latents active.", ""]
    for f in rep["features"]:
        out.append(f"## latent {f['id']}: freq {f['freq']:.5f} (+ {f['pos']}, - {f['neg']})")
        for pol, d in f["polarities"].items():
            toks = ", ".join(f"`{t['text']!r}` {t['n']}" for t in d["tokens"])
            out.append(f"**{pol}** tokens: {toks}")
            out.append("")
            for ex in d["top"]:
                out.append(f"- {ex['score']:.3f}: `{ex['text']}`")
            out.append("")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sae", required=True)
    ap.add_argument("--acts", required=True)
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--features", type=int, default=40)
    ap.add_argument("--ids", help="comma-separated latent ids instead")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--context", type=int, default=12)
    ap.add_argument("--min-pos", type=int, default=None, help="default: the SAE's")
    ap.add_argument("--tokenizer")
    ap.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    import mlx.core as mx
    mx.set_default_device(mx.gpu if a.device == "gpu" else mx.cpu)
    p, cfg, meta = SM.load(a.sae)
    dump = Dump(a.acts)
    ids = [int(i) for i in a.ids.split(",")] if a.ids else None
    rep = report(p, cfg, dump, a.rows, a.features, ids, a.top, a.context,
                 meta.get("min_pos", 0) if a.min_pos is None else a.min_pos, a.tokenizer)
    out = Path(a.out or str(a.sae) + ".report.md")
    out.write_text(markdown(rep))
    Path(str(out) + ".json").write_text(json.dumps(rep, indent=1))
    print(f"wrote {out} ({len(rep['features'])} latents, {rep['rows']} rows)")


if __name__ == "__main__":
    main()
