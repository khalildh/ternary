"""Activation dumps of the integer hybrid LM (examples/hybrid_int_train.tern `acts` / `splice`; docs/sae.md).

A dump directory holds, per shard i (W windows of the model's seq T tokens, rows = positions skip..T-1 of each):
x_NNNNN.npy (rows, D) and its units (fmt i16s: xs_NNNNN.npy int8 shifts, real = x 2^(xs - 16); int32: real = x / 2^16;
site ffn_in, int8: xa_NNNNN.npy Q24 units, real = x xa / 2^24), tok_NNNNN.npy (int32 token ids), off_NNNNN.npy (int64
offsets of the tokens in the .bin), layout.npy and meta.json. Site ffn_out (the FFN's contribution X[L+1] - XM[L], for
transcoders: docs/transcoder.md) also holds the FFN's input rows (in_NNNNN.npy int8, ina_NNNNN.npy Q24 units) and with
fmt int32 the FFN's residual input (mid_NNNNN.npy, int32 Q16).

`reference` is the spec of the dump: the integer forward of tern/intref_hybrid.py (Trainer.forward) on the same
windows, the same conversion; tests/test_sae.py checks spec == interpreter == compiled (CPU, GPU) on a toy shape.
"""

import json
import os
from pathlib import Path

import numpy as np

I64 = np.int64
SITES = ("resid", "mid", "ffn_in", "ffn_out")
FMTS = ("i16s", "int32", "int8")


def shard(d, kind, i):
    return Path(d) / f"{kind}_{i:05d}.npy"


class Dump:
    """A dump directory: meta, the shards' real values (float32), token ids and offsets."""

    def __init__(self, d):
        self.dir = Path(d)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        lay = [int(v) for v in np.load(self.dir / "layout.npy")]
        self.start, self.windows, self.T, self.skip, self.spw, self.layer, self.D, sc, fc = lay
        self.site, self.fmt = SITES[sc], FMTS[fc]
        self.n_shards = self.meta["shards"]
        self.rows = self.meta["rows"]

    def raw(self, i, mmap=True):
        """Shard i's stored arrays: (x, unit or None)."""
        x = np.load(shard(self.dir, "x", i), mmap_mode="r" if mmap else None)
        u = None
        if self.fmt == "i16s":
            u = np.load(shard(self.dir, "xs", i))
        elif self.fmt == "int8":
            u = np.load(shard(self.dir, "xa", i))
        return x, u

    def real(self, i, rows=None):
        """Shard i (or its rows `rows`) in real units, float32."""
        x, u = self.raw(i)
        if rows is not None:
            x = x[rows]
            u = None if u is None else u[rows]
        return to_real(np.asarray(x), u, self.fmt)

    def q16(self, i):
        """Shard i as Q16 integers (int64; exact for int32 dumps, i16s up to its rounding)."""
        x, u = self.raw(i, mmap=False)
        if self.fmt == "int32":
            return x.astype(I64)
        if self.fmt == "i16s":
            return x.astype(I64) << u.astype(I64)[:, None]
        raise ValueError("ffn_in dumps have no Q16 form")

    def inp(self, i):
        """ffn_out dumps: shard i's FFN input rows (ffn_in) in real units, float32."""
        return to_real(np.load(shard(self.dir, "in", i)), np.load(shard(self.dir, "ina", i)), "int8")

    def inp_raw(self, i):
        """ffn_out dumps: shard i's FFN input as stored (int8 rows, int64 Q24 units)."""
        return np.load(shard(self.dir, "in", i)), np.load(shard(self.dir, "ina", i))

    def mid(self, i):
        """ffn_out dumps of fmt int32: shard i's FFN residual input XM[L] (Q16, int64)."""
        return np.load(shard(self.dir, "mid", i)).astype(I64)

    def tok(self, i):
        return np.load(shard(self.dir, "tok", i))

    def off(self, i):
        return np.load(shard(self.dir, "off", i))

    def shard_rows(self, i):
        return np.load(shard(self.dir, "tok", i), mmap_mode="r").shape[0]

    def pos(self, i):
        """Positions in their window of shard i's rows."""
        return ((self.off(i) - self.start) % self.T).astype(np.int32)


def to_real(x, u, fmt):
    """float32 real values (i16s exactly: int16 times a power of 2)."""
    if fmt == "int32":
        return x.astype(np.float32) * np.float32(2.0**-16)
    if fmt == "i16s":
        return x.astype(np.float32) * np.exp2(u.astype(np.float32) - 16)[:, None]
    return x.astype(np.float32) * (u.astype(np.float64) / 2.0**24).astype(np.float32)[:, None]


def i16s(x):
    """Rows of Q16 integers as the i16s format: (int16 mantissas, int8 shifts), the `acts` mode's conversion:
    s = max(bitlen(max |x|) - 15, 0), q = rshr(x, s) saturated to int16."""
    from tern import intref_hybrid as H
    x = np.asarray(x, I64)
    s = np.maximum(H.bitlen(np.abs(x).max(axis=-1)) - 15, 0)
    q = np.clip(H.rshr(x, s[:, None]), -32768, 32767)
    return q.astype(np.int16), s.astype(np.int8)


def write_like(dump, out, q16_shards, site=None):
    """A dump directory in `dump`'s layout with other Q16 rows (int32, e.g. an SAE's reconstruction), for `splice`:
    q16_shards[i] the rows of shard i; `site` overrides the dump's (e.g. "resid" for mid + an FFN replacement)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    site = site or dump.site
    np.save(out / "layout.npy", np.array([dump.start, dump.windows, dump.T, dump.skip, dump.spw, dump.layer, dump.D,
                                          SITES.index(site), 1], I64))
    meta = dict(dump.meta, fmt="int32", site=site, units="real = x / 2^16 (x int32 Q16)", source=str(dump.dir))
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    for i, q in enumerate(q16_shards):
        np.save(shard(out, "x", i), np.clip(np.asarray(q, I64), -(2**31 - 1), 2**31 - 1).astype(np.int32))
        np.save(shard(out, "tok", i), dump.tok(i))
        np.save(shard(out, "off", i), dump.off(i))


def resid_rows(mid, ffn):
    """The residual after block L from its parts (Q16): satc(mid + ffn), the model's own residual add."""
    return np.clip(np.asarray(mid, I64) + np.asarray(ffn, I64), -(2**31 - 1), 2**31 - 1)


def reference(ckpt, bin_path, layer, tokens, site="resid", start=0, skip=0, extra=None):
    """The spec of `acts`: per window of T tokens at start + w T of bin_path, the integer forward of
    tern/intref_hybrid.py; rows skip..T-1 at the site: (rows int64 [n, D] (Q16; ffn_in: int8 values), units or None,
    token ids, offsets). ffn_out: rows X[L+1] - XM[L]; a dict `extra` gets the FFN's input ("in", "ina") and "mid"."""
    from tern import intref_hybrid as H
    from tern import intref_hybrid_decode as HD
    ckpt = str(ckpt)
    cfgd = ckpt if os.path.exists(os.path.join(ckpt, "cfg.npy")) else os.path.dirname(os.path.abspath(ckpt))
    cfg = H.Cfg.load(cfgd)
    _, par = HD.load_params(ckpt, cfg)
    T = cfg.T
    c1 = H.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, D0=cfg.D0)
    tr = H.Trainer(c1, par, **H.yarn_kw(cfg, c1.T))
    data = np.fromfile(bin_path, dtype=np.uint16)
    rw = T - skip
    nw = -(-tokens // rw)
    xs, us, toks, offs = [], [], [], []
    ex = {"in": [], "ina": [], "mid": []}
    for w in range(nw):
        o = start + w * T
        tok = data[o:o + T].astype(I64)
        f = tr.forward(tok, np.zeros(T, I64))
        Ls = f["layers"]
        if site == "resid":
            x, u = (Ls[layer + 1]["x"] if layer + 1 < cfg.NL else f["x"]), None
        elif site == "mid":
            x, u = Ls[layer]["xm"], None
        elif site == "ffn_out":
            xo = Ls[layer + 1]["x"] if layer + 1 < cfg.NL else f["x"]
            x, u = np.asarray(xo, I64) - np.asarray(Ls[layer]["xm"], I64), None
            for kk, v in (("in", Ls[layer]["mq"]), ("ina", Ls[layer]["ma"]), ("mid", Ls[layer]["xm"])):
                ex[kk].append(np.asarray(v, I64)[skip:])
        else:
            x, u = Ls[layer]["mq"], Ls[layer]["ma"]
        xs.append(np.asarray(x, I64)[skip:])
        if u is not None:
            us.append(np.asarray(u, I64)[skip:])
        toks.append(tok[skip:])
        offs.append(o + np.arange(skip, T, dtype=I64))
    if extra is not None and site == "ffn_out":
        extra.update({kk: np.concatenate(v) for kk, v in ex.items()})
    return (np.concatenate(xs), np.concatenate(us) if us else None, np.concatenate(toks), np.concatenate(offs))
