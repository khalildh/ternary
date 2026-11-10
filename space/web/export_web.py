"""The browser decoder's weights: an integer hybrid checkpoint as one blob for space/web/decoder.c (docs/hf_space.md).

    uv run python space/web/export_web.py RUN/step_NNNNN OUT [--tmax 2048] [--chunk-mb 24] [--nets DIR] [--no-tools]

OUT gets model.NNN.gz (the blob in gzip parts, each gunzipped on its own in the browser), tokenizer.json.gz (the
run's) and model.json (the parts, the blob's size, the context, the reply cap). A tools checkpoint (STEP/tools.json)
also gets tools.bin.gz, the compiled tool nets for space/web/tool_nets.c (space/web/toolnets.py: the format and which
nets; --nets DIR: where to find a net the step and its weight source lack; --no-tools: leave them out), and model.json
lists them ("tools"). The blob is what decoder.c `dec_init` reads: a header of
int64s, then the arrays in a fixed order, each starting at a multiple of 16 bytes:

    E          trits packed 4 per byte (2 bits: 0, 1 -> +1, 2 -> -1), (V, D) row-major; E.e int64 (V)
    grp        int8 (NG, D); grp.e int64 (NG); members int32 (NG, S) (intref_head2.check_groups); gf int64 (D)
    per layer  ga, gm int64 (D); qkv int8 (3D, D), .e (3D); o int8 (D, D), .e (D); xy int8 (2F, D), .e (2F);
               C int8 (D, F^2), .e (D); its heads' windows int64 (H)
    rope       the k table and the q table, int32 (tmax, DH / 2, 2) Q14 (intref_hybrid_decode.Decoder's tables for
               tmax: the checkpoint's YaRN, the integer RoPE)

The weights are the forward's int8 W8 = rshr(P, 8) (intref_hybrid.w8) and the Q32 row scales; the gains Q16. Every
table comes from the numpy spec (tern/intref_hybrid_decode.py), so decoder.c needs no float. Python, not tern: it
reads the spec's tables and writes gzip.
"""

import argparse
import gzip
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MAGIC = 0x7465726E68796231          # "ternhyb1"
I64 = np.int64


def blob(ckpt, tmax):
    from tern import intref_head2 as H2
    from tern import intref_hybrid as H
    from tern import intref_hybrid_decode as HD
    cfg, par = HD.load_params(ckpt)
    ql, win = HD.qlevels_of(ckpt), HD.window_of(ckpt)
    assert getattr(cfg, "NG", 0) > 0, "a two-level head only"
    assert not getattr(cfg, "GATE", 0) and "0.g" not in par, "no output gates"
    assert getattr(cfg, "codegate", None) is None, "no code gate"
    dec = HD.Decoder(cfg, par, tmax=tmax, qlevels=ql, window=win)
    assert dec.gtab is None, "rope_glob: the run's own tables only"
    assert dec.pbits == H.PBITS
    NG, S, members = H2.check_groups(cfg.groups, cfg.V)
    W = dec.win[0] if dec.win is not None else np.zeros((cfg.NL, cfg.H), I64)
    sinks = dec.win[1] if dec.win is not None else 0
    head = [MAGIC, cfg.V, cfg.D, cfg.NL, cfg.H, cfg.DH, cfg.F, cfg.KVQ, cfg.CQ, cfg.D0, NG, S, ql, tmax, sinks]
    parts = [np.array(head + [0] * (32 - len(head)), I64)]

    def w8(n):
        w = dec.W8[n]
        assert np.abs(w).max() <= 127
        return w.astype(np.int8)

    E = w8("E")
    assert set(np.unique(E)) <= {-1, 0, 1}, "E must be trits"
    code = np.where(E == -1, 2, E).astype(np.uint8).reshape(cfg.V, cfg.D // 4, 4)
    parts.append(code[..., 0] | (code[..., 1] << 2) | (code[..., 2] << 4) | (code[..., 3] << 6))
    parts.append(dec.e["E"].astype(I64))
    parts += [w8("grp"), dec.e["grp"].astype(I64), members.astype(np.int32), dec.g["gf"].astype(I64)]
    for l in range(cfg.NL):
        parts += [dec.g[f"{l}.ga"].astype(I64), dec.g[f"{l}.gm"].astype(I64)]
        for n in ("qkv", "o", "xy", "C"):
            parts += [w8(f"{l}.{n}"), dec.e[f"{l}.{n}"].astype(I64)]
        parts.append(np.asarray(W[l], I64))
    for t in (dec.table, dec.tableq):
        t = np.asarray(t, I64)
        assert t.shape == (tmax, cfg.DH // 2, 2) and np.abs(t).max() < 1 << 31
        parts.append(t.astype(np.int32))
    out = bytearray()
    for p in parts:
        out += np.ascontiguousarray(p).tobytes()
        out += bytes(-len(out) % 16)
    return bytes(out), cfg


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpt")
    p.add_argument("out")
    p.add_argument("--tmax", type=int, default=2048)
    p.add_argument("--chunk-mb", type=int, default=24)
    p.add_argument("--max-new", type=int, default=256, help="the most new tokens per reply (the page's cap)")
    p.add_argument("--nets", action="append", default=[], help="a directory holding tool nets (STEP/<dir> first)")
    p.add_argument("--no-tools", action="store_true", help="no tool nets, even for a tools checkpoint")
    a = p.parse_args()
    b, cfg = blob(a.ckpt, a.tmax)
    os.makedirs(a.out, exist_ok=True)
    tools = None
    if not a.no_tools and os.path.exists(os.path.join(a.ckpt, "tools.json")):
        import toolnets as TW
        ts, nets = TW.load(a.ckpt, nets=a.nets)
        assert ts.V == cfg.V, f"tools.json V {ts.V}, the model's {cfg.V}"
        tb = TW.blob(ts, nets)
        with open(os.path.join(a.out, "tools.bin.gz"), "wb") as f:
            f.write(gzip.compress(tb, 9, mtime=0))
        tools = {**TW.meta(ts, nets), "file": "tools.bin.gz", "bytes": len(tb),
                 "gz_bytes": os.path.getsize(os.path.join(a.out, "tools.bin.gz")),
                 "sources": {t.kind: t.net_dir for t in nets}}
        print(f"tools: {[t.kind for t in nets]}, {len(tb) / 1e6:.2f} MB, {tools['gz_bytes'] / 1e6:.2f} MB gzip")
    n = a.chunk_mb << 20
    names = []
    for i in range(0, len(b), n):
        name = f"model.{i // n:03d}.gz"
        with open(os.path.join(a.out, name), "wb") as f:
            f.write(gzip.compress(b[i:i + n], 6, mtime=0))
        names.append(name)
    # the step's own tokenizer.json first (a tool checkpoint names its added tokens there, e.g. bind's), else the run's
    tok = os.path.join(os.path.abspath(a.ckpt), "tokenizer.json")
    if not os.path.exists(tok):
        tok = os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "tokenizer.json")
    with open(tok, "rb") as f, open(os.path.join(a.out, "tokenizer.json.gz"), "wb") as g:
        g.write(gzip.compress(f.read(), 9, mtime=0))
    size = sum(os.path.getsize(os.path.join(a.out, x)) for x in names)
    meta = {"parts": names, "bytes": len(b), "gz_bytes": size, "tmax": a.tmax, "max_new": a.max_new, "vocab": cfg.V,
            "model": os.path.basename(os.path.dirname(os.path.abspath(a.ckpt))) + "/" +
            os.path.basename(os.path.abspath(a.ckpt)), "tools": tools}
    with open(os.path.join(a.out, "model.json"), "w") as f:
        json.dump(meta, f)
    print(f"{a.out}: blob {len(b) / 1e6:.1f} MB, {len(names)} parts, {size / 1e6:.1f} MB gzip")


if __name__ == "__main__":
    main()
