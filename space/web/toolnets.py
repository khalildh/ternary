"""The tool nets for the browser (docs/hf_space.md "Tools in the browser"): a tools checkpoint's compiled tools (the
exports of examples/wire/*_net.tern that tfs/circuit.py runs) as one compact blob for space/web/tool_nets.c, and the
Python reference the C runner is checked against (tfs/circuit.py's nets and tfs/tools.py's arbiter, position by
position).

    ts, tools = load(STEP, nets=[DIR, ...])      # the toolset's layouts (every tool: the reserved-token mask) and
                                                 # the nets of KINDS, each from STEP/<dir>, the checkpoint's weight
                                                 # source (tfs.tools.weight_source), or one of `nets`
    blob(ts, tools) -> bytes                     # the "toolnet1" blob (the format: below, and docs/hf_space.md)
    Reference(ts, tools).trace(ids) -> [str]     # per position: the arbiter's forced token and every net's outputs

The blob (every array at a multiple of 16 bytes; int64 header of 16 words: MAGIC, V, v0, nb, NT tools, NM masked ids):

    masked      int32 (NM) sorted: every tool's reserved tokens (all the tools of tools.json, not only the nets carried)
                and the padding ids: the readout's mask M (tfs/tools.py Toolset.M == -1)
    per tool, in priority order (the arbiter's):
      header    int64 (32): lo, S, n wires, n_feat, n_pos, n_const, n_ops, n_opl, n_opg, n_heads, depth, fire_w,
                notfire_w, n_rows, nq_total, nk_total, nv_total
      out_w     int32 (nb)                       the code wires
      feat_w    int32 (n_feat)                   the feature wires; feat_code int8 (n_feat): the code bit a column
                                                 holds, -1 for a flag column; feat_def int8 (n_feat): a column's value
                                                 on every token but the exceptions
      rows_id   int32 (n_rows) sorted, rows int8 (n_rows, n_feat): the tokens whose flags differ from the defaults
      pos_w     int32 (n_pos); pos_kind int8 (n_pos): 0 pos, 1 bos, 2..8 the base-32 digits a, a^2, b, b^2, c, c^2,
                a^2 + b^2 + c^2 of max(j + offset, 0); pos_off int32 (n_pos)
      const_w   int32 (n_const); const_v int64 (n_const)
      op_w      int32 (n_ops) sorted by depth; op_d int32 (n_ops); op_l: row int32, wire int32, coef int8 (n_opl);
                op_g: the same (n_opg)                                    (vals[op_w] = left * max(gate, 0))
      heads     per head (sorted by depth): depth, m (hd = 4^m, the query scale 2^(6 + m)), nq (the coordinates used),
                nqt, nkt (q / k terms), nv (values = outputs): int32 (n_heads, 6); then the q terms (coord int32, wire
                int32, coef int64), the k terms, the value wires int32 (nv_total), the output wires int32 (nv_total)

The feature table (V, n_feat) is not stored: a column is its code bit (2 bit - 1) or its default, with the exception
rows (the tools' own tokens, the digits, the chat markers). Python, not tern: it reads the nets' numpy exports and
drives tfs/circuit.py (the reference).
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

I64 = np.int64
MAGIC_WIDE = 0x746F6F6C6E657432         # opt-in exact int64 feature defaults/rows
MAGIC = 0x746F6F6C6E657431          # "toolnet1"
KINDS = ("echo", "bind", "calc", "sort", "big", "vm")
POS_KINDS = {"pos": 0, "bos": 1, "a": 2, "aa": 3, "b": 4, "bb": 5, "c": 6, "cc": 7, "ss": 8}


def layouts(step):
    """The checkpoint's toolset: every tool's layout and spec, no nets (tfs.tooleval_native.layouts)."""
    from tfs.tooleval_native import layouts as L
    return L(step)


def net_dir(step, dirname, nets=()):
    """A tool's net directory: the step's own, the weight source its native_bundle.json names, then `nets`."""
    from tfs.tools import weight_source
    step = Path(step)
    cands = [step]
    try:
        cands.append(Path(weight_source(step)))
    except (FileNotFoundError, ValueError):
        pass
    cands += [Path(x) for x in nets]
    for c in cands:
        if (c / dirname / "meta.npy").exists():
            return c / dirname
    raise FileNotFoundError(f"no net for {dirname}: looked in {[str(c) for c in cands]} (--nets DIR adds a source)")


def declaration(ts, t):
    """The toolset's declaration of a net built from the others (the echo's spans, the bind's destinations), or None."""
    if t.kind == "echo":
        from tfs import echo as EC
        return EC.declare(ts, t.lay)
    if t.kind == "bind":
        from tfs import bind as BD
        return BD.declare(ts, t.lay, t.digits, t.user, t.end)
    return None


def load(step, kinds=KINDS, nets=()):
    """(toolset, [tool]) : the tools of `kinds` with their nets loaded, in priority order. A net whose declaration
    (echo.json, bind.json) is not this toolset's is refused: it must be exported again for the checkpoint."""
    ts = layouts(step)
    tools = [t for t in ts.tools if t.kind in kinds]
    missing = set(kinds) - {t.kind for t in tools}
    assert not missing, f"{step}: tools.json has no {sorted(missing)}"
    for t in tools:
        d = net_dir(step, t.dirname, nets)
        meta = np.load(d / "meta.npy")
        if int(meta[2]) != t.lo or int(meta[3]) != t.S:
            raise ValueError(f"{d}: the net's block is {int(meta[2])} + {int(meta[3])}, the toolset's {t.lo} + {t.S}")
        t.load(d)
        want = declaration(ts, t)
        if want is not None and want != t.decl:
            keys = [k for k in want if want[k] != t.decl.get(k)]
            raise ValueError(f"{d}: the net was declared for another toolset ({keys} differ): export it for this "
                             f"checkpoint (tfs/{t.kind}.py export) and pass its directory with --nets")
        t.net_dir = str(d)
    return ts, tools


# ---- the blob -------------------------------------------------------------------------------------------------

def _pos_desc(name):
    if name == "pos":
        return 0, 0
    if name == "bos":
        return 1, 0
    o, dg = name[1:].split("_")
    return POS_KINDS[dg], (-int(o[1:]) if o.startswith("m") else int(o))


def _features(net, *, wide_features=False):
    """(feat_code int8, feat_def int8, rows_id int32, rows int8): the token feature table by columns."""
    ft = net.ftable
    code = np.array([int(n[4:]) if n.startswith("code") else -1 for n in net.fnames], np.int8)
    if not wide_features:
        assert np.abs(ft[:, code < 0]).max(initial=0) <= 127, "a feature value past int8"
    dtype = np.int64 if wide_features else np.int8
    defs = np.zeros(len(net.fnames), dtype)
    for i in np.nonzero(code < 0)[0]:
        v, c = np.unique(ft[:, i], return_counts=True)
        defs[i] = v[np.argmax(c)]
    nc = np.nonzero(code < 0)[0]
    diff = (ft[:, nc] != defs[nc][None, :]).any(axis=1)
    ids = np.nonzero(diff)[0].astype(np.int32)
    rows = ft[ids].astype(dtype)
    rows[:, code >= 0] = 0
    return code, defs, ids, rows


def _tool_parts(net, nb, *, wide_features=False):
    parts = []
    code, defs, ids, rows = _features(net, wide_features=wide_features)
    order = np.argsort(net.op_d, kind="stable")
    loc = np.empty(len(order), I64)
    loc[order] = np.arange(len(order))
    heads = sorted(range(len(net.heads)), key=lambda h: net.heads[h].depth)
    hd = [net.heads[h] for h in heads]
    nqt, nkt, nvt = sum(len(h.q[0]) for h in hd), sum(len(h.k[0]) for h in hd), sum(len(h.v) for h in hd)
    assert all(len(h.v) == len(h.o) for h in hd)
    head = [net.lo, net.S, net.n, len(net.fnames), len(net.pnames), len(net.cw), len(net.op_w), len(net.op_l[0]),
            len(net.op_g[0]), len(hd), net.depth, net.fire_w, net.notfire_w, len(ids), nqt, nkt, nvt]
    parts.append(np.array(head + [0] * (32 - len(head)), I64))
    assert len(net.out_w) == nb
    parts.append(np.asarray(net.out_w, np.int32))
    parts += [np.asarray(net.fw, np.int32), code, defs, ids, rows]
    pk = [_pos_desc(n) for n in net.pnames]
    parts += [np.asarray(net.pw, np.int32), np.array([k for k, _ in pk], np.int8), np.array([o for _, o in pk], np.int32)]
    parts += [np.asarray(net.cw, np.int32), np.asarray(net.cv, I64)]
    parts += [np.asarray(net.op_w[order], np.int32), np.asarray(net.op_d[order], np.int32)]
    for r, w, c in (net.op_l, net.op_g):
        assert np.abs(c).max(initial=0) <= 1, "an op coefficient that is not a trit"
        rr = loc[np.asarray(r, I64)]
        by = np.argsort(rr, kind="stable")                      # the triples by row: a level's are contiguous
        parts += [rr[by].astype(np.int32), np.asarray(w, np.int32)[by], np.asarray(c, np.int8)[by]]
    hh = []
    for h in hd:
        m = 0
        while 4 ** m < h.nq:
            m += 1
        assert h.hd == 4 ** m and h.scale == 1 << (6 + m)
        hh.append([h.depth, m, h.nq, len(h.q[0]), len(h.k[0]), len(h.v)])
    parts.append(np.array(hh, np.int32).reshape(-1, 6))
    for which in (0, 1):
        t = [h.q if which == 0 else h.k for h in hd]
        parts += [np.concatenate([x[0] for x in t] or [np.zeros(0)]).astype(np.int32),
                  np.concatenate([x[1] for x in t] or [np.zeros(0)]).astype(np.int32),
                  np.concatenate([x[2] for x in t] or [np.zeros(0)]).astype(I64)]
    parts.append(np.concatenate([h.v for h in hd] or [np.zeros(0)]).astype(np.int32))
    parts.append(np.concatenate([h.o for h in hd] or [np.zeros(0)]).astype(np.int32))
    return parts


def blob(ts, tools, *, wide_features=False):
    masked = np.nonzero(ts.M == -1)[0].astype(np.int32)
    head = [MAGIC_WIDE if wide_features else MAGIC, ts.V, ts.v0, ts.nb, len(tools), len(masked)]
    parts = [np.array(head + [0] * (16 - len(head)), I64), masked]
    for t in tools:
        parts += _tool_parts(t.net, ts.nb, wide_features=wide_features)
    out = bytearray()
    for p in parts:
        out += np.ascontiguousarray(p).tobytes()
        out += bytes(-len(out) % 16)
    return bytes(out)


def meta(ts, tools):
    """model.json's "tools" entry: the nets carried (priority order), every tool's block (for the page's token
    names), and the bind layout."""
    from tfs import bind as BD
    b = ts.get("bind")
    return {"kinds": [t.kind for t in tools], "nb": ts.nb, "v0": ts.v0,
            "blocks": [{"kind": t.kind, "lo": t.lo, "S": t.S} for t in ts.blocks() if t.S],
            "bind": None if b is None else {"lo": b.lo, "go": b.lay.GO, "err": b.lay.ERR, "M": BD.M},
            "stats": {t.kind: t.net.stats() for t in tools}}


# ---- the reference ----------------------------------------------------------------------------------------------

def code_id(code):
    return int(sum(1 << b for b in range(len(code)) if code[b] > 0))


class Reference:
    """tfs/circuit.py's nets, teacher-forced, and the arbiter of tfs/tools.py: what tool_nets.c must give."""

    def __init__(self, ts, tools):
        self.ts, self.tools = ts, tools

    def outputs(self, ids):
        """Per tool: (code (T, nb), fire (T,), notfire (T,)) on the stream ids (BOS first)."""
        outs = []
        for t in self.tools:
            o = t.net.forward(np.asarray(ids, I64))
            outs.append((o["code"], o["fire"], o["notfire"]))
        return outs

    def forced(self, outs, p):
        """The arbiter at position p: (forced token or -1, the tool index or -1)."""
        before = 0
        for i, (code, fire, _) in enumerate(outs):
            g = max(1 - before, 0)
            f = int(fire[p]) * g
            if f:
                return code_id(code[p] * g), i
            before += int(fire[p])
        return -1, -1

    def trace(self, ids):
        """Per position the line tool_nets.c's trace prints: 'p forced' then per tool 'fire,notfire,c0,...'."""
        outs = self.outputs(ids)
        lines = []
        for p in range(len(ids)):
            f, _ = self.forced(outs, p)
            lines.append(f"{p} {f} " + " ".join(
                ",".join(str(int(x)) for x in (fire[p], notfire[p], *code[p])) for code, fire, notfire in outs))
        return lines

    def ranges(self, ids):
        """max |key| and max |value| over every head (the C caches are int32)."""
        mk = mv = 0
        for t in self.tools:
            net = t.net
            vals = net.inputs(np.asarray(ids, I64))
            o = net.forward(np.asarray(ids, I64))
            vals = o["vals"]
            for h in net.heads:
                mk = max(mk, int(np.abs(h.form(h.k, vals)).max(initial=0)))
                mv = max(mv, int(np.abs(vals[h.v]).max(initial=0)))
        return mk, mv
