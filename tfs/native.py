"""Offline serialization of compiled skills for the integer Tern runtime.

Python is used only to read the existing Python exporters' artifacts. The resulting
single int64 tensor contains all feature weights and graph operands; execution does
not import Python skill implementations. See examples/skill_runtime.tern.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

VERSION = 1
HEADER = 32
HEAD = 13
OP = 6


def write_artifact(path, *, wires, constants=(), operations=(), heads=(),
                   feature_wires=(), features=None, position_wires=(), positions=None,
                   inputs=(), outputs=(), capacity=1024, kind="transition"):
    """Serialize a graph. Terms are (wire, trit); head forms are (coord,wire,trit).

    operations: (depth, output_wire, left_terms, gate_terms).
    heads: dict(depth, hd, q, k, v, o), where v/o are wire lists.
    Explicit input/output maps support recurrent controllers as well as token tools.
    All pointers are int64 element offsets into the same immutable tensor.
    """
    if wires <= 0 or capacity <= 0:
        raise ValueError("positive wire count and capacity required")
    def check_wires(values):
        if any(not 0 <= int(w) < wires for w in values):
            raise ValueError("wire map out of range")
    check_wires([w for w, _ in constants])
    check_wires([*feature_wires, *position_wires, *inputs, *outputs])
    check_wires([o[1] for o in operations])
    if not len(outputs):
        raise ValueError("at least one output required")
    if any(int(o[0]) < 1 for o in operations) or any(int(h["depth"]) < 1 for h in heads):
        raise ValueError("operation/head depth must be positive")
    features = np.zeros((0, 0), np.int64) if features is None else np.asarray(features, np.int64)
    positions = np.zeros((capacity, 0), np.int64) if positions is None else np.asarray(positions, np.int64)
    if features.ndim != 2 or features.shape[1] != len(feature_wires):
        raise ValueError("feature table/map shape mismatch")
    if positions.ndim != 2 or positions.shape[1] != len(position_wires) or len(positions) < capacity:
        raise ValueError("position table/map shape mismatch")
    blocks = [np.zeros(HEADER, np.int64)]
    size = HEADER

    def add(values):
        nonlocal size
        a = np.asarray(values, np.int64).reshape(-1)
        at = size
        blocks.append(a)
        size += len(a)
        return at

    def terms(values, width):
        a = np.asarray(values, np.int64).reshape(-1, width)
        if len(a) and not np.isin(a[:, -1], [-1, 0, 1]).all():
            raise ValueError("every graph coefficient must be a trit")
        wi = 0 if width == 2 else 1
        if len(a) and ((a[:, wi] < 0).any() or (a[:, wi] >= wires).any()):
            raise ValueError("term references an invalid wire")
        return add(a), len(a)

    cache_size = 0
    hs = []
    for h in heads:
        hd, nv = int(h["hd"]), len(h["v"])
        check_wires([*h["v"], *h["o"]])
        m = 0
        while 4 ** m < hd:
            m += 1
        if hd != 4 ** m or len(h["o"]) != nv:
            raise ValueError("heads require power-of-four width and matching V/output maps")
        qp, nq = terms(h["q"], 3)
        kp, nk = terms(h["k"], 3)
        for ts in (h["q"], h["k"]):
            if any(not 0 <= int(t[0]) < hd for t in ts):
                raise ValueError("head coordinate out of range")
        vp, op = add(h["v"]), add(h["o"])
        kc = cache_size
        vc = kc + capacity * hd
        sc = vc + capacity * nv
        qc = sc + capacity
        cache_size = qc + hd
        hs.append([h["depth"], hd, nv, qp, nq, kp, nk, vp, op, kc, vc, sc, qc])
    os = []
    for depth, out, left, gate in operations:
        lp, nl = terms(left, 2)
        gp, ng = terms(gate, 2)
        os.append([depth, out, lp, nl, gp, ng])
    hptr, optr = add(hs), add(os)
    fw, cw = add(feature_wires), add(constants)
    ef, pf, pw = add(features), add(positions[:capacity]), add(position_wires)
    iw, ow = add(inputs), add(outputs)
    depths = [h[0] for h in hs] + [o[0] for o in os]
    header = blocks[0]
    header[:23] = [VERSION, wires, max(depths, default=0), len(hs), len(os),
                   len(feature_wires), len(position_wires), len(features), capacity,
                   hptr, optr, fw, cw, len(constants), ef, pf, iw, len(inputs),
                   ow, len(outputs), cache_size, pw, HEADER]
    data = np.concatenate(blocks)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, data)
    actual = path if path.suffix == ".npy" else path.with_suffix(path.suffix + ".npy")
    meta = dict(version=VERSION, kind=kind, wires=wires, levels=int(header[2]),
                heads=len(hs), operations=len(os), capacity=capacity,
                inputs=len(inputs), outputs=len(outputs), cache_bytes=cache_size * 8,
                artifact_bytes=actual.stat().st_size,
                sha256=hashlib.sha256(actual.read_bytes()).hexdigest())
    actual.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def export_net(net, path, capacity=None, all_wires=False):
    """Materialize any tfs.net/Circuit instance, including its Python-built features.

    Runtime-specific virtual pages and ports are separate mutable inputs, not hidden
    feature callbacks. This exporter captures the circuit and ordinary token positions.
    """
    capacity = net.TREAL if capacity is None else capacity
    if capacity > net.TREAL:
        raise ValueError("capacity exceeds the graph's proved position range")
    left = [[] for _ in net.op_w]
    gate = [[] for _ in net.op_w]
    for r, w, c in zip(*net.op_l):
        left[int(r)].append((int(w), int(c)))
    for r, w, c in zip(*net.op_g):
        gate[int(r)].append((int(w), int(c)))
    ops = [(int(d), int(w), l, g) for d, w, l, g in zip(net.op_d, net.op_w, left, gate)]
    # Existing exports store coordinate scales directly in attention forms.
    # Materialize c*x as c*relu(x) - c*relu(-x), with c on a constant cell:
    # all actual projection coefficients remain trits, including 2^37 scales.
    # Reserve two preprocessing depths before each original head/op depth.
    ops = [(3 * d, w, l, g) for d, w, l, g in ops]
    constants = list(zip(net.cw, net.cv))
    nwire = net.n
    scaled, constant_wires = {}, {}

    def normalized_form(terms, depth):
        nonlocal nwire
        result = []
        for coord, wire, coef in zip(*terms):
            coord, wire, coef = int(coord), int(wire), int(coef)
            if coef in (-1, 0, 1):
                result.append((coord, wire, coef))
                continue
            key = (depth, wire, coef)
            if key not in scaled:
                if coef not in constant_wires:
                    constant_wires[coef] = nwire
                    constants.append((nwire, coef))
                    nwire += 1
                cw = constant_wires[coef]
                positive, negative, value = nwire, nwire + 1, nwire + 2
                nwire += 3
                ops.extend([(3 * depth - 2, positive, [(cw, 1)], [(wire, 1)]),
                            (3 * depth - 2, negative, [(cw, 1)], [(wire, -1)]),
                            (3 * depth - 1, value, [(positive, 1), (negative, -1)], [(one, 1)])])
                scaled[key] = value
            result.append((coord, scaled[key], 1))
        return result

    # Wire0 is not assumed to be the constant1 in every exporter.
    one = nwire
    nwire += 1
    constants.append((one, 1))
    heads = []
    for h in net.heads:
        q, k = normalized_form(h.q, h.depth), normalized_form(h.k, h.depth)
        heads.append(dict(depth=3 * h.depth, hd=h.hd, q=q, k=k, v=h.v, o=h.o))
    out = list(range(net.n)) if all_wires else [*net.out_w, net.fire_w, net.notfire_w,
                                               *getattr(net, "deny_w", [])]
    if not all_wires and hasattr(net, "active_w"):
        out.append(net.active_w)
    return write_artifact(path, wires=nwire, constants=constants,
                          operations=ops, heads=heads, feature_wires=net.fw, features=net.ftable,
                          position_wires=net.pw, positions=net.pos_features(np.arange(capacity)),
                          outputs=out, capacity=capacity, kind=getattr(net, "kind", "fs"))
