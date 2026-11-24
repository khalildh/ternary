"""Offline serialization of compiled skills for the integer Tern runtime.

Python is used only to read the existing Python exporters' artifacts. The resulting
single int64 tensor contains all feature weights and graph operands; execution does
not import Python skill implementations. See examples/skill_runtime.tern.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

VERSION = 2
HEADER = 32
HEAD = 13
OP = 6


def file_sha256(path):
    """Bounded hashing for large immutable circuit tensors."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_artifact(path, *, wires, constants=(), operations=(), heads=(),
                   feature_wires=(), features=None, position_wires=(), positions=None,
                   inputs=(), outputs=(), capacity=1024, kind="transition", token_input=None, position_input=None, position_specs=None):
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
    if token_input is not None and not 0 <= token_input < len(inputs):
        raise ValueError("token_input must name an explicit input cell")
    if any(int(o[0]) < 1 for o in operations) or any(int(h["depth"]) < 1 for h in heads):
        raise ValueError("operation/head depth must be positive")
    if position_input is not None and not 0 <= position_input < len(inputs):
        raise ValueError("position_input must name an explicit input cell")
    specs = None if position_specs is None else np.asarray(position_specs, np.int64).reshape(-1, 2)
    if specs is not None and (len(specs) != len(position_wires) or not np.isin(specs[:, 0], np.arange(9)).all()):
        raise ValueError("position encoding/map shape or opcode differs")
    features = np.zeros((0, 0), np.int64) if features is None else np.asarray(features, np.int64)
    positions = np.zeros((capacity, 0), np.int64) if positions is None else np.asarray(positions, np.int64)
    if features.ndim != 2 or features.shape[1] != len(feature_wires):
        raise ValueError("feature table/map shape mismatch")
    if specs is None and (positions.ndim != 2 or positions.shape[1] != len(position_wires) or len(positions) < capacity):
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
        vcap = int(h.get("virtual_capacity", 0))
        if vcap < 0:
            raise ValueError("negative virtual capacity")
        kc = cache_size
        vc = kc + (capacity + vcap) * hd
        sc = vc + (capacity + vcap) * nv
        qc = sc + capacity + vcap
        cache_size = qc + hd
        hs.append([h["depth"], hd, nv, qp, nq, kp, nk, vp, op, kc, vc, sc, qc])
    os = []
    for depth, out, left, gate in operations:
        lp, nl = terms(left, 2)
        gp, ng = terms(gate, 2)
        os.append([depth, out, lp, nl, gp, ng])
    hptr, optr = add(hs), add(os)
    fw, cw = add(feature_wires), add(constants)
    ef, pf, pw = add(features), add(positions[:capacity] if specs is None else specs), add(position_wires)
    vptr = add([int(h.get("virtual_capacity", 0)) for h in heads])
    iw, ow = add(inputs), add(outputs)
    depths = [h[0] for h in hs] + [o[0] for o in os]
    header = blocks[0]
    header[:23] = [VERSION, wires, max(depths, default=0), len(hs), len(os),
                   len(feature_wires), len(position_wires), len(features), capacity,
                   hptr, optr, fw, cw, len(constants), ef, pf, iw, len(inputs),
                   ow, len(outputs), cache_size, pw, HEADER]
    header[24] = 0 if token_input is None else token_input + 1
    header[25] = 0 if position_input is None else position_input + 1
    header[26] = int(specs is not None)
    header[27] = 32768 if specs is not None else capacity
    header[28] = vptr if len(heads) else 0
    data = np.concatenate(blocks)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, data)
    actual = path if path.suffix == ".npy" else path.with_suffix(path.suffix + ".npy")
    meta = dict(version=VERSION, kind=kind, wires=wires, levels=int(header[2]),
                heads=len(hs), operations=len(os), capacity=capacity,
                inputs=len(inputs), outputs=len(outputs), cache_bytes=cache_size * 8,
                artifact_bytes=actual.stat().st_size,
                sha256=file_sha256(actual))
    actual.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def position_specs(names):
    """Compile the existing base32 positional embedding into fixed integer descriptors."""
    result = []
    codes = {"a": 2, "b": 3, "c": 4, "aa": 5, "bb": 6, "cc": 7, "ss": 8}
    for name in names:
        if name in ("pos", "bos"):
            result.append((0 if name == "pos" else 1, 0))
        else:
            offset, digit = name[1:].split("_")
            offset = -int(offset[1:]) if offset.startswith("m") else int(offset)
            result.append((codes[digit], offset))
    return result


def export_net(net, path, capacity=None, all_wires=False, device_token=False, virtual_capacity=0,
               control_features=None, extra_outputs=()):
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
        heads.append(dict(depth=3 * h.depth, hd=h.hd, q=q, k=k, v=h.v, o=h.o,
                          virtual_capacity=virtual_capacity if h.name == "copy" or h.name in getattr(net, "vheads", ()) else 0))
    out = list(range(net.n)) if all_wires else [*net.out_w, net.fire_w, net.notfire_w,
                                               *getattr(net, "deny_w", [])]
    if not all_wires and hasattr(net, "active_w"):
        out.append(net.active_w)
    if extra_outputs:
        if all_wires:
            raise ValueError("named extra outputs cannot be combined with all_wires")
        if any(name not in net.names for name in extra_outputs):
            raise ValueError("named extra output absent from graph")
        out.extend(int(net.names[name]) for name in extra_outputs)
    token_wire = nwire
    inputs = []
    if device_token:
        inputs.append(token_wire)
        nwire += 1
    feature_wires = net.fw
    if control_features is not None:
        from .feature_control import guard_features
        permission_wire = nwire
        inputs.append(permission_wire)
        nwire += 1
        feature_wires, guards = guard_features(net.fnames, net.fw, control_features, nwire, permission_wire)
        nwire += len(guards)
        # Reserve one complete level ahead of all graph and coefficient-lowering
        # operations. No head may read a guarded feature before its ReGLU writes.
        ops = [(d + 1, w, l, g) for d, w, l, g in ops] + guards
        heads = [{**h, "depth": h["depth"] + 1} for h in heads]
    meta = write_artifact(path, wires=nwire, constants=constants,
                          inputs=inputs,
                          token_input=0 if device_token else None,
                          operations=ops, heads=heads, feature_wires=feature_wires, features=net.ftable,
                          position_wires=net.pw, positions=net.pos_features(np.arange(capacity)),
                          position_specs=position_specs(net.pnames), outputs=out, capacity=capacity, kind=getattr(net, "kind", "fs"))
    if control_features is not None or extra_outputs:
        meta["interface"] = dict(control_input=int(device_token) if control_features is not None else None,
                                 control_features=list(control_features or ()),
                                 extra_outputs={name: len(out) - len(extra_outputs) + i
                                                for i, name in enumerate(extra_outputs)},
                                 permission="binary current-token control permission; raw code preserved")
        actual = Path(path) if Path(path).suffix == ".npy" else Path(path).with_suffix(Path(path).suffix + ".npy")
        actual.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def export_virtual_projector(net, path):
    """Compile virtual token/tape K/V projection into an explicit-input trit graph.

    Outputs concatenate K and V for each virtual reader in real-head order.
    Inputs are [token,virtual_position] for token pages; tape pages additionally
    carry the byte-window cells. No Python feature callback runs when paging.
    """
    eligible = [(i, h) for i, h in enumerate(net.heads)
                if h.name == "copy" or h.name in getattr(net, "vheads", ())]
    if not eligible:
        return None
    nwire, constants, operations = net.n, list(zip(net.cw, net.cv)), []
    constant_map, scaled = {}, {}

    def wire():
        nonlocal nwire
        w = nwire
        nwire += 1
        return w

    def constant(value):
        if value not in constant_map:
            constant_map[value] = wire()
            constants.append((constant_map[value], value))
        return constant_map[value]

    one = constant(1)
    token, position = wire(), wire()
    tape = hasattr(net, "win") and hasattr(net, "wt")
    inputs = [token, position]
    fw, ft = net.fw, net.ftable
    if tape:
        inputs.extend(int(net.fw[i]) for i in net.win)
        constants.append((int(net.fw[net.wt]), 1))
        fw, ft = [], None

    def linear(terms):
        normalized = []
        for w, c in terms:
            w, c = int(w), int(c)
            if c in (-1, 0, 1):
                normalized.append((w, c))
            else:
                key = w, c
                if key not in scaled:
                    cp, positive, negative, value = constant(c), wire(), wire(), wire()
                    operations.extend([(1, positive, [(cp, 1)], [(w, 1)]),
                                       (1, negative, [(cp, 1)], [(w, -1)]),
                                       (2, value, [(positive, 1), (negative, -1)], [(one, 1)])])
                    scaled[key] = value
                normalized.append((scaled[key], 1))
        out = wire()
        operations.append((3, out, normalized, [(one, 1)]))
        return out

    outputs, mapping = [], []
    for index, head in eligible:
        key_offset = len(outputs)
        coord, wi, coef = head.k
        for d in range(head.hd):
            outputs.append(linear([(w, c) for k, w, c in zip(coord, wi, coef) if k == d]))
        value_offset = len(outputs)
        outputs.extend(int(w) for w in head.v)
        mapping.append(dict(head=index, name=head.name, key_offset=key_offset,
                            value_offset=value_offset, key_width=head.hd, value_width=len(head.v)))
    meta = write_artifact(path, wires=nwire, constants=constants, operations=operations,
                          feature_wires=fw, features=ft, position_wires=net.pw,
                          position_specs=position_specs(net.pnames), inputs=inputs, outputs=outputs,
                          token_input=None if tape else 0, position_input=1, capacity=1,
                          kind="virtual-tape-projection" if tape else "virtual-token-projection")
    meta.update(head_map=mapping, input_layout="token,position,window[]" if tape else "token,position")
    actual = Path(path)
    actual.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def export_toolset(step, out, capacity=1024, kinds=None, virtual_capacity=0):
    """Freeze feature callbacks and all graph operands from a merged checkpoint.

    This loads no language-model weights. The result is a runner artifact per
    registered component, including mask/copy companions, plus a composition manifest.
    Runtime paging/ports are not asserted implemented by this export operation.
    """
    from . import tools as TL
    ts = TL.Toolset.load(step)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    selected = set(kinds) if kinds is not None else {t.kind for t in ts.tools}
    missing = selected - {t.kind for t in ts.tools}
    if missing:
        raise ValueError(f"checkpoint has no components {sorted(missing)}")
    artifacts = []
    for t in ts.tools:
        if t.kind not in selected:
            continue
        meta = export_net(t.net, out / f"{t.kind}.npy", capacity=capacity, device_token=True,
                          virtual_capacity=virtual_capacity)
        if virtual_capacity:
            meta["virtual_projector"] = export_virtual_projector(t.net, out / f"{t.kind}_virtual.npy")
        artifacts.append({**meta, "kind": t.kind, "file": f"{t.kind}.npy", "mode": TL.mode(t), "priority": t.priority})
    complete = selected == {t.kind for t in ts.tools}
    composition = export_composition(ts, out / "composition.npy", capacity) if complete else None
    (out / "components.txt").write_text("".join(c["kind"] + "\n" for c in artifacts))
    manifest = dict(composition=composition, composition_semantics="source-isolated-v1",
                    control_layout="force,token,deny[V],next_tool_enable[components]", version=VERSION, checkpoint=str(Path(step).resolve()), vocabulary=ts.V,
                    capacity=capacity, tools=ts.meta(), circuits=artifacts,
                    scope="compiled graphs; paging, I/O and decoder composition require their runtime integration")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def export_composition(ts, path, capacity=1024):
    """Compile priority arbitration and token denial into trit ReGLU weights.

    Inputs concatenate each component's exported output map. Outputs are
    [force_bit, forced_token_id, deny_token0,...]. Physical execution and model
    sampling consume those wires; they do not decide skill priority in host code.
    Identical class/permission patterns share wires, keeping large vocabularies small.
    """
    from . import tools as TL
    constants, operations, depth, constant_map = [], [], [], {}

    def wire():
        w = len(depth)
        depth.append(0)
        return w

    def constant(value):
        if value not in constant_map:
            constant_map[value] = wire()
            constants.append((constant_map[value], value))
        return constant_map[value]

    one, zero = constant(1), constant(0)
    inputs, slices = [], []
    for t in ts.tools:
        n = ts.nb + 2 + len(getattr(t.net, "deny_w", [])) + int(hasattr(t.net, "active_w"))
        cells = [wire() for _ in range(n)]
        slices.append(cells)
        inputs.extend(cells)

    def op(left, gate=None):
        gate = [(one, 1)] if gate is None else gate
        w = wire()
        d = max([0, *(depth[i] for i, _ in [*left, *gate])]) + 1
        depth[w] = d
        operations.append((d, w, left, gate))
        return w

    before, gated_fire = [], []
    bits = [[] for _ in range(ts.nb)]
    for cells in slices:
        gate = [(one, 1), *((f, -1) for f in before)]
        gated_fire.append(op([(cells[ts.nb], 1)], gate))
        for b in range(ts.nb):
            bits[b].append(op([(cells[b], 1)], gate))
        before.append(cells[ts.nb])
    code = [op([(w, 1) for w in ws]) for ws in bits]
    force = op([(w, 1) for w in gated_fire])
    digits = [op([(constant(1 << b), 1)], [(w, 1)]) for b, w in enumerate(code)]
    forced_id = op([(w, 1) for w in digits])
    none_fires = op([(one, 1), *((f, -1) for f in before)], [(one, 1)])
    masks = []
    for t, cells in zip(ts.tools, slices):
        if TL.mode(t) == "mask":
            deny = cells[ts.nb + 2:-1]
            active = op([(cells[-1], 1)], [(none_fires, 1)])
            gated = [op([(w, 1)], [(none_fires, 1)]) for w in deny]
            masks.append((t, gated, active))
    patterns, token_wires = {}, []
    for v in range(ts.V):
        terms = [(one, 1)] if ts.M[v] else []
        for t, denied, active in masks:
            terms.extend((denied[int(c)], 1) for c in np.flatnonzero(ts.Mk[t.kind][v]))
            if ts.U[t.kind][v]:
                terms.append((active, -1))
        pattern = tuple(terms)
        if pattern not in patterns:
            patterns[pattern] = op([(one, 1)], terms) if terms else zero
        token_wires.append(patterns[pattern])
    from .flow import readers
    # Source permissions for the NEXT consumed token; model-written tokens
    # (no forcing source) advance every tool. These are graph outputs, not host policy.
    routes = []
    for target in ts.tools:
        denied_sources = [f for owner, f in zip(ts.tools, gated_fire) if not readers(owner.kind, target.kind)]
        routes.append(op([(one, 1), *((f, -1) for f in denied_sources)]))
    return write_artifact(path, wires=len(depth), constants=constants, operations=operations,
                          inputs=inputs, outputs=[force, forced_id, *token_wires, *routes],
                          capacity=capacity, kind="skill-composition")


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step")
    p.add_argument("out")
    p.add_argument("--capacity", type=int, default=1024)
    p.add_argument("--virtual-capacity", type=int, default=0, help="bounded virtual K/V rows per reader")
    p.add_argument("--tools", help="comma-separated component names; default every component in tools.json")
    a = p.parse_args()
    manifest = export_toolset(a.step, a.out, a.capacity, a.tools.split(",") if a.tools else None, a.virtual_capacity)
    print(json.dumps(dict(vocabulary=manifest["vocabulary"],
                         circuits=[c["kind"] for c in manifest["circuits"]],
                         cache_bytes=sum(c["cache_bytes"] for c in manifest["circuits"])), indent=2))


if __name__ == "__main__":
    main()
