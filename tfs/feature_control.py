"""Offline graph rewrite for device-produced token control permissions.

A permission suppresses selected feature columns through ordinary trit ReGLUs;
raw code columns and the model's token are preserved. Runtime has no token-class
branch or Python callback. The protocol frontend supplies the current permission.
"""


def guard_features(names, feature_wires, selected, start_wire, permission_wire):
    selected = tuple(selected)
    if len(set(selected)) != len(selected) or set(selected) - set(names):
        raise ValueError("feature control names are absent or repeated")
    if any(name.startswith("code") for name in selected):
        raise ValueError("raw token code cannot be gated as protocol control")
    mapping, operations = list(feature_wires), []
    for i, name in enumerate(names):
        if name in selected:
            raw = start_wire + len(operations)
            mapping[i] = raw
            operations.append((1, int(feature_wires[i]), [(raw, 1)], [(permission_wire, 1)]))
    return mapping, operations


def filesystem_controls(net):
    """Every non-code FS feature is semantic control, including marker indices."""
    if getattr(net, "kind", "fs") != "fs":
        raise ValueError("filesystem feature declaration requires the FS graph")
    if not any(name.startswith("code") for name in net.fnames):
        raise ValueError("filesystem graph has no raw token code columns")
    return tuple(name for name in net.fnames if not name.startswith("code"))
