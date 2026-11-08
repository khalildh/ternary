"""Offline compiler policy for source-isolated native skill histories.

A forced result is consumed by its own protocol and declared readers; arbitrary
literal payloads do not become calls in unrelated tool parsers. The exported
composition graph materializes these permissions as ReGLU output wires.
"""


def readers(owner, target):
    if owner == target:
        return True
    # These protocols have separate force/copy/mask components at identical IDs.
    for family in (("ask", "ask_copy", "ask_mask"), ("msg", "msg_copy", "msg_mask"),
                   ("fetch", "fetch2", "fetch3", "fetch3_mask", "dns"), ("find", "find_mask")):
        if owner in family and target in family:
            return True
    # Compiled span readers already contain quote-group logic, and observe
    # response boundaries/content in order to copy or search those spans.
    return target in ("echo", "find", "find_mask")


def enabled_after(toolset, owner):
    return [1 if owner is None or readers(owner, t.kind) else 0 for t in toolset.tools]
