"""Offline schema/validation for compiled skill-control ABI2.

This module does not parse tokens, schedule actors, grant calls or run tools.
Production producers/consumers are Tern circuits; Python validates captured wires
and writes immutable interface metadata for exporters, datasets and evaluators.
Capability/operation IDs come from the pinned registry, not this module.
"""
import hashlib
import json
from enum import IntEnum
from numbers import Integral

VERSION = 2
ABSENT = -1


class SourceRole(IntEnum):
    MODEL = 0
    SKILL_FORCED = 1
    ACTOR_TASK = 2
    ACTOR_MAIL = 3
    ACTOR_RUNTIME = 4
    COMMON_ADAPTER = 5
    LATENT_REENCODE = 6
    CAPABILITY_RESULT = 7


class FieldMode(IntEnum):
    CONTROL = 0
    ARGS = 1
    LITERAL = 2
    RETURN = 3
    REGION = 4


class TerminalStatus(IntEnum):
    NONE = 0
    OK = 1
    ERROR = 2
    CANCEL = 3


EVENT_FIELDS = (
    "accepted_cap", "accepted_op", "accepted_ticket", "terminal_cap", "terminal_status", "error_code",
    "next_field_owner", "next_field_mode", "next_field_ticket", "force_cap", "force_component", "next_actor_enable",
)
EVENT_INDEX = {name: i for i, name in enumerate(EVENT_FIELDS)}
EVENT_CELLS = len(EVENT_FIELDS)
EMPTY_EVENT = (-1, -1, -1, -1, 0, 0, -1, 0, -1, -1, -1, 1)


def schema():
    return dict(version=VERSION, storage="int64", absent=ABSENT,
                source_roles={x.name: int(x) for x in SourceRole},
                field_modes={x.name: int(x) for x in FieldMode},
                terminal_status={x.name: int(x) for x in TerminalStatus},
                event_fields=list(EVENT_FIELDS), event_cells=EVENT_CELLS,
                preview={"request": "Ncap binary cells; at most one canonical request",
                         "op_hint": "Ncap cells; -1 when not yet determined"},
                grant={"grant": "Ncap binary cells", "ticket": "Ncap cells; -1 absent"},
                next_model_routes="Ncomponent binary cells; separate from legacy source routes",
                legacy_control="force, token, deny[V], source_routes[Ncomponent]",
                timing="preview current token from pre-state; grant before commit; field/routes describe next token",
                common_adapter="existing accepted cap/op/ticket; no second charge or actor interception")


def schema_sha256():
    return hashlib.sha256(json.dumps(schema(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_preview(request, op_hint, capabilities):
    if len(request) != capabilities or len(op_hint) != capabilities:
        raise ValueError("skill preview shape differs from registry")
    if any(not isinstance(x, Integral) or isinstance(x, bool) or x not in (0, 1) for x in request) or sum(request) > 1:
        raise ValueError("skill preview is not a canonical one-hot request")
    if any(not isinstance(x, Integral) or isinstance(x, bool) or x < ABSENT for x in op_hint):
        raise ValueError("invalid operation hint")


def validate_event(event, capabilities, components, *, role, grant=None, tickets=None):
    if len(event) != EVENT_CELLS or any(not isinstance(x, Integral) or isinstance(x, bool) for x in event):
        raise ValueError("skill event is not an int64 ABI2 record")
    role = SourceRole(role)
    d = dict(zip(EVENT_FIELDS, map(int, event)))
    for name in ("accepted_cap", "terminal_cap", "next_field_owner", "force_cap"):
        if not ABSENT <= d[name] < capabilities:
            raise ValueError(f"{name} outside registry")
    if not ABSENT <= d["force_component"] < components:
        raise ValueError("force component outside bundle")
    mode, terminal = FieldMode(d["next_field_mode"]), TerminalStatus(d["terminal_status"])
    if d["next_actor_enable"] not in (0, 1):
        raise ValueError("actor interception flag is not binary")
    if d["accepted_cap"] == ABSENT:
        if d["accepted_op"] != ABSENT or d["accepted_ticket"] != ABSENT:
            raise ValueError("absent acceptance has an operation/ticket")
    else:
        if role != SourceRole.MODEL:
            raise ValueError("non-model token charged as a new native call")
        if d["accepted_op"] < ABSENT or d["accepted_ticket"] < 0:
            raise ValueError("accepted call has invalid operation/ticket")
        if grant is None or tickets is None or len(grant) != capabilities or len(tickets) != capabilities:
            raise ValueError("accepted call lacks a registry-sized grant/ticket witness")
        c = d["accepted_cap"]
        if grant[c] != 1 or tickets[c] != d["accepted_ticket"]:
            raise ValueError("accepted call differs from granted ticket")
    if mode == FieldMode.CONTROL:
        if d["next_field_owner"] != ABSENT or d["next_field_ticket"] != ABSENT:
            raise ValueError("control mode retains a native field owner/ticket")
    elif d["next_field_owner"] == ABSENT or d["next_field_ticket"] < 0:
        raise ValueError("native field lacks an owner/ticket")
    if (d["force_cap"] == ABSENT) != (d["force_component"] == ABSENT):
        raise ValueError("force owner and component disagree")
    if d["force_cap"] != ABSENT and d["force_cap"] != d["next_field_owner"]:
        raise ValueError("forced result escaped its native field scope")
    if (mode != FieldMode.CONTROL or d["force_cap"] != ABSENT) and d["next_actor_enable"]:
        raise ValueError("native field/result permits actor interception")
    if terminal == TerminalStatus.NONE:
        if d["terminal_cap"] != ABSENT or d["error_code"] != 0:
            raise ValueError("absent terminal has capability/error payload")
    elif d["terminal_cap"] == ABSENT:
        raise ValueError("terminal lacks capability")
    if terminal == TerminalStatus.ERROR:
        if d["error_code"] <= 0:
            raise ValueError("error terminal lacks error code")
    elif d["error_code"] != 0:
        raise ValueError("non-error terminal has error code")
    return d


def tern_module():
    lines = ["# Generated ABI constants; semantic producers/consumers remain compiled circuits.",
             "# tfs/skill_abi.py is offline schema/export validation only.", f"let VERSION = {VERSION}",
             f"let ABSENT = {ABSENT}", f"let EVENT_CELLS = {EVENT_CELLS}"]
    for prefix, values in (("ROLE", SourceRole), ("FIELD", FieldMode), ("TERMINAL", TerminalStatus)):
        lines.extend(f"let {prefix}_{item.name} = {int(item)}" for item in values)
    lines.extend(f"let EVENT_{name.upper()} = {i}" for i, name in enumerate(EVENT_FIELDS))
    return "\n".join(lines) + "\n"
