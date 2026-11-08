"""Offline immutable tables for compiled native actor registry frontends.

Runtime decoding, schema checks and dispatch belong to Tern circuits. This file
only serializes tokenizer/approved-definition data and stable identities.
"""
import hashlib
import json
from pathlib import Path

from .token_bytes import byte_alphabet, export_token_bytes

CATALOG_VERSION = 1
# Fixed slots are declarations, never an automatic public allowlist or proof.
CAPABILITY_ORDER = ("fs", "calc", "json", "spell", "big", "sort", "vm.execute", "web.fetch", "dns.resolve",
                    "ask", "msg", "echo", "sha", "find", "dictionary.lookup", "text.upper", "text.length", "wire.execute")
CAPABILITY_ID = {name: index for index, name in enumerate(CAPABILITY_ORDER)}
_OPS = {
    "fs": ("write", "read", "list", "delete"), "calc": ("add", "sub", "mul", "div"), "json": ("region",),
    "spell": ("spell", "rev", "len", "count", "at"), "big": ("add", "sub", "mul", "cmp", "div"),
    "sort": ("sort", "desc", "uniq", "rev", "min", "max", "kth", "count"), "vm.execute": ("execute",),
    "web.fetch": ("fetch", "follow"), "dns.resolve": ("resolve",), "ask": ("invoke",),
    "msg": ("ask", "get", "list", "put"), "echo": ("copy_latest",), "sha": ("sha256",), "find": ("search",),
    "dictionary.lookup": ("define",), "text.upper": ("upper",), "text.length": ("length",), "wire.execute": ("execute",),
}
OPERATIONS = {name: {op: index for index, op in enumerate(ops)} for name, ops in _OPS.items()}
_COMPONENTS = {
    "fs": "fs", "calc": "calc", "json": "json", "spell": "spell", "big": "big", "sort": "sort",
    "vm": "vm.execute", "fetch": "web.fetch", "fetch2": "web.fetch", "fetch3": "web.fetch",
    "fetch3_mask": "web.fetch", "dns": "dns.resolve", "ask": "ask", "ask_copy": "ask", "ask_mask": "ask",
    "msg": "msg", "msg_copy": "msg", "msg_mask": "msg", "echo": "echo", "sha": "sha", "find": "find",
    "find_mask": "find", "dictionary": "dictionary.lookup", "wire_vm": "wire.execute",
}
COMPONENT_CAPABILITY = {component: CAPABILITY_ID[name] for component, name in _COMPONENTS.items()}


def catalog():
    value = dict(version=CATALOG_VERSION, capability_order=list(CAPABILITY_ORDER), capability_ids=CAPABILITY_ID,
                 operations=OPERATIONS, component_capability=COMPONENT_CAPABILITY,
                 advertisement="separate proof-bound allowlist; slot presence is not enabled support",
                 reserved_unadvertised=["wire.execute"],
                 dns_scope="standalone MODEL DNS request uses dns.resolve; internal web DNS retains web.fetch ticket",
                 continuation="transport phases/copy/mask/pagination reuse their accepted logical ticket",
                 field_codec="owned protocol profiles; FS canonical UTF8-byte codec is distinct from legacy token identity")
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return {**value, "sha256": hashlib.sha256(canonical.encode()).hexdigest()}


def tern_catalog():
    lines = ["# Generated fixed registry slots; this is not an enabled-capability manifest.", f"let VERSION = {CATALOG_VERSION}",
             f"let CAPABILITIES = {len(CAPABILITY_ORDER)}"]
    for name, index in CAPABILITY_ID.items():
        prefix = name.replace(".", "_").upper()
        lines.append(f"let CAP_{prefix} = {index}")
        for op, number in OPERATIONS[name].items():
            lines.append(f"let OP_{prefix}_{op.upper()} = {number}")
    return "\n".join(lines) + "\n"



def definition(name, description, params, returns, capability, operation=0):
    """Match PR285's stable definition ID; add an explicit compiled binding."""
    if not 0 <= capability <= 4294967295 or not 0 <= operation <= 255:
        raise ValueError("compiled registry binding outside bounded capability/op range")
    properties, required = {}, []
    for key, typ in params.items():
        if not typ.startswith("?"):
            required.append(key)
        typ = typ.lstrip("?")
        if typ.startswith("enum:"):
            properties[key] = {"type": "string", "enum": typ[5:].split("|")}
        elif typ in ("int", "str"):
            properties[key] = {"type": {"int": "integer", "str": "string"}[typ]}
        else:
            raise ValueError("registry schema outside the advertised bounded types")
    schema = {"type": "object", "properties": properties, "required": required, "additionalProperties": False}
    record = dict(name=name, description=description, input_schema=schema, returns=returns)
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return {"id": hashlib.sha256(canonical.encode()).hexdigest()[:12], **record,
            "binding": {"capability": int(capability), "operation": int(operation)}, "where": "compiled-weights"}
