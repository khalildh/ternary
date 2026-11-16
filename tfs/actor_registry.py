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
                    "ask", "msg", "echo", "sha", "find", "dictionary.lookup", "text.upper", "text.length", "wire.execute", "bind")
CAPABILITY_ID = {name: index for index, name in enumerate(CAPABILITY_ORDER)}
_OPS = {
    "fs": ("write", "read", "list", "delete"), "calc": ("add", "sub", "mul", "div"), "json": ("region",),
    "spell": ("spell", "rev", "len", "count", "at"), "big": ("add", "sub", "mul", "cmp", "div"),
    "sort": ("sort", "desc", "uniq", "rev", "min", "max", "kth", "count"), "vm.execute": ("execute",),
    "web.fetch": ("fetch", "follow"), "dns.resolve": ("resolve",), "ask": ("invoke",),
    "msg": ("ask", "get", "list", "put"), "echo": ("copy_latest",), "sha": ("sha256",), "find": ("search",),
    "dictionary.lookup": ("define",), "text.upper": ("upper",), "text.length": ("length",), "wire.execute": ("execute",), "bind": ("expand",),
}
OPERATIONS = {name: {op: index for index, op in enumerate(ops)} for name, ops in _OPS.items()}
_COMPONENTS = {
    "fs": "fs", "calc": "calc", "json": "json", "spell": "spell", "big": "big", "sort": "sort",
    "vm": "vm.execute", "fetch": "web.fetch", "fetch2": "web.fetch", "fetch3": "web.fetch",
    "fetch3_mask": "web.fetch", "dns": "dns.resolve", "ask": "ask", "ask_copy": "ask", "ask_mask": "ask",
    "msg": "msg", "msg_copy": "msg", "msg_mask": "msg", "echo": "echo", "sha": "sha", "find": "find",
    "find_mask": "find", "dictionary": "dictionary.lookup", "wire_vm": "wire.execute", "bind": "bind",
}
COMPONENT_CAPABILITY = {component: CAPABILITY_ID[name] for component, name in _COMPONENTS.items()}


def catalog():
    value = dict(version=CATALOG_VERSION, capability_order=list(CAPABILITY_ORDER), capability_ids=CAPABILITY_ID,
                 operations=OPERATIONS, component_capability=COMPONENT_CAPABILITY,
                 advertisement="separate proof-bound allowlist; slot presence is not enabled support",
                 reserved_unadvertised=["wire.execute", "bind"],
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



def definition(name, description, params, returns, capability, operation=0, *, operation_field=None):
    """Match PR285's stable definition ID; add an explicit compiled binding."""
    if not 0 <= capability <= 4294967295 or not -1 <= operation <= 255:
        raise ValueError("compiled registry binding outside bounded capability/op range")
    if operation == -1:
        if operation_field not in params or not params[operation_field].lstrip("?").startswith("enum:"):
            raise ValueError("dynamic operation needs an explicit enum argument field")
    elif operation_field is not None:
        raise ValueError("operation field requires dynamic operation=-1")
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
    binding = {"capability": int(capability), "operation": int(operation)}
    if operation_field is not None:
        binding["operation_field"] = operation_field
    return {"id": hashlib.sha256(canonical.encode()).hexdigest()[:12], **record,
            "binding": binding, "where": "compiled-weights"}


def export_common_parser(records, directory, *, max_args=8, arena_bytes=4096):
    """Compile immutable schema data into the Tern byte parser's trit weights.

    This is offline compilation only. Production runtime feeds bytes to the
    resulting graph, consumes its typed IR and uses a compiled native adapter.
    A parser binding is not proof that the corresponding adapter is enabled.
    """
    import os
    import subprocess
    import sys
    from ternary.paths import ROOT

    if not records or not 1 <= max_args <= 32 or not 1 <= arena_bytes <= 65536:
        raise ValueError("bounded nonempty registry required")
    patterns = ["tool", "arguments"]
    def symbol(text):
        if type(text) is not str:
            raise ValueError("registry strings must be exact Unicode text")
        text.encode("utf8")  # reject non-scalar Python surrogate strings
        if text not in patterns:
            patterns.append(text)
        return patterns.index(text)
    entries, aliases, expressions = [], set(), []
    for record in records:
        core = {key: record[key] for key in ("name", "description", "input_schema", "returns")}
        stable = hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
        if record["id"] != stable:
            raise ValueError("registry definition ID differs from its schema")
        for alias in (record["name"], record["id"]):
            if alias in aliases:
                raise ValueError("ambiguous registry name/ID alias")
            aliases.add(alias)
        schema, binding = record["input_schema"], record["binding"]
        if schema.get("type") != "object" or schema.get("additionalProperties") is not False:
            raise ValueError("only closed flat argument schemas are compiled")
        properties, required = schema["properties"], schema["required"]
        if len(properties) > max_args or len(set(required)) != len(required) or not set(required) <= set(properties):
            raise ValueError("schema fields exceed bounded IR")
        fields = []
        for key, prop in properties.items():
            typ = prop.get("type")
            if typ not in ("integer", "string") or set(prop) - {"type", "enum"} or (typ == "integer" and "enum" in prop):
                raise ValueError("schema type outside compiled flat profile")
            enums = prop.get("enum")
            if enums is not None and (not enums or len(set(enums)) != len(enums)):
                raise ValueError("enum must contain distinct nonempty exact strings")
            enum_ids = [] if enums is None else [symbol(item) for item in enums]
            kind = 1 if typ == "integer" else 2 if enums is None else 3
            fields.append(f'Field {{ key: {symbol(key)}, kind: {kind}, required: {str(key in required).lower()}, enums: {enum_ids} }}')
        cap, op = binding["capability"], binding["operation"]
        if type(cap) is not int or type(op) is not int or not 0 <= cap <= 4294967295 or not -1 <= op <= 255:
            raise ValueError("invalid compiled capability binding")
        if op == -1 and (binding.get("operation_field") not in properties or "enum" not in properties[binding["operation_field"]]):
            raise ValueError("dynamic operation requires an explicit compiled enum selector")
        expressions.append(f'Definition {{ name: {symbol(record["name"])}, id: {symbol(record["id"])}, capability: {cap}, operation: {op}, fields: [{", ".join(fields)}] }}')
        entries.append(record)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "compile.tern"
    byte_patterns = [list(item.encode("utf8")) for item in patterns]
    source.write_text('import actor_json_call as A\nfrom actor_json_call import Field, Definition\nlet a = args()\n' +
        f'let patterns: list[list[int]] = {byte_patterns}\n' +
        f'let definitions: list[A.Definition] = [{", ".join(expressions)}]\n' +
        f'A.export(A.build(patterns, definitions, {arena_bytes}, {max_args}), a[0])\n')
    proc = subprocess.run([sys.executable, "-m", "tern", str(source.resolve()), str(directory.resolve())], cwd=ROOT,
        env={**os.environ, "TERN_PATH": os.pathsep.join(map(str, [ROOT / "examples/wire", ROOT / "examples"]))},
        capture_output=True, text=True, timeout=120)
    if proc.returncode:
        raise RuntimeError(proc.stdout + proc.stderr)
    meta = dict(version=1, kind="compiled-common-json-parser", entries=entries, symbols=patterns,
                max_args=max_args, arena_bytes=arena_bytes, integer_profile="signed32",
                string_profile="strict JSON Unicode scalars to exact UTF8; no NFC", native_adapter_enabled=False,
                state_size=13+10+6*max_args+len(patterns), frame_offset=13, argument_offset=23, argument_stride=6)
    meta["sha256"] = hashlib.sha256(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    (directory / "common_parser.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
