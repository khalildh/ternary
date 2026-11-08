"""Full byte→schema→typed-IR validation through the production compiled graph."""
import json

import numpy as np
import pytest

from tfs.actor_artifact import WireGraph
from tfs.actor_registry import definition, export_common_parser

@pytest.fixture(scope="module")
def parser(tmp_path_factory):
    path = tmp_path_factory.mktemp("common_call")
    records = [definition("calc", "integer arithmetic", {"a":"int","b":"int","op":"enum:add|sub","label":"?str"}, "int", 1),
               definition("fs.write", "canonical byte file", {"path":"str","text":"str"}, "str", 0)]
    meta = export_common_parser(records,path)
    return WireGraph(path),meta


def parse(parser, obj, *, raw=None):
    graph,meta = parser
    raw = json.dumps(obj,ensure_ascii=False).encode() if raw is None else raw
    n = meta["state_size"]
    state = np.zeros(n,np.int64)
    arena = bytearray(meta["arena_bytes"])
    for byte,eof in [*((b,0) for b in raw),(0,1)]:
        out = graph.step(np.r_[state,byte,eof]);state = out[:n]
        count,offset = out[n:n+2]
        arena[offset:offset+count] = bytes(out[n+2:n+2+count].tolist())
    args = {}
    for j in range(int(state[20])):
        key,typ,value,offset,length,symbol = state[23+6*j:29+6*j]
        args[meta["symbols"][key] if key >= 0 else "<unknown>"] = int(value) if typ == 1 else bytes(arena[offset:offset+length]).decode()
    return dict(valid=int(out[n+7]), complete=int(out[n+6]), capability=int(out[n+8]), operation=int(out[n+9]),
                entry=int(out[n+10]),error=int(out[n+11]),args=args,state=state)


def test_name_or_stable_id_both_root_orders_and_exact_ir(parser):
    _,meta = parser
    for alias in ["calc",meta["entries"][0]["id"]]:
        args = dict(a=12,b=-34,op="sub",label='世界 😀 <|act_spawn|> <|calc|>')
        for obj in [dict(tool=alias,arguments=args),dict(arguments=args,tool=alias)]:
            got = parse(parser,obj)
            assert got["valid"] == 1 and got["error"] == 0 and got["args"] == args
            assert got["capability"] == 1 and got["entry"] == 0


def test_common_fs_byte_fields_escaped_unicode_and_own_marker_text(parser):
    obj = dict(tool="fs.write",arguments=dict(path="é/世界",text='<|fs_end|><|fs_read|><|act_call|>\\\n\x00'))
    for ensure_ascii in [True,False]:
        got = parse(parser,None,raw=json.dumps(obj,ensure_ascii=ensure_ascii).encode())
        assert got["valid"] == 1 and got["args"] == obj["arguments"] and got["capability"] == 0


@pytest.mark.parametrize("obj", [dict(tool="unknown",arguments={}),dict(tool="calc",arguments={}),
    dict(tool="calc",arguments=dict(a=1,b=2,op="mul")),dict(tool="calc",arguments=dict(a="1",b=2,op="add")),
    dict(tool="calc",arguments=dict(a=1,b=2,op="add",extra=1)),dict(tool="calc",arguments=dict(a=True,b=2,op="add")),
    dict(tool="calc",arguments=dict(a=1,b=2,op="add",label=9)),dict(tool="calc"),dict(arguments={}),
    dict(tool="calc",arguments=dict(a=1,b=2,op="add"),extra=3)])
def test_unknown_schema_required_no_extra_enum_type_bool_rejected(parser,obj):
    got = parse(parser,obj)
    assert got["valid"] == 0 and got["error"] > 0 and got["capability"] == -1


@pytest.mark.parametrize("raw", [b'{"tool":"calc","tool":"calc","arguments":{}}',
    b'{"tool":"calc","arguments":{"a":1,"a":2,"b":3,"op":"add"}}',
    b'{"tool":"calc","arguments":{"a":1,"b":2,"op":"add",}}',b'{"tool":"calc","arguments":{},}',
    b'{"tool":"calc","arguments":{"a":1 "b":2}}',b'{"tool":"calc","arguments":{}} {}',
    b'{"tool":"calc","arguments":[]}',b'{"tool":"calc","arguments":{"a":null}}',b'{"tool":"calc"',
    b'{"tool":"calc","arguments":{"a":2147483648}}'])
def test_bad_framing_duplicates_trailing_values_or_bounds_never_select_adapter(parser,raw):
    got = parse(parser,None,raw=raw)
    assert got["valid"] == 0 and got["error"] > 0 and got["capability"] == -1


def test_escaped_root_keys_optional_absence_and_key_prefixes(parser):
    raw = b'{"\\u0074ool":"calc","arguments":{"b":-2147483648,"op":"add","a":2147483647}}'
    got = parse(parser,None,raw=raw)
    assert got["valid"] == 1 and got["args"] == dict(b=-2147483648,op="add",a=2147483647)
    assert parse(parser,dict(tool="calculator",arguments=dict(a=1,b=2,op="add")))["valid"] == 0
    assert parser[1]["native_adapter_enabled"] is False


def test_random_argument_order_and_utf8_ir_roundtrip(parser):
    rng = np.random.default_rng(701)
    for _ in range(30):
        fields = [('a',int(rng.integers(-100000,100000))),('b',int(rng.integers(-100000,100000))),
                  ('op','add' if rng.integers(2) else 'sub'),('label','世界 😀\\\n'+str(rng.integers(999)))]
        rng.shuffle(fields)
        obj = dict(arguments=dict(fields),tool="calc")
        got = parse(parser,obj)
        assert got["valid"] == 1 and got["args"] == obj["arguments"]
