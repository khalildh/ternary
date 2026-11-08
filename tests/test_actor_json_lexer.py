"""Flat-schema lexical semantics evaluated from compiled trit ReGLU operands."""
import json
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph

@pytest.fixture(scope="module")
def lexer(tmp_path_factory):
    directory = tmp_path_factory.mktemp("actor_json_lexer")
    result = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/actor_json_lexer_export.tern"),
                             str(directory)], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return WireGraph(directory)


def scan(net, raw):
    state = np.zeros(13, np.int64)
    events, payload = [], bytearray()
    for byte, eof in [*((b,0) for b in raw), (0,1)]:
        out = net.step(np.r_[state, byte, eof]); state = out[:13]
        if out[21]: payload = bytearray()
        payload.extend(out[17:17+out[16]].tolist())
        if out[13]:
            events.append((int(out[13]), bytes(payload) if out[13] == 5 else int(out[14]) if out[13] == 6 else None))
        if out[15]: events.append((int(out[15]), None))
    return state, events


def test_exact_string_bytes_integer_boundaries_and_number_delimiter_same_step(lexer):
    raw = b'{"tool":"calc","arguments":{"a":-2147483648,"b":2147483647,"empty":""}}'
    state, tokens = scan(lexer, raw)
    assert state[1] == 0
    assert tokens == [(1,None),(5,b'tool'),(3,None),(5,b'calc'),(4,None),(5,b'arguments'),(3,None),(1,None),
        (5,b'a'),(3,None),(6,-2147483648),(4,None),(5,b'b'),(3,None),(6,2147483647),(4,None),
        (5,b'empty'),(3,None),(5,b''),(2,None),(2,None)]
    assert scan(lexer,b'-0')[1] == [(6,0)]


def test_random_valid_strings_and_signed_integers_match_json(lexer):
    rng = np.random.default_rng(907)
    alphabet = list('ab世界😀𝄞\\"\n\t\x00')
    for _ in range(100):
        text = ''.join(alphabet[int(i)] for i in rng.integers(len(alphabet),size=int(rng.integers(0,12))))
        integer = int(rng.integers(-2147483648,2147483648))
        for ensure_ascii in (True,False):
            raw = json.dumps({'s':text,'i':integer},ensure_ascii=ensure_ascii).encode()
            state,tokens = scan(lexer,raw)
            assert state[1] == 0 and (5,text.encode()) in tokens and (6,integer) in tokens


@pytest.mark.parametrize('raw',[b'2147483648',b'-2147483649',b'123456789012345678901234567890',b'01',b'-00',b'-',
    b'1e2',b'1.0',b'+1',b'true',b'false',b'null',b'[]',b'"\\ud800"',b'"\xc0\x80"',b'\x0b'])
def test_schema_excluded_or_malformed_lexemes_sticky_reject(lexer,raw):
    state,_ = scan(lexer,raw)
    assert state[1] != 0
    out = lexer.step(np.r_[state,125,0])
    np.testing.assert_array_equal(out[:13],state)
    assert not out[13:].any()
