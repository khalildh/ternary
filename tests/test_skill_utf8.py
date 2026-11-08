import subprocess
import sys

import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph


@pytest.fixture(scope='module')
def validator(tmp_path_factory):
    path = tmp_path_factory.mktemp('utf8-circuit')
    result = subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/skill_utf8_export.tern'),str(path)],
                            cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert result.returncode == 0,result.stdout+result.stderr
    return WireGraph(path)


def validate(graph,raw):
    state = [0,128,191,0]
    for byte in raw:
        state = graph.step([*state,byte,1,0])[:4].tolist()
    return graph.step([*state,0,0,1])[:4]


def test_complete_utf8_fragments_and_no_normalization(validator):
    for value in ('','a\x00\n','é','e\u0301','中','😀','\u007f','\u0080','\u07ff','\u0800','\ud7ff','\ue000','\uffff','\U00010000','\U0010ffff'):
        assert validate(validator,value.encode())[3] == 0
    # Finalizing a prefix is an error, while retaining state between BPE pieces is valid.
    part = validator.step([0,128,191,0,0xc3,1,0])
    assert part[:4].tolist() == [1,128,191,0]
    assert validator.step([*part[:4],0xa9,1,1])[3] == 0
    assert validator.step([*part[:4],0,0,1])[3] == 100


def test_invalid_utf8_is_sticky_and_matches_python(validator):
    invalid = [b'\xc0\xaf',b'\xed\xa0\x80',b'\xf4\x90\x80\x80',b'\xf5\x80\x80\x80',
               b'\xe0\x80\xaf',b'\xf0\x80\x80\xaf',b'\x80',b'\xff',b'\xc2a']
    for raw in invalid:
        with pytest.raises(UnicodeDecodeError):
            raw.decode('utf8')
        assert validate(validator,raw)[3] == 100
        assert validate(validator,raw+b'a')[3] == 100
    for first in range(256):
        for suffix in (b'',b'a',b'\x80',b'\x80\x80',b'\xbf\xbf\xbf'):
            raw = bytes([first])+suffix
            try:
                raw.decode('utf8')
                expected = 0
            except UnicodeDecodeError:
                expected = 100
            assert validate(validator,raw)[3] == expected,raw
