"""The original actor token protocol parser, compiled into trit weights."""
import subprocess
import sys
import os

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs import act

from test_actor_control import Net


@pytest.fixture(scope="module")
def parser_net(tmp_path_factory):
    path = tmp_path_factory.mktemp("actor_parser")
    r = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/actor_parser_export.tern"),
                        str(path), "177147", "8"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    return Net(path), act.Layout(177147)


def check_tokens(net, lay, tokens):
    ref = act.Parser(lay, max_field=8)
    state = np.zeros(6, np.int64)
    errors = {"reserved": 1, "unexpected": 2, "nested": 3, "empty": 4, "field": 5}
    completed = []
    for pos, token in enumerate(tokens):
        row = net(state, np.array([pos, token], np.int64))
        action = ref.feed(int(token))
        assert bool(row[6]) == (action is not None), (pos, token, row, action)
        if action is not None:
            expected = 16 if action.kind == "malformed" else act.NAMES.index(action.kind)
            assert row[7] == expected
            if action.error:
                assert row[8] == errors[action.error.split("_")[0]]
            else:
                assert row[8] == 0
                fields = []
                for i in range(int(row[13])):
                    start, length = map(int, row[9 + 2 * i:11 + 2 * i])
                    fields.append(list(tokens[start:start + length]))
                assert fields == action.fields, (row, fields, action.fields)
            completed.append(action.kind)
        state = row[:6]
        assert state[0] == (0 if ref.kind is None else act.NAMES.index(ref.kind) + 1)
        if ref.kind is not None:
            assert state[1] == len(ref.fields) - 1
            assert state[3] == len(ref.fields[0])
            assert state[5] == (len(ref.fields[1]) if len(ref.fields) == 2 else 0)
    return completed


def test_original_protocol_fields_are_token_spans(parser_net):
    net, lay = parser_net
    tokens = [4, 12, lay.TOOLS, lay.CALL, 101, 102, lay.ARGS, 201, 202, lay.END,
              lay.SPAWN, 301, 302, lay.END, lay.WAIT, lay.RECV, lay.ANSWER, 401, lay.END]
    assert check_tokens(net, lay, tokens) == ["tools", "call", "spawn", "wait", "recv", "answer"]


def test_malformed_nested_empty_reserved_and_long_fields(parser_net):
    net, lay = parser_net
    tokens = [lay.END, lay.ARGS, lay.RET, lay.SPAWN, lay.END, lay.CALL, lay.ANSWER,
              lay.SPAWN, *list(range(9)), lay.CALL, 1, lay.ARGS, 2, lay.ARGS]
    assert set(check_tokens(net, lay, tokens)) == {"malformed"}


def test_random_token_streams_match_host_parser(parser_net):
    net, lay = parser_net
    rng = np.random.default_rng(719)
    tokens = rng.choice(np.array([*range(20), *range(lay.v0, lay.V), lay.V + 7]), size=5000).tolist()
    check_tokens(net, lay, tokens)


def test_native_metal_token_parser(tmp_path, parser_net):
    from tern import target
    from tern.compiler import build
    from tfs.actor_artifact import normalize
    if sys.platform != "darwin" or not target.RUNS_COMPILED or os.environ.get("TERN_NO_GPU") == "1":
        pytest.skip("requires native Metal")
    net, lay = parser_net
    export_dir = tmp_path / "parser"
    export_dir.mkdir()
    subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/actor_parser_export.tern"),
                    str(export_dir), str(lay.v0), "8"], cwd=ROOT, check=True, capture_output=True, text=True)
    normalize(export_dir, tmp_path / "parser.npy")
    tokens = [lay.TOOLS, lay.SPAWN, 1, 70000, lay.END, lay.WAIT, lay.CALL, 101, lay.ARGS, 102,
              lay.END, lay.CALL, lay.ANSWER, lay.RET, lay.ANSWER, 177146, lay.END]
    events = np.stack([np.arange(len(tokens)), tokens], axis=1).astype(np.int64)
    expected, state = [], np.zeros(6, np.int64)
    for event in events:
        row = net(state, event)
        expected.append(row)
        state = row[:6]
    np.save(tmp_path / "events.npy", events)
    exe = tmp_path / "actor_control_run"
    source = ROOT / "examples/actor_control_run.tern"
    build(source.read_text(), exe, source)
    result = subprocess.run([str(exe), str(tmp_path / "parser.npy"), str(tmp_path / "events.npy"),
                             str(tmp_path / "out.npy"), "6"], cwd=ROOT, capture_output=True, text=True,
                            timeout=90, env={**os.environ, "TERN_DEVICE": "gpu", "TERN_GPU_LOG": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    np.testing.assert_array_equal(np.load(tmp_path / "out.npy"), expected)
    assert "gpu" in result.stderr.lower() or "metal" in result.stderr.lower()
