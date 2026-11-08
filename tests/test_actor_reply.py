"""Compiled native actor replies, checked as actual token frames and Metal copies."""
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs import actor_ref as A
from tfs.actor_v2 import Layout
from test_actor_control import Net


@pytest.fixture(scope="module")
def reply(tmp_path_factory):
    path = tmp_path_factory.mktemp("actor_reply")
    cfg, layout = A.Config(actors=3, inbox=2), Layout(177147, 3, 2)
    pages = np.array([[0, 5], [5, 2]], np.int64)
    np.save(path / "pages.npy", pages)
    source = path / "source"
    source.mkdir()
    result = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/actor_reply_export.tern"),
                             str(source), "3", "2", str(layout.v0), str(path / "pages.npy"), "128"],
                            cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return cfg, layout, Net(source), source


def pending(cfg, kind, source=0, length=0, sender=0):
    state = A.transition(A.initial(cfg), [A.INIT, 0, 5, 9, 0], cfg)[:cfg.size]
    state = A.transition(state, [A.SPAWN, 0, 20, 2, 0], cfg)[:cfg.size]
    state = A.transition(state, [A.SPAWN, 0, 30, 3, 0], cfg)[:cfg.size]
    state[cfg.at(0, 10):cfg.at(0, 14)] = [kind, source, length, sender]
    return np.concatenate([state, np.zeros(7 * cfg.actors, np.int64)])


def materialize(row, arena, table, ns):
    """Generic memory semantics only; actor frame semantics asserted separately."""
    arena = arena.copy()
    for space, source, destination, length in row[ns + 5:].reshape(-1, 4):
        if length:
            payload = np.full(length, source) if space == 0 else [arena, table][space - 1][source:source + length].copy()
            arena[destination:destination + length] = payload
    start, length = int(row[ns + 4]), int(row[ns + 2])
    return arena, arena[start:start + length]


def cases(cfg, lay):
    L = lay.framing
    yield pending(cfg, 1, 2), [L.CHILD, lay.handle(2), L.END]
    yield pending(cfg, 2, 20, 3, 1), [L.MSG, lay.handle(1), L.SEP, 70000, L.SPAWN, 120000, L.END]
    state = pending(cfg, 3)
    state[cfg.at(2)] = A.CANCELLED
    yield state, [L.STATUS, lay.count(1), lay.count(0), lay.count(1), lay.count(0), L.END]
    yield pending(cfg, 4, 20, 3), [L.RET, 70000, L.SPAWN, 120000, L.END]
    yield pending(cfg, 4), [L.RET, L.END]
    yield pending(cfg, 5, 101), [L.ERR, *[lay.count(int(b)) for b in "01100101"], L.END]
    yield pending(cfg, 6, 0), [L.RET, lay.count(1), 11, 12, 13, 14, 15, L.END]
    yield pending(cfg, 6, 1), [L.RET, lay.count(0), 16, 17, L.END]


def initial_memory(cfg, lay):
    arena = np.full(cfg.actors * cfg.context, -1, np.int64)
    arena[20:23] = [70000, lay.framing.SPAWN, 120000]
    return arena, np.arange(11, 18, dtype=np.int64)


def test_frames_and_pending_ack_are_computed_by_weights(reply):
    cfg, lay, net, _ = reply
    arena, table = initial_memory(cfg, lay)
    ns = cfg.size + 7 * cfg.actors
    for state, expected in cases(cfg, lay):
        row = net(state, [])
        _, frame = materialize(row, arena, table, ns)
        assert frame.tolist() == expected
        assert row[ns:ns + 4].tolist() == [1, 0, len(expected), 0]
        appended = A.transition(state[:cfg.size], [A.APPEND, 0, 0, len(expected), 0], cfg)
        want = A.transition(appended[:cfg.size], [A.ACK, 0, 0, 0, 0], cfg)
        np.testing.assert_array_equal(row[:cfg.size], want[:cfg.size])
        np.testing.assert_array_equal(row[cfg.size:ns], state[cfg.size:])
        assert row[cfg.at(0, 10)] == 0
        assert row[cfg.at(0, 9)] == state[cfg.at(0, 9)]  # appended is not fed yet
        again = net(row[:ns], [])
        assert again[ns] == 0 and not again[ns + 5:].any()
        np.testing.assert_array_equal(again[:ns], row[:ns])


def test_reply_limits_fail_before_copy_and_cancel_descendants(reply):
    cfg, _, net, _ = reply
    ns = cfg.size + 7 * cfg.actors
    states = [pending(cfg, 2, 20, 125, 1), pending(cfg, 2, cfg.context * cfg.actors - 1, 3, 1),
              pending(cfg, 6, 2), pending(cfg, 1, 1)]
    states[-1][cfg.at(0, 3)] = cfg.context - 2
    for state in states:
        row = net(state, [])
        assert row[ns] == 0 and row[ns + 3] == 5
        assert row[5] == 3 and row[cfg.at(0)] == A.FAILED
        assert row[cfg.at(1)] == row[cfg.at(2)] == A.CANCELLED
        assert not row[ns + 5:].any()


def test_discovery_cursor_is_per_actor_and_bounded(reply):
    cfg, _, _, _ = reply
    from test_actor_control import export, step
    # Controller page count is a compiled constant in the composed v2 graph;
    # the core ABI exposes it explicitly for differential checking.
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as directory:
        net = export(Path(directory), cfg)
        state, _ = step(net, cfg, A.initial(cfg), A.INIT, actor=0, length=1)
        for page in [0, 1, 2, 0]:
            state, _ = step(net, cfg, state, A.DISCOVER, arg=3)
            assert state[cfg.at(0, 10):cfg.at(0, 12)].tolist() == [6, page]


def test_native_metal_reply_tokens_and_opaque_copy(reply, tmp_path, monkeypatch):
    from tern import target
    from tern.compiler import build
    from tfs.actor_artifact import normalize
    if sys.platform != "darwin" or not target.RUNS_COMPILED or os.environ.get("TERN_NO_GPU") == "1":
        pytest.skip("native Metal reply materialization")
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    cfg, lay, net, source = reply
    ns = cfg.size + 7 * cfg.actors
    normalize(source, tmp_path / "reply.npy")
    arena, table = initial_memory(cfg, lay)
    samples = list(cases(cfg, lay))
    states = np.asarray([s for s, _ in samples])
    np.save(tmp_path / "states.npy", states)
    np.save(tmp_path / "arena.npy", arena)
    np.save(tmp_path / "table.npy", table)
    binary = tmp_path / "reply_run"
    source = ROOT / "tests/actor_reply_run.tern"
    build(source.read_text(), binary, source)
    result = subprocess.run([str(binary), *[str(tmp_path / name) for name in
                            ["reply.npy", "states.npy", "arena.npy", "table.npy", "out.npy", "frames.npy"]], "128"],
                            cwd=ROOT, capture_output=True, text=True, timeout=90,
                            env={**os.environ, "TERN_DEVICE": "gpu", "TERN_GPU_LOG": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    np.testing.assert_array_equal(np.load(tmp_path / "out.npy"), [net(s, []) for s in states])
    frames = np.load(tmp_path / "frames.npy")
    for frame, (_, expected) in zip(frames, samples):
        assert frame[:len(expected)].tolist() == expected
        assert np.all(frame[len(expected):] == -1)
    assert "gpu" in result.stderr.lower() or "metal" in result.stderr.lower()
