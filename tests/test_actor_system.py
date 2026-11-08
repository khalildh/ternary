"""Model token framing and scheduling composed into one recurrent weight graph."""
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs import act
from tfs import actor_ref as A

from test_actor_control import Net


class Reference:
    def __init__(self, cfg, v0):
        self.cfg, self.lay = cfg, act.Layout(v0)
        self.state = A.initial(cfg)
        self.parsers = [act.Parser(self.lay) for _ in range(cfg.actors)]
        self.pstate = np.zeros((cfg.actors, 6), np.int64)

    def step(self, event):
        kind, actor, arg, length, tool = map(int, event)
        if kind != 16:
            row = A.transition(self.state, event, self.cfg)
        else:
            actor = int(self.state[1])
            pos = int(self.state[self.cfg.at(actor, 3)]) if actor >= 0 else 0
            q = int(self.state[6])
            before = self.state.copy()
            before[6] = -1
            row = A.transition(before, [A.TOKEN, actor, arg, length, tool], self.cfg)
            if row[self.cfg.size] == 0 and row[5] == 0:
                parser = self.parsers[actor]
                old = self.pstate[actor].copy()
                was_inside = parser.inside
                action = parser.feed(arg)
                ps = old.copy()
                if not was_inside and parser.inside:
                    ps[2] = pos + 1
                if was_inside and arg == self.lay.ARGS and parser.kind == "call" and len(parser.fields) == 2:
                    ps[4] = pos + 1
                if parser.kind is None:
                    ps[:] = 0
                else:
                    ps[0] = act.NAMES.index(parser.kind) + 1
                    ps[1] = len(parser.fields) - 1
                    ps[3] = len(parser.fields[0])
                    ps[5] = len(parser.fields[1]) if len(parser.fields) == 2 else 0
                self.pstate[actor] = ps
                ev, payload, plen = A.CONTINUE, actor * self.cfg.context + int(old[2]), int(old[3])
                if action is not None:
                    if action.kind in {"spawn", "recv", "wait", "answer"}:
                        ev = {"spawn": A.SPAWN, "recv": A.RECV, "wait": A.WAIT, "answer": A.ANSWER}[action.kind]
                    elif action.kind == "malformed":
                        ev = A.ERROR
                        payload = 100 + {"reserved": 1, "unexpected": 2, "nested": 3, "empty": 4, "field": 5}[action.error.split("_")[0]]
                    else:
                        ev, payload = A.ERROR, 8
                state = row[:self.cfg.size].copy()
                state[6] = q + 1
                row = A.transition(state, [ev, actor, payload, plen, 0], self.cfg)
        self.state = row[:self.cfg.size].copy()
        return np.concatenate([self.state, self.pstate.reshape(-1), row[self.cfg.size:]])


@pytest.fixture(scope="module")
def system(tmp_path_factory):
    directory = tmp_path_factory.mktemp("actor_system")
    cfg, v0 = A.Config(actors=3, inbox=2, quantum=1), 177147
    r = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/actor_system_export.tern"),
                        str(directory), str(cfg.actors), str(cfg.inbox), str(v0), str(cfg.quantum)], cwd=ROOT,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    return directory, cfg, v0, Net(directory)


def evaluate(system, events):
    _, cfg, v0, net = system
    reference = Reference(cfg, v0)
    state = np.zeros(cfg.size + 6 * cfg.actors, np.int64)
    rows = []
    for event in events:
        got = net(state, event)
        want = reference.step(event)
        np.testing.assert_array_equal(got, want, err_msg=str(event))
        state = got[:len(state)]
        rows.append(got)
    return np.array(rows)


def test_spawn_wait_and_answer_from_raw_model_tokens(system):
    _, cfg, v0, _ = system
    lay = act.Layout(v0)
    tokens = [lay.SPAWN, 70000, lay.END, lay.ANSWER, lay.WAIT, 120000, lay.END,
              lay.ANSWER, 170000, lay.END]
    events = [[A.INIT, 0, 0, 2, 0], *[[16, -1, t, 0, 0] for t in tokens]]
    rows = evaluate(system, events)
    assert rows[-1, 5] == 1 and rows[-1, 0] == 2
    assert rows[3, cfg.at(1, 4):cfg.at(1, 6)].tolist() == [4, 1]
    assert rows[5, cfg.at(0)] == A.WAITING
    assert rows[7, cfg.at(0, 10)] == 2
    assert rows[-1, 2] == len(tokens)


def test_bad_or_unimplemented_actions_fail_in_the_circuit(system):
    _, cfg, v0, _ = system
    lay = act.Layout(v0)
    tokens = [lay.RET, lay.CALL, 70000, lay.END, lay.TOOLS, lay.SPAWN, lay.END]
    events = [[A.INIT, 0, 0, 1, 0], *[[16, -1, t, 0, 0] for t in tokens]]
    rows = evaluate(system, events)
    assert rows[1, -6] == 101
    assert rows[4, -6] == 8
    assert rows[-1, -6] == 104
    assert rows[-1, 0] == 1 and rows[-1, 3] == 0  # no host tool fallback or extra actor


def test_native_metal_composed_actor_graph(system, tmp_path):
    from tern import target
    from tern.compiler import build
    from tfs.actor_artifact import normalize
    if sys.platform != "darwin" or not target.RUNS_COMPILED or os.environ.get("TERN_NO_GPU") == "1":
        pytest.skip("requires native Metal")
    source_dir, cfg, v0, _ = system
    lay = act.Layout(v0)
    tokens = [lay.SPAWN, 70000, lay.END, lay.ANSWER, lay.WAIT, 120000, lay.END,
              lay.ANSWER, 170000, lay.END]
    events = np.array([[A.INIT, 0, 0, 2, 0], *[[16, -1, t, 0, 0] for t in tokens]], np.int64)
    expected = evaluate(system, events)
    normalize(source_dir, tmp_path / "system.npy")
    np.save(tmp_path / "events.npy", events)
    exe = tmp_path / "actor_control_run"
    src = ROOT / "examples/actor_control_run.tern"
    build(src.read_text(), exe, src)
    result = subprocess.run([str(exe), str(tmp_path / "system.npy"), str(tmp_path / "events.npy"),
                             str(tmp_path / "out.npy"), str(cfg.size + cfg.actors * 6)], cwd=ROOT,
                            capture_output=True, text=True, timeout=90,
                            env={**os.environ, "TERN_DEVICE": "gpu", "TERN_GPU_LOG": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    np.testing.assert_array_equal(np.load(tmp_path / "out.npy"), expected)
    assert "gpu" in result.stderr.lower() or "metal" in result.stderr.lower()
