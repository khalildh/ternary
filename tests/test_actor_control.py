"""Actor control decisions encoded in exported trit weights, against a plain integer spec.

The evaluator below has no actor/scheduler logic: it evaluates only sparse sums
and ReGLUs. Real Metal parity is exercised by the shared GPU circuit runner.
"""
import subprocess
import sys
from dataclasses import astuple
from pathlib import Path

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs import actor_ref as A

EXPORTER = ROOT / "examples/wire/actor_control_export.tern"


class Net:
    def __init__(self, path):
        load = lambda name: np.load(path / (name + ".npy"))
        self.meta = load("meta")
        self.inputs, self.outputs = load("input_w"), load("output_w")
        self.cw, self.cv = load("const_w"), load("const_v")
        self.ow, self.od = load("op_w"), load("op_d")
        self.left, self.gate = load("op_l").reshape(-1, 3), load("op_g").reshape(-1, 3)
        assert np.all(np.isin(self.left[:, 2], [-1, 1]))
        assert np.all(np.isin(self.gate[:, 2], [-1, 1]))
        self.layers = []
        for depth in range(1, int(self.meta[4]) + 1):
            ops = np.flatnonzero(self.od == depth)
            lm = np.isin(self.left[:, 0], ops)
            gm = np.isin(self.gate[:, 0], ops)
            self.layers.append((ops, self.left[lm], self.gate[gm]))

    def __call__(self, state, event):
        vals = np.zeros(int(self.meta[1]), np.int64)
        vals[self.cw] = self.cv
        vals[self.inputs] = np.concatenate([state, event])
        for ops, lt, gt in self.layers:
            left = np.zeros(len(self.ow), np.int64)
            gate = np.zeros(len(self.ow), np.int64)
            np.add.at(left, lt[:, 0], lt[:, 2] * vals[lt[:, 1]])
            np.add.at(gate, gt[:, 0], gt[:, 2] * vals[gt[:, 1]])
            vals[self.ow[ops]] = left[ops] * np.maximum(gate[ops], 0)
        return vals[self.outputs]


def export(tmp_path, cfg):
    tmp_path.mkdir(exist_ok=True)
    result = subprocess.run([sys.executable, "-m", "tern", str(EXPORTER), str(tmp_path), *map(str, astuple(cfg))],
                            cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return Net(tmp_path)


@pytest.fixture(scope="module")
def controller(tmp_path_factory):
    cfg = A.Config(actors=4, inbox=2)
    return cfg, export(tmp_path_factory.mktemp("actors"), cfg)


def step(net, cfg, state, kind, actor=None, arg=0, length=0, tool=0):
    actor = int(state[1]) if actor is None else actor
    event = np.array([kind, actor, arg, length, tool], np.int64)
    got = net(state, event)
    want = A.transition(state, event, cfg)
    np.testing.assert_array_equal(got, want, err_msg=f"event {event}; differences {np.flatnonzero(got != want)}")
    return got[:cfg.size].copy(), got[cfg.size:]


def test_dependent_children_and_waiting_parent(controller):
    cfg, net = controller
    state, _ = step(net, cfg, A.initial(cfg), A.INIT, actor=0, arg=100, length=4)
    state, _ = step(net, cfg, state, A.SPAWN, arg=200, length=5)
    state, _ = step(net, cfg, state, A.WAIT)
    assert state[1] == 1 and state[cfg.at(0)] == A.WAITING
    state, _ = step(net, cfg, state, A.SPAWN, arg=300, length=6)
    state, _ = step(net, cfg, state, A.WAIT)
    assert state[1] == 2
    state, _ = step(net, cfg, state, A.ANSWER, arg=400, length=3)
    assert state[1] == 1
    assert state[cfg.at(1, 10):cfg.at(1, 14)].tolist() == [2, 400, 3, 2]
    state, _ = step(net, cfg, state, A.ACK)
    state, _ = step(net, cfg, state, A.ANSWER, arg=500, length=2)
    assert state[1] == 0
    assert state[cfg.at(0, 10):cfg.at(0, 14)].tolist() == [2, 500, 2, 1]
    state, dispatch = step(net, cfg, state, A.ANSWER, arg=600, length=2)
    assert state[5] == 1 and dispatch[1] == 3
    state2, _ = step(net, cfg, state, A.TOKEN, actor=0)
    np.testing.assert_array_equal(state2, state)


def test_tool_completion_while_no_actor_is_runnable(controller):
    cfg, net = controller
    state, _ = step(net, cfg, A.initial(cfg), A.INIT, actor=0, arg=1, length=1)
    state, dispatch = step(net, cfg, state, A.CALL, arg=10, length=3, tool=7)
    assert state[1] == -1 and state[5] == 0 and dispatch[1:].tolist() == [2, 0, 10, 3, 7]
    state, _ = step(net, cfg, state, A.RESULT, actor=0, arg=20, length=4)
    assert state[1] == 0 and state[cfg.at(0)] == A.READY
    assert state[cfg.at(0, 10):cfg.at(0, 13)].tolist() == [4, 20, 4]


def test_recursive_cancellation_and_terminal_fixed_point(controller):
    cfg, net = controller
    s, _ = step(net, cfg, A.initial(cfg), A.INIT, actor=0, length=1)
    s, _ = step(net, cfg, s, A.SPAWN, arg=10, length=1)
    s, _ = step(net, cfg, s, A.YIELD)
    s, _ = step(net, cfg, s, A.SPAWN, arg=20, length=1)
    s, _ = step(net, cfg, s, A.YIELD)
    s, _ = step(net, cfg, s, A.YIELD)
    assert s[1] == 0
    s, _ = step(net, cfg, s, A.CANCEL, arg=1)
    assert s[cfg.at(1)] == A.CANCELLED and s[cfg.at(2)] == A.CANCELLED
    s, _ = step(net, cfg, s, A.ANSWER, arg=30, length=1)
    for kind in range(12):
        again, _ = step(net, cfg, s, kind, actor=0)
        np.testing.assert_array_equal(again, s)


def test_randomized_event_traces(controller):
    cfg, net = controller
    rng = np.random.default_rng(813)
    s = A.initial(cfg)
    for _ in range(1500):
        if s[0] == 0 or s[5]:
            s, _ = step(net, cfg, A.initial(cfg), A.INIT, actor=0, arg=1, length=2)
        waiting = [j for j in range(int(s[0])) if s[cfg.at(j)] == A.TOOLWAIT]
        if waiting and (s[1] == -1 or rng.random() < .2):
            s, _ = step(net, cfg, s, A.RESULT, actor=int(rng.choice(waiting)), arg=77, length=4)
        else:
            kind = int(rng.choice([A.TOKEN, A.SPAWN, A.RECV, A.WAIT, A.ANSWER, A.CANCEL, A.CALL, A.FAIL, A.YIELD, A.ACK, 19]))
            s, _ = step(net, cfg, s, kind, arg=int(rng.integers(0, 10)), length=int(rng.integers(0, 5)), tool=3)


def test_bounds_and_no_hidden_scalar_scheduler(tmp_path):
    cfg = A.Config(actors=2, inbox=1, depth=1, context=6, work=4, calls=1, quantum=2, turns=20)
    net = export(tmp_path / "limited", cfg)
    s, _ = step(net, cfg, A.initial(cfg), A.INIT, actor=0, length=1)
    s, _ = step(net, cfg, s, A.SPAWN, arg=2, length=1)
    s, _ = step(net, cfg, s, A.YIELD)
    s, d = step(net, cfg, s, A.SPAWN, arg=3, length=1)
    assert d[0] == 2  # depth/actor budget refusal comes out of the circuit
    s, _ = step(net, cfg, s, A.CALL, arg=4, length=1, tool=2)
    s, _ = step(net, cfg, s, A.CALL, arg=5, length=1, tool=2)
    assert s[3] == 1
    # No Python Scheduler/Registry or tool implementation is instantiated above.
