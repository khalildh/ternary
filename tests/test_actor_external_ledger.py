"""Pending-transaction semantics executed by the exported trit graph, not Python."""
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph
from tfs.actor_external import INTENT as I, RESULT as R
from test_actor_external import records

N = 7 + 4 * 58

@pytest.fixture(scope="module")
def graph(tmp_path_factory):
    path = tmp_path_factory.mktemp("external_ledger")
    proc = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/actor_external_ledger_export.tern"), str(path)],
                          cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return WireGraph(path)


class Replay:
    def __init__(self, graph):
        self.graph, self.state = graph, np.zeros(N, np.int64)
        self.intent, self.result = records()
        self.step(0)

    def step(self, event, *, tick=100, authorized=1, intent_ok=1, result_ok=1, actor=2, epoch=1, ack=0):
        out = self.graph.step(np.r_[self.state, event, self.intent, self.result, tick,
                                   authorized, intent_ok, result_ok, actor, epoch, ack])
        self.state = out[:N].copy()
        return dict(intent=out[N:N+32], accepted=out[N+32], ready=out[N+33:N+41],
                    cancel=out[N+41:N+45], error=out[-2], slot=out[-1])

    def issue(self, **kwargs):
        out = self.step(1, **kwargs)
        if out["intent"][1]:
            self.result[R["request_id"]] = out["intent"][I["request_id"]]
        return out


def test_device_selected_slot_ids_exact_reply_and_ack(graph):
    r = Replay(graph)
    issued = r.issue()
    assert issued["slot"] == 0 and issued["intent"][2] == 1 and issued["error"] == 0
    reply = r.step(2)
    assert reply["accepted"] == 1 and reply["ready"].tolist() == [0,0,1,0,0,0,0,0]
    assert r.state[7] == 2
    duplicate = r.step(2)
    assert duplicate["accepted"] == 0 and duplicate["error"] == 5
    r.step(5, ack=1, epoch=2)
    assert r.state[7] == 2  # stale actor epoch cannot consume another result
    r.step(5, ack=1)
    assert np.count_nonzero(r.state[7:65]) == 0
    assert r.issue()["intent"][2] == 2  # never recycle IDs when slots are reused


@pytest.mark.parametrize("field", ["request_id", "actor_id", "actor_epoch", "ticket", "peer_descriptor", "source_owner",
    "run_nonce0", "run_nonce1", "run_nonce2", "run_nonce3", "wire_protocol_id", "wire_protocol_version", "payload_codec_id", "payload_space"])
def test_forged_or_stale_identity_never_wakes(graph, field):
    r = Replay(graph); r.issue()
    r.result[R[field]] += 1
    out = r.step(2)
    assert out["accepted"] == 0 and not out["ready"].any() and r.state[7] == 1


@pytest.mark.parametrize("change", ["too_long", "byte_budget", "before_issue", "future_deadline", "failed_ingress"])
def test_result_bounds_and_physical_verdict_are_not_bypassed(graph, change):
    r = Replay(graph)
    if change == "byte_budget":
        r.intent[I["transport_byte_budget"]] = 20
    r.issue()
    if change == "too_long": r.result[R["payload_byte_length"]] = 65
    if change == "before_issue": r.result[R["received_tick"]] = 99
    if change == "future_deadline": r.result[R["received_tick"]] = 501
    out = r.step(2, result_ok=int(change != "failed_ingress"))
    assert out["accepted"] == 0 and not out["ready"].any()


def test_cancel_is_device_request_cancel_not_reply_or_actor_wake(graph):
    r = Replay(graph); r.issue()
    out = r.step(4)
    assert out["cancel"].tolist() == [1,0,0,0] and not out["ready"].any()
    assert r.state[7] == 3
    assert not r.step(4)["cancel"].any()  # cancellation emission once
    assert r.step(2)["accepted"] == 0
    r.step(5, ack=1)
    assert r.state[7] == 0


def test_deadline_produces_correlated_timeout_once_and_rejects_late_reply(graph):
    r = Replay(graph); r.issue()
    assert not r.step(3, tick=500)["ready"].any()  # inclusive deadline
    out = r.step(3, tick=501)
    assert out["ready"][2] == 1
    stored = r.state[7+34:7+58]
    assert stored[R["transport_status"]] == 3 and stored[R["request_id"]] == 1
    assert stored[R["payload_byte_length"]] == 0 and stored[R["ticket"]] == 7
    assert not r.step(3, tick=502)["ready"].any()
    assert r.step(2, tick=502)["accepted"] == 0


def test_capacity_authorization_nonce_monotonic_clock_and_request_budget(graph):
    r = Replay(graph)
    assert r.issue(authorized=0)["error"] == 2 and r.state[1] == 1
    assert r.issue(intent_ok=0)["error"] == 2
    r.intent[I["run_nonce0"]] -= 1
    assert r.issue()["error"] == 2
    r.intent[I["run_nonce0"]] += 1
    for slot in range(4): assert r.issue()["slot"] == slot
    assert r.issue()["error"] == 3
    before = r.state.copy()
    assert r.step(4, tick=99)["error"] == 1
    np.testing.assert_array_equal(r.state, before)
    r.step(4); r.step(5, ack=1)
    r.state[1] = 1048577
    assert r.issue()["error"] == 4


def test_send_only_result_does_not_request_actor_wake(graph):
    r = Replay(graph); r.intent[I["wait_mode"]] = 0; r.issue()
    out = r.step(2)
    assert out["accepted"] == 1 and not out["ready"].any()


def test_out_of_order_actors_and_cancel_after_completion(graph):
    r = Replay(graph)
    first = r.issue()["intent"].copy()
    r.intent[I["actor_id"]] = 3
    r.intent[I["ticket"]] = 8
    second = r.issue()["intent"].copy()
    r.result[R["actor_id"]] = 3; r.result[R["ticket"]] = 8
    assert r.step(2)["ready"].tolist() == [0,0,0,1,0,0,0,0]
    r.step(4, actor=3)
    assert r.state[7+58] == 3  # finished result also invalidated on cancellation
    r.result[R["request_id"]] = first[2]
    r.result[R["actor_id"]] = 2; r.result[R["ticket"]] = 7
    assert r.step(2)["ready"][2] == 1
    assert first[2] != second[2]


def test_native_device_binding_with_physical_ingress_cpu_simulator(tmp_path, graph, monkeypatch):
    import os
    from tfs.actor_artifact import normalize
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    for name in ("actor_external_validate", "actor_external_ledger"):
        source = tmp_path / name
        source.mkdir()
        proc = subprocess.run([sys.executable, "-m", "tern", str(ROOT / f"examples/wire/{name}_export.tern"), str(source)],
                              cwd=ROOT, capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        normalize(source, tmp_path / (name + ".npy"))
    r = Replay(graph)
    intent, result = records(); result[R["request_id"]] = 1
    frame = np.r_[intent, result, 100, np.full(8, 4096)]
    frames = np.tile(frame, (5, 1))
    # Init -> issue -> forged result -> exact result -> acknowledge projection.
    frames[2, 32+R["ticket"]] = 99
    controls = np.array([[0,1,2,1,0],[1,1,2,1,0],[2,1,2,1,0],[2,1,2,1,0],[5,1,2,1,1]], np.int64)
    np.save(tmp_path / "frames.npy", frames); np.save(tmp_path / "controls.npy", controls)
    out = tmp_path / "trace.npy"
    proc = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "tests/actor_pending_probe.tern"),
        str(tmp_path / "actor_external_validate.npy"), str(tmp_path / "actor_external_ledger.npy"),
        str(tmp_path / "frames.npy"), str(tmp_path / "controls.npy"), str(out)], cwd=ROOT,
        env={**os.environ,"TERN_DEVICE":"cpu","TERN_NO_GPU":"1"}, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    trace = np.load(out)
    assert trace[1,N+1] == 1 and trace[1,N+2] == 1
    assert trace[2,N+32] == 0 and not trace[2,N+33:N+41].any()
    assert trace[3,N+32] == 1 and trace[3,N+35] == 1
    assert np.count_nonzero(trace[4,7:65]) == 0
