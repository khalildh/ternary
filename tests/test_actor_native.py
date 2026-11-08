"""Complete native actor execution, with explicit teacher-vs-policy provenance."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs import actor_ref as A
from tfs.actor_native import build as build_actor
from tfs.actor_v2 import layout_of
from tfs.prepare_native import prepare
from tfs.native import export_toolset
from test_tfs_checkpoint import source


def prepare_fixture(source, path):
    step = path / "model" / "step_1"
    prepare(source, step, kinds=["calc"], actors=3, inbox=2, log=lambda _: None)
    actor = path / "actors"
    manifest = build_actor(step, actor)
    return step, actor, manifest


def test_compiled_artifact_identity_and_token_write_abi(source, tmp_path):
    step, actor, manifest = prepare_fixture(source, tmp_path)
    from test_actor_control import Net
    cfg = A.Config(actors=3, inbox=2)
    ns = cfg.size + 21
    assert manifest["actor_protocol_version"] == 2 and not manifest["trained"]
    assert manifest["backend"] == "native-tern-metal" and len(manifest["graphs"]) == 3
    assert np.load(actor / "native_config.npy").tolist() == [2, 3, 2, 1024, 0, ns, 128]
    system = Net(actor / "system_wire")
    state = system(np.zeros(ns, np.int64), [A.INIT, 0, 0, 3, 0])[:ns]
    row = system(state, [16, -1, 7, 0, 0])
    assert row[ns + 7:].tolist() == [0, 7, 4, 1]
    row = system(row[:ns], [A.FEED, 0, 0, 1, 0])
    assert row[ns + 10] == 0  # cache transport does not duplicate token storage
    bootstrap = Net(actor / "bootstrap_wire")
    plan = bootstrap(state, []).reshape(-1, 4)
    assert plan[:2].tolist() == [[0, 0, 0, 1], [3, 0, 1, 3]]
    assert not plan[2:, 3].any()
    from tfs.actor_native import verify
    assert verify(actor)["graphs"] == manifest["graphs"]
    operands = actor / "system_wire/const_v.npy"
    np.save(operands, np.load(operands) + 1)
    with pytest.raises(ValueError, match="wire operand hash differs"):
        verify(actor)


def test_native_multistep_actor_coordination_and_real_skill_sampling(source, tmp_path, monkeypatch):
    """Teacher chooses actor actions; forced arithmetic comes from GPU readout.

    Every task/reply token is replayed through the actual GPU model, while
    controller weights handle dependent children, wait/wake, mail, and completion.
    This validates execution; it does not claim the untrained policy chose actions.
    """
    from tern import target
    from tern.compiler import build
    from tfs import calc
    if sys.platform != "darwin" or not target.RUNS_COMPILED or os.environ.get("TERN_NO_GPU") == "1":
        pytest.skip("native Metal actor execution")
    step, actor, manifest = prepare_fixture(source, tmp_path)
    skills = tmp_path / "skills"
    export_toolset(step, skills, capacity=128)
    lay = layout_of(step)
    L, C = lay.framing, calc.Layout(12)
    # Initial actor-looking prompt text is opaque, as are calc marker tokens
    # placed inside a child task. Neither may issue an action or native call.
    np.save(tmp_path / "prompt.npy", np.array([L.SPAWN, C.CALC, C.EQ], np.int64))
    sequences = [(0, [L.SPAWN, C.CALC, C.EQ, L.END, L.WAIT]),
                 (1, [L.SPAWN, 3, L.END, L.WAIT]),
                 (2, [*C.call(12, "add", 34), -1, -1, -1, L.ANSWER, *C.number(46), L.END]),
                 (1, [L.ANSWER, *C.number(46), L.END]),
                 (0, [L.ANSWER, *C.number(46), L.END])]
    tape = np.array([(a, t) for a, ts in sequences for t in ts], np.int64)
    np.save(tmp_path / "tape.npy", tape)
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    program = ROOT / "examples/actor_native_run.tern"
    binary = tmp_path / "actor_native_run"
    build(program.read_text(), binary, program)
    result = subprocess.run([str(binary), str(step), str(actor), str(skills), str(tmp_path / "prompt.npy"),
                             str(tmp_path / "run"), str(len(tape)), str(tmp_path / "tape.npy")],
                            cwd=ROOT, capture_output=True, text=True, timeout=120,
                            env={**os.environ, "TERN_DEVICE": "gpu", "TERN_GPU_LOG": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    trace = np.load(tmp_path / "run_trace.npy")
    np.testing.assert_array_equal(trace[:, 0], tape[:, 0])
    expected = tape[:, 1].copy()
    expected[expected == -1] = [*C.number(46), C.DONE]
    np.testing.assert_array_equal(trace[:, 1], expected)
    np.testing.assert_array_equal(trace[:, 2], (tape[:, 1] == -1).astype(np.int64))
    assert not trace[:, 4].any()
    cfg = A.Config(actors=3, inbox=2)
    state, arena = np.load(tmp_path / "run_state.npy"), np.load(tmp_path / "run_arena.npy")
    assert state[0] == 3 and state[5] == 1
    assert [state[cfg.at(i)] for i in range(3)] == [A.DONE] * 3
    assert state[2] == len(tape)
    for i in range(3):
        ref, count = state[cfg.at(i, 6):cfg.at(i, 8)]
        assert arena[ref:ref + count].tolist() == C.number(46)
    # Runtime mail is in the model context and was not counted as model work.
    root = arena[:state[cfg.at(0, 3)]].tolist()
    assert [L.MSG, lay.handle(1), L.SEP, *C.number(46), L.END] == root[-10:-4]
    positions = np.load(tmp_path / "run_positions.npy")
    assert positions.tolist() == [state[cfg.at(i, 3)] for i in range(3)]
    assert "native GPU actors + compiled skills" in result.stdout
    assert "gpu" in result.stderr.lower() or "metal" in result.stderr.lower()
    from tfs.actor_capture import capture
    documents, identity = capture(actor, tmp_path / "run", tmp_path / "prompt.npy")
    assert len(documents) == 3 and identity["supervised_tokens"] == len(tape) - 3
    assert sum(sum(mask) for _, mask in documents) == len(tape) - 3
    root_ids, root_mask = documents[0]
    mail = root_ids.index(L.MSG)
    assert root_mask[mail:mail + 6] == [0] * 6
    child_ids, child_mask = documents[2]
    eq = child_ids.index(C.EQ)
    assert child_mask[eq + 1:eq + 4] == [0, 0, 0]
    assert child_mask[-4:] == [1, 1, 1, 1]
    assert identity["native_trace_sha256"] and identity["native_arena_sha256"]
    np.save(tmp_path / "run_arena.npy", arena + 1)
    with pytest.raises(ValueError, match="token arena differs"):
        capture(actor, tmp_path / "run", tmp_path / "prompt.npy")
    (tmp_path / "run_provenance.json").write_text(json.dumps({**manifest,
        "actor_action_source": "teacher execution tape", "forced_skill_tokens": "actual GPU grouped readout"}))
