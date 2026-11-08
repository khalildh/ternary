"""Compiled FS starts/quotation, checked independently from the sparse operands."""
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph
from tfs.skill_abi import validate_event

LO, CAP = 177147, 3


@pytest.fixture(scope="module")
def frontend(tmp_path_factory):
    path = tmp_path_factory.mktemp("fs-control")
    result = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/skill_fs_control_export.tern"),
                             str(path), str(LO), str(CAP)], capture_output=True, text=True, cwd=ROOT, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    net = WireGraph(path)
    net.directory = path
    return net


def reference(x):
    op, mode, ticket, token, role, grant, offered, force, component, copied, abort_error = map(int, x)
    callop = {LO: 0, LO+1: 1, LO+2: 2, LO+106: 3}.get(token, -1)
    request = int(mode == 0 and role == 0 and callop >= 0)
    accept = bool(request and grant and offered >= 0)
    bound = bool(mode == 0 and role == 5 and callop >= 0 and grant and offered >= 0)
    starting = accept or bound
    plain = role == 0 and mode == 0 and not LO <= token < LO+139
    field = (role == 0 or (role == 5 and grant and ticket >= 0 and offered == ticket)) and mode in (1, 2)
    response = role == 1 and mode == 3
    consume = int(starting or plain or field or response)
    control = int(starting or plain or (field and (mode == 1 or token == LO+4)) or (response and not copied))
    actor = int(role == 0 and mode == 0 and not request)
    newop, newmode, newticket = (callop, 1, offered) if starting else (op, mode, ticket)
    if field and mode == 1 and op == 0 and token == LO+3:
        newmode = 2
    ending = field and token == LO+4
    if ending:
        newmode = 3
    missing = ending and not force
    abort = bool(abort_error and (mode != 0 or starting))
    finished = bool(abort or missing or (response and not force))
    error = bool(abort or missing or (response and not copied and token == LO+9))
    if finished:
        newop, newmode, newticket = -1, 0, -1
    owner = CAP if newmode else -1
    forcing = (force or (mode == 3 and not consume)) and newmode == 3
    event = [CAP if accept else -1, callop if accept else -1, offered if accept else -1,
             CAP if finished else -1, (2 if error else 1) if finished else 0,
             (abort_error if abort else 2 if missing else int(error)) if finished else 0,
             owner, newmode, newticket, CAP if forcing else -1, component if forcing else -1, int(newmode == 0)]
    return np.array([request, callop if request else -1, 0 if abort else consume, 0 if abort else control, actor,
                     newop, newmode, newticket, *event, CAP if (starting or field or response) else -1], np.int64)


def checked(net, state, token, role=0, grant=1, ticket=41, force=0, copied=0, abort=0):
    x = [*state, token, role, grant, ticket, force, 2, copied, abort]
    got = net.step(x)
    np.testing.assert_array_equal(got, reference(x))
    grants, tickets = [0]*5, [-1]*5
    grants[CAP], tickets[CAP] = grant, ticket
    validate_event(got[8:20], 5, 4, role=role, grant=grants, tickets=tickets)
    return got


def test_write_literal_markers_and_terminal(frontend):
    state = [-1, 0, -1]
    row = checked(frontend, state, LO)
    assert row[:4].tolist() == [1, 0, 1, 1]
    assert row[8:11].tolist() == [CAP, 0, 41]
    state = row[5:8]
    state = checked(frontend, state, 12)[5:8]
    state = checked(frontend, state, LO+3)[5:8]
    assert state.tolist() == [0, 2, 41]
    for literal in (178000, LO, LO+1, LO+3, LO+9, LO+106):
        row = checked(frontend, state, literal)
        assert row[:5].tolist() == [0, -1, 1, 0, 0]
        np.testing.assert_array_equal(row[5:8], state)
    state = checked(frontend, state, LO+4, force=1)[5:8]
    assert state[1] == 3
    row = checked(frontend, state, LO+10, role=1)
    assert row[11:14].tolist() == [CAP, 1, 0]
    assert row[5:8].tolist() == [-1, 0, -1]


def test_denied_start_and_opaque_roles_have_no_history_entry(frontend):
    for role in range(8):
        for granted in (0, 1):
            row = checked(frontend, [-1, 0, -1], LO, role=role, grant=granted)
            assert row[2] == int(role in (0,5) and granted == 1)
            if role not in (0,5) or granted == 0:
                assert row[5:8].tolist() == [-1, 0, -1]
                assert row[8] == -1
    for reserved in (LO+3, LO+4, LO+9, LO+10):
        row = checked(frontend, [-1, 0, -1], reserved)
        assert row[2:4].tolist() == [0, 0]


def test_copied_own_marker_does_not_become_response_control(frontend):
    state = [1, 3, 41]
    row = checked(frontend, state, LO+9, role=1, force=1, copied=1)
    assert row[2:4].tolist() == [1, 0]
    assert row[12] == 0  # no terminal for a copied ERR marker
    row = checked(frontend, state, LO+9, role=1)
    assert row[11:14].tolist() == [CAP, 2, 1]


def test_sparse_graph_random_differential(frontend):
    rng = np.random.default_rng(31)
    for _ in range(750):
        mode = int(rng.integers(4))
        state = [-1, 0, -1] if mode == 0 else [int(rng.integers(4)), mode, 41]
        token = int(rng.choice([12, LO, LO+1, LO+2, LO+3, LO+4, LO+9, LO+10, LO+106, LO+300]))
        checked(frontend, state, token, role=int(rng.integers(8)), grant=int(rng.integers(2)),
                ticket=int(rng.choice([-1, 41])), force=int(rng.integers(2)), copied=int(rng.integers(2)))


def test_opaque_insert_preserves_pending_force(frontend):
    for role in (0, 2, 3, 4, 5, 6, 7):
        row = checked(frontend, [1, 3, 41], 12, role=role, copied=1)
        assert row[2:5].tolist() == [0, 0, 0]
        assert row[5:8].tolist() == [1, 3, 41]
        assert row[17:20].tolist() == [CAP, 2, 0]
        assert row[20] == -1


def test_device_wiring_keeps_state_and_copy_permission_across_opaque_tokens(frontend, tmp_path, monkeypatch):
    from tfs.actor_artifact import normalize
    import os
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    path = tmp_path / "frontend.npy"
    normalize(frontend.directory, path)
    # Real GPU work is excluded from this test: Tern's interpreter executes the
    # exact kernels/circuit using its CPU GPU-kernel simulator.
    rows = np.array([
        [LO,0,1,0,0],[12,0,1,0,0],[LO+3,0,1,0,0],[LO+9,0,1,0,0],
        [LO+4,0,1,1,0],[LO+10,1,1,0,0],
        [LO+1,0,1,0,0],[12,0,1,0,0],[LO+4,0,1,1,0],
        [LO+6,1,1,1,1],[LO,3,1,0,0],[22,1,1,1,1],
        [LO+9,1,1,1,0],[LO+7,1,1,0,0],
    ],np.int64)
    np.save(tmp_path / "rows.npy", rows)
    state, copied, expected = [-1,0,-1], 0, []
    for token, role, grant, force, nextcopy in rows:
        out = reference([*state,token,role,grant,41,force,2,copied,0])
        if out[2]:
            copied = int(nextcopy)
        expected.append([*out,token,out[3],out[2],copied])
        state = out[5:8].tolist()
    result = subprocess.run([sys.executable,"-m","tern",str(ROOT / "tests/skill_fs_frontend_run.tern"),
                             str(path),str(tmp_path / "rows.npy"),str(tmp_path / "actual.npy")],
                            cwd=ROOT,capture_output=True,text=True,timeout=30,
                            env={**os.environ,"TERN_DEVICE":"cpu"})
    assert result.returncode == 0, result.stdout + result.stderr
    np.testing.assert_array_equal(np.load(tmp_path / "actual.npy"),expected)


def test_common_adapter_binds_original_ticket_without_second_charge(frontend):
    row = checked(frontend, [-1,0,-1], LO, role=5, ticket=51)
    assert row[0:2].tolist() == [0,-1]
    assert row[5:8].tolist() == [0,1,51]
    assert row[8:11].tolist() == [-1,-1,-1]
    assert checked(frontend,row[5:8],LO+3,role=5,ticket=51)[6] == 2


def test_codec_abort_clears_frontend_after_underlying_reset(frontend):
    for mode in (1,2,3):
        row=checked(frontend,[0,mode,41],12,abort=100)
        assert row[2:4].tolist()==[0,0]
        assert row[5:8].tolist()==[-1,0,-1]
        assert row[11:14].tolist()==[CAP,2,100]
        assert row[17:20].tolist()==[-1,-1,1]


def test_common_adapter_cannot_write_under_a_stale_ticket(frontend):
    for grant,ticket in ((0,41),(1,42),(1,-1)):
        row=checked(frontend,[0,2,41],12,role=5,grant=grant,ticket=ticket)
        assert row[2:5].tolist()==[0,0,0]
        assert row[5:8].tolist()==[0,2,41]


def test_model_origin_outer_opacity_freezes_private_state_and_oneshots(frontend,tmp_path,monkeypatch):
    from tfs.actor_artifact import normalize
    import os
    monkeypatch.setenv('TERN_PATH',str(ROOT/'examples'))
    normalize(frontend.directory,tmp_path/'front.npy')
    rows=np.array([[LO,0,1,0],[LO+4,0,0,1],[LO+3,0,1,0],[LO+4,0,0,1],
                   [LO,0,1,0],[LO+4,0,1,1],[LO+7,1,0,0],[LO+7,1,1,0],
                   [12,0,0,0],[LO,0,0,0]],np.int64)
    np.save(tmp_path/'rows.npy',rows)
    result=subprocess.run([sys.executable,'-m','tern',str(ROOT/'tests/skill_fs_outer.tern'),
                            str(tmp_path/'front.npy'),str(tmp_path/'rows.npy'),str(tmp_path/'actual.npy')],
                           cwd=ROOT,capture_output=True,text=True,timeout=30,
                           env={**os.environ,'TERN_DEVICE':'cpu'})
    assert result.returncode==0,result.stdout+result.stderr
    actual=np.load(tmp_path/'actual.npy')
    assert actual[:,1].tolist()==[1,1,2,2,2,3,3,0,0,1]
    for p in (1,3,6,8):
        np.testing.assert_array_equal(actual[p,:3],actual[p-1,:3])
        assert actual[p,3:6].tolist()==[-1,-1,-1]
        assert actual[p,15:17].tolist()==[0,0]
    # The legacy default method explicitly reenables a previously gated context.
    assert actual[-1,3:6].tolist()==[CAP,0,41]
    assert actual[-1,15:17].tolist()==[1,1]
