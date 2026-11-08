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
    return WireGraph(path)


def reference(x):
    op, mode, ticket, token, role, grant, offered, force, component, copied = map(int, x)
    callop = {LO: 0, LO+1: 1, LO+2: 2, LO+106: 3}.get(token, -1)
    request = int(mode == 0 and role == 0 and callop >= 0)
    accept = bool(request and grant and offered >= 0)
    plain = role == 0 and mode == 0 and not LO <= token < LO+139
    field = role == 0 and mode in (1, 2)
    response = role == 1 and mode == 3
    consume = int(accept or plain or field or response)
    control = int(accept or plain or (field and (mode == 1 or token == LO+4)) or (response and not copied))
    actor = int(role == 0 and mode == 0 and not request)
    newop, newmode, newticket = (callop, 1, offered) if accept else (op, mode, ticket)
    if role == 0 and mode == 1 and op == 0 and token == LO+3:
        newmode = 2
    ending = field and token == LO+4
    if ending:
        newmode = 3
    missing = ending and not force
    finished = bool(missing or (response and not force))
    error = bool(missing or (response and not copied and token == LO+9))
    if finished:
        newop, newmode, newticket = -1, 0, -1
    owner = CAP if newmode else -1
    forcing = force and newmode == 3
    event = [CAP if accept else -1, callop if accept else -1, offered if accept else -1,
             CAP if finished else -1, (2 if error else 1) if finished else 0,
             (2 if missing else int(error)) if finished else 0,
             owner, newmode, newticket, CAP if forcing else -1, component if forcing else -1, int(newmode == 0)]
    return np.array([request, callop if request else -1, consume, control, actor,
                     newop, newmode, newticket, *event], np.int64)


def checked(net, state, token, role=0, grant=1, ticket=41, force=0, copied=0):
    x = [*state, token, role, grant, ticket, force, 2 if force else -1, copied]
    got = net.step(x)
    np.testing.assert_array_equal(got, reference(x))
    grants, tickets = [0]*5, [-1]*5
    grants[CAP], tickets[CAP] = grant, ticket
    validate_event(got[8:], 5, 4, role=role, grant=grants, tickets=tickets)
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
            assert row[2] == int(role == 0 and granted == 1)
            if role != 0 or granted == 0:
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
