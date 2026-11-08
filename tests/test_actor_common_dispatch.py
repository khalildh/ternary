"""Compiled common replay permissions and consumed-terminal ownership."""
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph


@pytest.fixture(scope='module')
def dispatch(tmp_path_factory):
    path = tmp_path_factory.mktemp('common_dispatch')
    source = path/'export.tern'
    source.write_text('import actor_common_dispatch as D\nD.export(D.build(8,18,16,4096,180000,[0,1]),args()[0])\n')
    result = subprocess.run([sys.executable, '-m', 'tern', str(source), str(path)], cwd=ROOT,
                            env={**os.environ, 'TERN_PATH': str(ROOT/'examples/wire'), 'TERN_NO_GPU': '1'},
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout+result.stderr
    return WireGraph(path)


def inputs(kind=1, cap=0, force=0, status=0, terminal_cap=None, terminal_ticket=9):
    plan = np.array([kind, 177147, 4, 12, 3, cap, 0, 9, 1, 1, 0, status if kind == 4 else 0], np.int64)
    event = np.array([-1, -1, -1, cap if terminal_cap is None else terminal_cap,
                      status, 0, -1, 0, -1, -1, -1, 1], np.int64)
    binding = np.array([1, 9, cap, 0, 1, 1], np.int64)
    return np.r_[plan, force, 177296, event, binding, terminal_ticket, 1, 1, 9]


def assert_no_replay(out):
    assert out[3] == 0
    assert np.all(out[12:30] == 0) and np.all(out[30:48] == -1)


def test_token_and_span_replay_offer_only_the_exact_capability_and_ticket(dispatch):
    for kind, cap in [(1, 0), (1, 1), (2, 0)]:
        out = dispatch.step(inputs(kind, cap))
        assert out[:4].tolist() == [kind, 177147, 5, 1]
        assert out[7:10].tolist() == [1, 0, 0]
        assert np.flatnonzero(out[12:30]).tolist() == [cap]
        assert out[30+cap] == 9 and np.count_nonzero(out[30:] != -1) == 1


def test_wait_clocks_only_the_actual_forced_token_as_role_one(dispatch):
    out = dispatch.step(inputs(3, cap=1, force=1))
    assert out[:4].tolist() == [1, 177296, 1, 1]
    assert out[7:10].tolist() == [5, 0, 0]  # forced output polls, never ACKs input conversion
    quiet = dispatch.step(inputs(3, cap=1))
    assert quiet[0] == 0 and quiet[9] == 0
    assert_no_replay(quiet)


@pytest.mark.parametrize('terminal_cap,terminal_ticket', [(1, 9), (0, 8), (-1, 9)])
def test_wrong_capability_or_old_ticket_cannot_complete_wait(dispatch, terminal_cap, terminal_ticket):
    out = dispatch.step(inputs(3, status=1, terminal_cap=terminal_cap, terminal_ticket=terminal_ticket))
    assert out[0] == 0 and out[8] == 0
    assert_no_replay(out)


def test_consumed_terminal_requires_no_remaining_force_and_exact_ticket(dispatch):
    for status in (1, 2, 3):
        done = dispatch.step(inputs(3, status=status))
        assert done[[0, 7, 8, 9]].tolist() == [4, 2, status, 0]
        assert_no_replay(done)
        pending = dispatch.step(inputs(3, force=1, status=status))
        assert pending[0] == 1 and pending[2] == 1 and pending[8] == 0
    complete = dispatch.step(inputs(4, status=1))
    assert complete[[0, 7, 8]].tolist() == [4, 5, 1]
    forged = inputs(4, status=1, terminal_ticket=8)
    rejected = dispatch.step(forged)
    assert rejected[0] == 5 and rejected[9] == 6
    assert_no_replay(rejected)


def test_early_native_error_drains_but_early_success_cannot_start_another_call(dispatch):
    for kind in (1, 2):
        error = dispatch.step(inputs(kind, status=2))
        assert error[[0, 7, 8]].tolist() == [4, 2, 2]
        assert_no_replay(error)
        premature = dispatch.step(inputs(kind, status=1))
        assert premature[0] == 5 and premature[9] == 10
        assert_no_replay(premature)


@pytest.mark.parametrize('cell,value', [(26, 0), (27, 10), (28, 1), (29, 1), (30, 2), (31, 2), (34, 0), (35, 10)])
def test_revoked_stale_epoch_or_different_replay_witness_cannot_clock(dispatch, cell, value):
    x = inputs()
    x[cell] = value
    out = dispatch.step(x)
    assert out[0] == 5 and out[9] == 3
    assert_no_replay(out)


def test_late_terminal_after_cancel_deadline_or_retirement_does_not_finish(dispatch):
    # Compiled actor/call lifecycle revokes the live grant; the old native event
    # remains perfectly formed and still must not publish a completion.
    x = inputs(3, status=1)
    x[26] = 0
    out = dispatch.step(x)
    assert out[0] == 5 and out[8] == 0
    assert_no_replay(out)
    unavailable = dispatch.step(inputs(cap=14))
    assert unavailable[0] == 5
    assert_no_replay(unavailable)


def test_opaque_fields_and_bad_spans_never_clock_native_history(dispatch):
    x = inputs(2)
    x[33] = 0
    out = dispatch.step(x)
    assert out[0] == 0 and out[9] == 0
    assert_no_replay(out)
    for off, size in [(-1, 1), (4096, 1), (0, 4097), (4090, 7)]:
        x = inputs(2)
        x[3:5] = off, size
        out = dispatch.step(x)
        assert out[0] == 5 and out[9] == 2
        assert_no_replay(out)
    empty = inputs(2)
    empty[3:5] = 4096, 0
    assert dispatch.step(empty)[0] == 2
