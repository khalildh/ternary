import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph
from tfs.skill_abi import EMPTY_EVENT,validate_event


@pytest.fixture(scope='module')
def commit(tmp_path_factory):
    path=tmp_path_factory.mktemp('route-commit')
    result=subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/skill_route_commit_export.tern'),str(path)],
                           cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
    return WireGraph(path)


def test_current_selected_event_is_the_only_budget_event(commit):
    event=[0,0,41,-1,0,0,0,1,41,-1,-1,0]
    row=commit.step([-1,0,-1,-1,-1,1,0,*event,0,-1])
    assert row[:5].tolist()==[0,1,41,-1,-1]
    np.testing.assert_array_equal(row[5:17],event)
    validate_event(row[5:17],18,23,role=0,grant=[1]+[0]*17,tickets=[41]+[-1]*17)
    # Old/private accepted event cannot be re-emitted for opaque replay.
    quiet=commit.step([0,1,41,-1,-1,0,-1,*event,0,-1])
    assert quiet[:5].tolist()==[0,1,41,-1,-1]
    assert quiet[5:11].tolist()==[-1,-1,-1,-1,0,0]
    assert quiet[11:17].tolist()==[0,1,41,-1,-1,0]


def test_actual_winner_is_bound_to_logical_owner_and_constraints_freeze(commit):
    event=[-1,-1,-1,-1,0,0,7,3,41,7,8,0]
    row=commit.step([7,3,41,7,8,1,7,*event,1,8])
    assert row[:5].tolist()==[7,3,41,7,8]
    # Physical DNS component can continue an already-owned web ticket; no charge.
    validate_event(row[5:17],18,23,role=1)
    frozen=commit.step([7,3,41,7,8,0,-1,*EMPTY_EVENT,0,-1])
    assert frozen[:5].tolist()==[7,3,41,7,8]
    assert frozen[14:17].tolist()==[7,8,0]
    assert frozen[-1]==0


def test_terminal_releases_owner_and_force_exactly_once(commit):
    terminal=[-1,-1,-1,0,2,106,-1,0,-1,-1,-1,1]
    row=commit.step([0,3,41,0,3,1,0,*terminal,0,-1])
    assert row[:5].tolist()==[-1,0,-1,-1,-1]
    np.testing.assert_array_equal(row[5:17],terminal)
    quiet=commit.step([*row[:5],1,-1,*terminal,0,-1])
    np.testing.assert_array_equal(quiet[5:17],EMPTY_EVENT)
