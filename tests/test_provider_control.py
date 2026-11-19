"""Actual compiled lifecycle; fixtures do not enable a serving capability."""
import os
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import normalize
from tfs.native_verify import Circuit
from tfs.skill_control import export_config

CPU_ENV = os.environ | {'TERN_NO_GPU':'1','TERN_DEVICE':'cpu'}


@pytest.fixture(scope='module')
def control(tmp_path_factory):
    root=tmp_path_factory.mktemp('provider_control')
    wire=root/'wire';wire.mkdir()
    cfg=dict(lo=100,size=20,capability_id=7,close=101,mode=1,
             opens=[(100,0)],operators=[],errors=[119,220])
    export_config(cfg,root/'config.npy')
    p=subprocess.run([sys.executable,'-m','tern',
        str(ROOT/'examples/wire/skill_provider_control_export.tern'),str(wire),
        str(root/'config.npy'),'333'],env=CPU_ENV,cwd=ROOT,capture_output=True,text=True,timeout=60)
    assert p.returncode==0,p.stdout+p.stderr
    artifact=normalize(wire,root/'control.npy')
    return Circuit(root/'control.npy',expected_sha256=artifact['sha256'])


def test_only_consumed_forced_compact_terminal_closes_successfully(control):
    # op, mode, ticket, token, role, grant, grantedticket, force, next, copy, abort
    def event(token,role=1,force=0,abort=0):
        return control.evaluate([[0,3,9,token,role,0,-1,force,444,0,abort]])[0]
    ok=event(333)
    assert ok[11:14].tolist()==[7,1,0]
    assert ok[14:17].tolist()==[-1,0,-1]
    for token in (221,222,101,444):
        failed=event(token)
        assert failed[11:14].tolist()==[7,2,108]
    assert event(333,role=0)[12]==0
    assert event(333,force=1)[12]==0
    assert event(333,abort=106)[11:14].tolist()==[7,2,106]
    assert event(220)[11:14].tolist()==[7,2,1]


def test_force_continuation_retains_original_web_ticket(control):
    for token in (221,222,333):
        y=control.evaluate([[0,3,9,token,1,0,-1,1,444,0,0]])[0]
        assert y[11:14].tolist()==[-1,0,0]
        assert y[14:19].tolist()==[7,3,9,7,444]
