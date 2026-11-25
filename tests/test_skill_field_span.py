import subprocess
import sys

import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph

LO=177147


@pytest.fixture(scope='module')
def selector(tmp_path_factory):
    path=tmp_path_factory.mktemp('field-span')
    result=subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/skill_field_span_export.tern'),str(path),str(LO),'64'],
                           cwd=ROOT,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr
    return WireGraph(path)


def step(graph,*,op=0,mode=1,token=42,role=0,offset=100,length=8,valid=1,left=1024,used=0,payload=512,enabled=1,permission=1,error=0,post=0,prior=0):
    return graph.step([op,mode,token,role,offset,length,valid,left,used,payload,enabled,permission,error,post,prior]).tolist()


def test_direct_common_aliases_and_marker_text_are_byte_spans(selector):
    for role in (0,5):
        assert step(selector,role=role,length=16,used=48)==[16,1,100,0,0,64,0]
        assert step(selector,role=role,length=64)==[64,1,100,0,0,64,0]
        assert step(selector,role=role,mode=2,token=LO,length=12)==[12,1,100,0,0,12,0]
        assert step(selector,role=role,mode=2,token=LO+3,length=11)==[11,1,100,0,0,11,0]
        # Raw END is a delimiter. Its textual spelling travels through ordinary
        # token pieces and expands to byte IDs; no escape/alias is implicit here.
        assert step(selector,role=role,mode=2,token=LO+4)==[1,0,0,1,0,0,1]
        assert step(selector,role=role,token=LO+3)==[1,0,0,1,0,0,1]
    assert step(selector,role=1,mode=3,permission=0)==[1,0,0,0,0,0,0]


def test_bounds_fail_before_any_field_bytes_and_reserve_internal_reset(selector):
    for kwargs,error in ((dict(length=65),101),(dict(length=1,used=64),101),
                         (dict(valid=0),102),(dict(length=0),102),(dict(offset=-1),102),
                         (dict(left=10,length=8),106),(dict(error=100),100)):
        row=step(selector,**kwargs)
        assert row==[3,2,0,1,error,0,0]
    assert step(selector,left=11,length=8)==[8,1,100,0,0,8,0]
    assert step(selector,left=2,length=1)==[0,1,0,0,106,0,0]
    assert step(selector,mode=0,left=3)==[0,0,0,1,106,0,0]
    assert step(selector,mode=2,length=33,used=480,payload=512)[4]==101


def test_opaque_replay_and_disabled_starts_freeze_byte_state(selector):
    for mode in (0,1,2,3):
        row=step(selector,mode=mode,enabled=0,left=0,used=17,error=100)
        assert row[0]==0 and row[4]==0 and row[5]==17


def test_post_piece_stage_only_resets_new_utf8_error_and_preserves_prior_status(selector):
    assert step(selector,post=1,error=0)[0]==0
    row=step(selector,post=1,error=100)
    assert row[:5]==[3,2,0,1,100]
    row=step(selector,post=1,error=0,prior=101,used=0)
    assert row[0]==0 and row[4]==101
