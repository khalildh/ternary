"""Metadata/control fixtures only; no native compilation or model execution."""
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pytest

from crowd import agent_package as P
from tfs import native_training_archive as A
from tfs import native_training_launcher as L
from test_native_training_archive import rebind_case,archive  # noqa: F401
from test_agent_joint_contract import checkpoint  # noqa: F401
from test_agent_latent_state import state  # noqa: F401

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture
def launch_case(rebind_case,tmp_path):
    out=tmp_path/'archive'
    # Injected trusted observer is a metadata fixture, not actual local training
    # evidence. This covers the admitted class branch without running a model.
    m=archive(rebind_case,out,evidence_class='native-local-run-observed')
    binary=tmp_path/'not-executed';binary.write_bytes(b'fixture executable identity only')
    prefixes=tmp_path/'prefixes.npy';np.save(prefixes,np.array([[0,1,2,3]],np.int64))
    lengths=tmp_path/'lengths.npy';np.save(lengths,np.array([3],np.int64))
    options=dict(binary=binary,expected_binary_sha256=P.J.file_sha(binary),prefixes=prefixes,lengths=lengths,
        expected_input_pins=dict(prefixes=P.J.file_sha(prefixes),lengths=P.J.file_sha(lengths)),
        case=0,out=tmp_path/'answer.npy',budget=4)
    return out,m,options


def guard(tmp_path,args):
    program=tmp_path/'guard.tern'
    program.write_text('import native_training_marker as M\nM.require_binding(args())\nprint("binding gate passed")\n')
    return subprocess.run([sys.executable,'-m','tern',str(program),*map(str,args)],cwd=ROOT,capture_output=True,text=True,
        timeout=15,env={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu','TERN_PATH':str(ROOT/'examples')})


def test_verified_spec_has_explicit_mode_and_raw_manifest_pin(launch_case):
    out,m,options=launch_case
    spec=L.generation_spec(out,m['package_id'],**options)
    assert spec['command'][1]==str((out/'checkpoint').resolve())
    assert spec['command'][-2:]==[L.MODE,P.J.file_sha(out/A.MANIFEST)]
    assert spec['required_device']=='gpu' and not spec['quality_promotion']
    assert not options['out'].exists()


def test_new_native_guard_accepts_explicit_checked_manifest(launch_case,tmp_path):
    out,m,options=launch_case
    spec=L.generation_spec(out,m['package_id'],**options)
    result=guard(tmp_path,spec['command'][1:])
    assert result.returncode==0,result.stdout+result.stderr
    assert result.stdout.strip()=='binding gate passed'


@pytest.mark.parametrize('change',['legacy-auto','bad-mode','raw-pin','initial-bound','wrong-marker','grant-feature'])
def test_native_guard_rejects_silent_fallback_and_wrong_bindings(launch_case,tmp_path,change):
    out,m,options=launch_case
    args=L.generation_spec(out,m['package_id'],**options)['command'][1:]
    if change=='legacy-auto':args=args[:6]
    elif change=='bad-mode':args[-2]='wrong-mode'
    elif change=='raw-pin':args[-1]='f'*64
    elif change=='initial-bound':(out/'checkpoint/BOUND.sha256').write_text('f'*64+'\n')
    elif change=='wrong-marker':
        marker=dict(A.MARKER);marker['version']=True;A._write(out/'checkpoint/native_binding.json',marker)
    else:
        value=dict(m);value['serving_advertised']=True;A._write(out/A.MANIFEST,value)
        args[-1]=P.J.file_sha(out/A.MANIFEST)
    result=guard(tmp_path,args)
    assert result.returncode!=0


def test_legacy_six_arg_presence_gate_is_preserved(tmp_path):
    step=tmp_path/'initial';step.mkdir();(step/'BOUND.sha256').write_text('a'*64+'\n')
    result=guard(tmp_path,[step,'p','l','0','out','4'])
    assert result.returncode==0,result.stdout+result.stderr


@pytest.mark.parametrize('change',['binary-pin','input-pin','vocabulary','bos','length','case-bool','budget','partial-output'])
def test_launcher_preflight_rejects_changed_inputs_and_output_reuse(launch_case,change):
    out,m,original=launch_case;options=dict(original)
    if change=='binary-pin':options['expected_binary_sha256']='f'*64
    elif change=='input-pin':options['expected_input_pins']=dict(prefixes='f'*64,lengths=P.J.file_sha(options['lengths']))
    elif change in ('vocabulary','bos'):
        tokens=np.load(options['prefixes']);tokens[0,1 if change=='vocabulary' else 0]=99 if change=='vocabulary' else 1
        np.save(options['prefixes'],tokens)
        options['expected_input_pins']=dict(prefixes=P.J.file_sha(options['prefixes']),lengths=P.J.file_sha(options['lengths']))
    elif change=='length':
        np.save(options['lengths'],np.array([-1],np.int64))
        options['expected_input_pins']=dict(prefixes=P.J.file_sha(options['prefixes']),lengths=P.J.file_sha(options['lengths']))
    elif change=='case-bool':options['case']=False
    elif change=='budget':options['budget']=1025
    else:Path(str(options['out'])+'.partial.npy').write_bytes(b'preserve this prior run')
    with pytest.raises(ValueError):L.generation_spec(out,m['package_id'],**options)


def test_cpu_lease_blocks_native_process_before_wide_validation(monkeypatch):
    monkeypatch.setenv('TERN_NO_GPU','1')
    monkeypatch.setattr(L,'generation_spec',lambda *a,**k:pytest.fail('unexpected full package verification'))
    monkeypatch.setattr(L.subprocess,'run',lambda *a,**k:pytest.fail('unexpected native process'))
    with pytest.raises(ValueError,match='GPU execution disabled'):
        L.run_generation('unused','unused',opted_in=True)
