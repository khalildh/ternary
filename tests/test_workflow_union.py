import json
from pathlib import Path
import pytest
from tfs.native import file_sha256
from tfs.workflow_union import build_union,package_pins


def source(tmp_path,name,arguments,lengths=(3,),split='train'):
    package=tmp_path/'package'
    for sub in ['session','calls','binding_v2']:
        p=package/sub;p.mkdir(parents=True,exist_ok=True);(p/'manifest.json').write_text('{}')
    d=tmp_path/name;d.mkdir()
    cases=[dict(id=str(a),family='example',prompt=[0,2,4,3],teacher=[a]*(n-1)+[4],teacher_mask=[1]*n,
                native_program=[dict(capability=1,operation=0,request_tokens=[a])]) for a,n in zip(arguments,lengths)]
    (d/'cases.json').write_text(json.dumps(cases))
    checkpoint=tmp_path/'checkpoint';checkpoint.mkdir(exist_ok=True)
    for name in ['tools.json','tokenizer.json']:(checkpoint/name).write_text('{}')
    meta=dict(split=split,cases=len(cases),cases_sha256=file_sha256(d/'cases.json'),checkpoint=str(checkpoint))
    (d/'manifest.json').write_text(json.dumps(meta))
    proof=dict(compiled_verified=True,cases_sha256=meta['cases_sha256'],source_total_cases=len(cases),
        source_manifest_sha256=file_sha256(d/'manifest.json'),model_selected=False,gpu_executed=False,
        cases=[dict(source_index=i,id=c['id'],passed=True,artifact_verified=True,call_ledger_verified=True,
                    calls=[dict(status=1)]) for i,c in enumerate(cases)],**package_pins(package))
    (d/'proof.json').write_text(json.dumps(proof))
    return dict(directory=str(d),proofs=[str(d/'proof.json')]),cases


def test_union_preserves_case_objects_and_source_indices_with_budget_stress(tmp_path):
    a,ac=source(tmp_path,'a',[10,11],(3,6));b,bc=source(tmp_path,'b',[12])
    out=tmp_path/'union';stress=tmp_path/'stress'
    result=build_union([a,b],out,split='train',package=tmp_path/'package',max_positions=10,event_budget=5,stress_out=stress)
    assert result['selected']['cases']==2 and result['excluded_cases']==1
    assert json.loads((out/'cases.json').read_text())==[ac[0],bc[0]]
    assert json.loads((stress/'cases.json').read_text())==[ac[1]]
    proof=json.loads((out/'proof.json').read_text())
    assert [r['source_index'] for r in proof['cases']]==[0,1]
    assert [r['origin']['source'] for r in proof['cases']]==[0,1]
    sp=json.loads((stress/'proof.json').read_text())
    assert sp['cases'][0]['source_index']==0 and sp['cases'][0]['origin']['source_index']==1
    for directory in [out,stress]:
        meta=json.loads((directory/'manifest.json').read_text())
        assert meta['cases_sha256']==file_sha256(directory/'cases.json')
        assert meta['origins_sha256']==file_sha256(directory/'origins.json')
        for pin in meta['sources']:
            assert pin['manifest_sha256']==file_sha256(Path(pin['directory'])/'manifest.json')
            assert pin['proofs'][0]['sha256']==file_sha256(pin['proofs'][0]['path'])


def test_union_rejects_duplicate_program_and_changed_proof_source(tmp_path):
    a,_=source(tmp_path,'a',[10]);b,_=source(tmp_path,'b',[10])
    with pytest.raises(ValueError,match='duplicate complete'):
        build_union([a,b],tmp_path/'u',split='train',package=tmp_path/'package')
    p=Path(a['directory'])/'manifest.json';p.write_text(p.read_text()+' ')
    with pytest.raises(ValueError,match='proof identity'):
        build_union([a],tmp_path/'u',split='train',package=tmp_path/'package')


def test_union_budget_is_strict_and_exclusions_cannot_disappear(tmp_path):
    a,_=source(tmp_path,'a',[10,11],(3,6))
    with pytest.raises(ValueError,match='explicit stress'):
        build_union([a],tmp_path/'u',split='train',package=tmp_path/'package',event_budget=5,max_positions=10)
    # prompt4 + budget5 equals9: conservative runtime guard requires strictly less.
    with pytest.raises(ValueError,match='no cases'):
        build_union([a],tmp_path/'u',split='train',package=tmp_path/'package',event_budget=5,max_positions=9)


def test_reference_checkpoint_paths_may_differ_only_with_identical_vocabulary(tmp_path):
    a,_=source(tmp_path,'a',[10]);b,_=source(tmp_path,'b',[11])
    other=tmp_path/'different_checkpoint';other.mkdir()
    for name in ['tools.json','tokenizer.json']:(other/name).write_text('{}')
    directory=Path(b['directory']);meta=json.loads((directory/'manifest.json').read_text())
    meta['checkpoint']=str(other);(directory/'manifest.json').write_text(json.dumps(meta))
    proof=json.loads((directory/'proof.json').read_text())
    proof['source_manifest_sha256']=file_sha256(directory/'manifest.json')
    (directory/'proof.json').write_text(json.dumps(proof))
    got=build_union([a,b],tmp_path/'u',split='train',package=tmp_path/'package')
    assert got['selected']['cases']==2
    (other/'tools.json').write_text('{"changed":1}')
    with pytest.raises(ValueError,match='vocabulary identity'):
        build_union([a,b],tmp_path/'u2',split='train',package=tmp_path/'package')
