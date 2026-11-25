import json
import pytest
from scripts.stage1_audit_workflow_splits import audit


def record(family='a',argument=7):
    return dict(family=family,native_program=[dict(capability=1,operation=0,request_tokens=[argument])])


def test_overlap_uses_requested_operations_not_family_or_result(tmp_path):
    left=tmp_path/'left.json';right=tmp_path/'right.json'
    left.write_text(json.dumps([record()]))
    row=record('other');row['native_program'][0]['forced_results']=[999]
    right.write_text(json.dumps([row,record(argument=8)]))
    got=audit([left,right],tmp_path/'audit.json')
    assert not got['all_complete_programs_disjoint']
    assert got['pairwise']==[dict(left=0,right=1,complete_program_overlap=1)]
    assert all(not x['compiled_verified'] for x in got['datasets'])
    assert [x['unique_programs'] for x in got['datasets']]==[1,2]
    with pytest.raises(ValueError,match='fresh'):audit([left],tmp_path/'audit.json')


def test_duplicate_programs_and_partial_proofs_fail_closed(tmp_path):
    source=tmp_path/'cases.json';source.write_text(json.dumps([record(),record('other')]))
    with pytest.raises(ValueError,match='duplicate complete'):audit([source],tmp_path/'audit.json')
    source.write_text(json.dumps([record()]))
    from tfs.native import file_sha256
    proof=tmp_path/'proof.json'
    proof.write_text(json.dumps(dict(cases_sha256=file_sha256(source),compiled_verified=False,cases=[])))
    with pytest.raises(ValueError,match='incomplete gold'):audit([source],tmp_path/'audit.json',[proof])
