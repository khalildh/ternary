"""Small metadata fixtures; no native training, checkpoint scan or GPU execution."""
import copy
import json
from pathlib import Path

import pytest

from crowd import agent_package as P
from tfs import native_continuation_observation as O
from tfs import native_training_archive as A


def request(tmp_path,monkeypatch,fault=None):
    fixture=json.loads((Path(__file__).parent/'fixtures/native_continuation_v3_metadata.json').read_text())
    q=copy.deepcopy(fixture['request']);values=fixture['receipts'];snapshot=tmp_path/'source'
    for name,hex_value in fixture['source_metadata_hex'].items():
        p=snapshot/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(bytes.fromhex(hex_value))
    q['source_snapshot']=str(snapshot)
    if fault=='mixture':values['plan']['sources']['general_replay']['share']=49
    elif fault=='numeric-plan':values['plan']['numeric']['egamma']='0.0005'
    elif fault=='numeric-command':
        values['phase2_config']['command']=[s.replace('lr=67109','lr=268435') for s in values['phase2_config']['command']]
        values['phase2_execution']['command']=values['phase2_config']['command']
    elif fault=='lost-rng':values['ancestor_witness']['data_rng_resume_verified']=True
    elif fault=='source-step':values['phase2_config']['source_step']=32
    elif fault=='count-scope':values['phase2_execution']['additional_tokens']=1048576
    elif fault=='source-pin':q['immediate_source_inventory_sha256']='f'*64
    elif fault=='metadata-bytes':(snapshot/'resume_00128/state.npy').write_bytes(b'changed')
    elif fault=='promotion':values['phase2_execution']['quality_promoted']=True
    elif fault=='failed-run':values['phase2_execution']['returncode']=1
    def write(name):
        # Native raw receipts retain finite floating timings/CE values. They
        # are independently byte-pinned, not contract-canonical JSON objects.
        p=tmp_path/(name+'.json');p.write_text(json.dumps(values[name],sort_keys=True)+'\n')
        q['inputs'][name]=dict(path=str(p),sha256=P.J.file_sha(p))
    write('plan');values['phase1_config']['plan_sha256']=q['inputs']['plan']['sha256']
    write('phase1_execution');values['phase2_config']['prior_execution_sha256']=q['inputs']['phase1_execution']['sha256']
    write('phase2_execution');values['completion']['native_execution_sha256']=q['inputs']['phase2_execution']['sha256']
    for n in O.INPUTS-{'plan','phase1_execution','phase2_execution'}:write(n)
    p=tmp_path/'request.json';A._write(p,q)
    monkeypatch.setattr(P,'_files',lambda *a,**kw:pytest.fail('staging cannot scan actual model files'))
    return p,P.J.file_sha(p)


@pytest.mark.parametrize('selected',(None,256,384,512))
def test_two_actual_invocation_scopes_are_preserved_without_admitting_a_model(tmp_path,monkeypatch,selected):
    p,pin=request(tmp_path,monkeypatch);r=O.stage(p,pin,selected_step=selected)
    assert r['qualification']=='unqualified-metadata-staging'
    assert r['invocations'][0]['updates']==128 and not r['invocations'][0]['old_data_rng_resumed']
    assert r['invocations'][1]['additional_updates']==384 and r['native_run_completed_updates']==512
    assert r['selected_step']==selected and r['selected_local_updates']==(None if selected is None else selected-128)
    assert r['source_embedding_u_steps']==313861 and r['source_rule_counters']['E']==[0,0]
    assert not r['full_source_bytes_verified'] and not r['candidate_bytes_verified'] and not r['current_archive_written']
    assert not r['candidate_selected_by_this_code'] and not r['quality_promotion']
    with pytest.raises(ValueError,match='observation fields'):A._observation(r,{},'native-local-run-observed')


@pytest.mark.parametrize('fault',('mixture','numeric-plan','numeric-command','lost-rng','source-step',
    'count-scope','source-pin','metadata-bytes','promotion','failed-run'))
def test_rehashed_receipt_mutations_cannot_change_the_declared_continuation(tmp_path,monkeypatch,fault):
    p,pin=request(tmp_path,monkeypatch,fault)
    with pytest.raises((ValueError,FileNotFoundError)):O.stage(p,pin)


@pytest.mark.parametrize('selected',(True,128,1024))
def test_staging_does_not_silently_pick_an_unsupported_candidate(tmp_path,monkeypatch,selected):
    p,pin=request(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='selection must'):O.stage(p,pin,selected_step=selected)
