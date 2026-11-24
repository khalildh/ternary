"""Synthetic metadata reconstruction only; no full model files are present."""
import json
from pathlib import Path

import pytest

from crowd import agent_package as P
from tfs import native_continuation_chain as Chain
from tfs import native_continuation_observation as Prior
from tfs import native_training_archive as A
from test_native_continuation_observation import request as prior_request


def request(tmp_path,monkeypatch,fault=None):
    prior_path,prior_pin=prior_request(tmp_path/'prior',monkeypatch)
    old=json.loads(prior_path.read_text())
    fixture=json.loads((Path(__file__).parent/'fixtures/native_continuation_phase3_metadata.json').read_text())
    values=fixture['receipts'];root=tmp_path/'source'
    for name,hex_data in fixture['source_metadata_hex'].items():
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(bytes.fromhex(hex_data))
    q=dict(format=Chain.REQUEST,prior_request=dict(path=str(prior_path),sha256=prior_pin),
        source_snapshot=str(root),immediate_source_inventory_sha256=fixture['source_inventory_sha256'],inputs={})
    values['config']['prior_execution_sha256']=old['inputs']['phase2_execution']['sha256']
    if fault=='collapsed-count':values['config']['additional_updates']=1024
    elif fault=='wrong-prior':values['config']['prior_execution_sha256']='f'*64
    elif fault=='new-rng':values['config']['new_objective_session']=True
    elif fault=='changed-numeric':
        values['config']['command']=[v.replace('lr=67109','lr=268435') for v in values['config']['command']]
        values['execution']['command']=values['config']['command']
    elif fault=='stale-source':q['immediate_source_inventory_sha256']='aeddd4911900caea0c4fc738c6d90847cf7ebdb9fa898d74f7c6e1c05d91d0e8'
    elif fault=='source-bytes':(root/'resume_00512/state.npy').write_bytes(b'changed')
    elif fault=='promoted':values['execution']['quality_promoted']=True
    elif fault=='failed-run':values['execution']['returncode']=1
    def write(name):
        p=tmp_path/(name+'.json');p.write_text(json.dumps(values[name],sort_keys=True)+'\n')
        q['inputs'][name]=dict(path=str(p),sha256=P.J.file_sha(p))
    write('execution');values['completion']['native_execution_sha256']=q['inputs']['execution']['sha256']
    for name in ('config','completion','source_state'):write(name)
    out=tmp_path/'request.json';A._write(out,q);return out,P.J.file_sha(out),prior_path,prior_pin


@pytest.mark.parametrize('selected',(None,640,768,896,1024))
def test_three_invocations_keep_their_actual_sources_and_distinct_count_scopes(tmp_path,monkeypatch,selected):
    path,pin,prior_path,prior_pin=request(tmp_path,monkeypatch)
    r=Chain.stage(path,pin,selected_step=selected)
    assert r['qualification']=='unqualified-metadata-staging' and len(r['invocations'])==3
    assert r['invocations'][0]['updates']==128 and not r['invocations'][0]['old_data_rng_resumed']
    assert r['invocations'][1]['additional_updates']==384 and r['invocations'][2]['additional_updates']==512
    assert r['native_run_completed_updates']==1024 and r['selected_local_updates']==(None if selected is None else selected-512)
    assert len({i['source_parent']['sha256'] for i in r['invocations']})==3
    assert r['source_embedding_u_steps']==314245 and r['source_rule_counters']['E']==[0,0]
    assert not r['full_source_bytes_verified'] and not r['candidate_bytes_verified']
    assert not r['current_archive_written'] and not r['quality_promotion']
    with pytest.raises(ValueError,match='observation fields'):A._observation(r,{},'native-local-run-observed')
    # Extending the chain must not change the old checker/artifact's scope.
    old=Prior.stage(prior_path,prior_pin)
    assert len(old['invocations'])==2 and old['native_run_completed_updates']==512 and old['selected_step'] is None


@pytest.mark.parametrize('fault',('collapsed-count','wrong-prior','new-rng','changed-numeric',
    'stale-source','source-bytes','promoted','failed-run'))
def test_rehashed_third_receipts_cannot_collapse_or_relabel_the_continuation(tmp_path,monkeypatch,fault):
    path,pin,_,_=request(tmp_path,monkeypatch,fault)
    with pytest.raises((ValueError,FileNotFoundError)):Chain.stage(path,pin)


@pytest.mark.parametrize('selected',(True,512,1152))
def test_third_checker_requires_explicit_supported_selection(tmp_path,monkeypatch,selected):
    path,pin,_,_=request(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='selection must'):Chain.stage(path,pin,selected_step=selected)
