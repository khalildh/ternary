"""Complete-source partition fixtures, never eligible producer admission."""
import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_ordinary_k0_producer import fixture,run,save_plan
from tfs import ordinary_k0 as R
from tfs.ordinary_k0_complete import audit_collection,layout


def stage_fixture(tmp_path):
    sources={};full_stages={}
    for name,recipe in [('skill','native-skill-v1'),('language','assistant-replay-v1')]:
        base=tmp_path/name;base.mkdir()
        stage,plan,ids=fixture(base,recipe)
        if name=='language':
            ids=np.array([2,*([50]*12),4,3,*([80]*600),4,0],'<u4')
            mask=np.array([0]*15+[1]*601+[0],np.uint8)
            ids.tofile(plan['source']['tokens_path']);mask.tofile(plan['source']['mask_path'])
            plan['documents'][0]['length']=len(ids)
            plan['documents'][0]['document_sha256']=R.document_sha256(ids)
            save_plan(stage,plan)
        sources[name]=plan;full_stages[name]=stage
    root=tmp_path/'collection';root.mkdir();out=tmp_path/'output';out.mkdir()
    entries=[]
    for item in layout(sources,cells=512,reserve=16):
        dest=root/(item['id']+'.stage');dest.mkdir()
        (dest/'excluded.txt').write_text('')
        save_plan(dest,item['plan'])
        process=run(dest,out/item['id'])
        assert process.returncode==0,process.stdout+process.stderr
        entries.append(dict(id=item['id'],source_id=item['source_id'],stage=dest.name,path=item['id'],plan_sha256=R.sha(dest/'plan.json')))
    spec=dict(version=1,kind='complete-ordinary-k0-source-collection',window_grid='stride-N-plus-distinct-end-v1',
              sources={name:dict(stage=str(stage),plan_sha256=R.sha(stage/'plan.json')) for name,stage in full_stages.items()},
              shards=entries,reserved_actor_buckets=16,cell_budget=512,fixed_capture_profile=sources['skill']['profile'],
              learner_inventory='synthetic fixture only')
    (root/'collection.json').write_text(json.dumps(spec)+'\n')
    return root,out,spec,sources


def fixture_parent(plan):
    # Synthetic inventory authentication only; production uses sealed50fc/6f02.
    return dict(manifest_sha256=R.sha(plan['source']['manifest_path']),
                tokens_sha256=R.sha(plan['source']['tokens_path']),mask_sha256=R.sha(plan['source']['mask_path']),
                original_train_document_count=len(plan['documents']),
                document_annotations=[dict(document_sha256=d['document_sha256'],family='fixture',token_offset=d['token_offset']) for d in plan['documents']])


def test_complete_exact_native_and_endaligned_language_preserve_every_policy_target(tmp_path):
    root,out,spec,sources=stage_fixture(tmp_path)
    receipt=audit_collection(root,out,expected_collection_sha256=R.sha(root/'collection.json'),parent_validator=fixture_parent)
    assert receipt['trusted_admission'] is False and receipt['source_documents']==2
    assert receipt['families']['skill:fixture']['unique_policy_targets_covered']==18
    assert receipt['families']['language:fixture']['unique_policy_targets_covered']==601
    assert all(row['uncovered_policy_targets']==0 for row in receipt['families'].values())
    assert receipt['families']['language:fixture']['duplicated_policy_targets']>0
    native=next(b for b in receipt['buckets'] if b['class']=='skill_sft')
    assert native['N']==sources['skill']['documents'][0]['length']-1
    assert np.load(out/native['path']/'targets.npy')[0,0,-1]==4  # Closing answer is retained.
    assert len(receipt['buckets'])==5  # One exact native + split N256/N512 language.
    # A different self-supplied collection pin cannot hide an omitted shard.
    spec['shards'].pop()
    (root/'collection.json').write_text(json.dumps(spec)+'\n')
    with pytest.raises(ValueError,match='omitted or invented'):
        audit_collection(root,out,expected_collection_sha256=R.sha(root/'collection.json'),parent_validator=fixture_parent)


def test_allmasked_private_shard_emits_no_fake_ordinary_bucket(tmp_path):
    stage,plan,ids=fixture(tmp_path)
    body=np.load(plan['source']['body_path']);mask=np.fromfile(plan['source']['mask_path'],np.uint8)
    body[3:11,1]=1;body[3:11,3]=0;mask[9:17]=0
    np.save(plan['source']['body_path'],body);mask.tofile(plan['source']['mask_path'])
    plan.update(version=2,kind='ordinary-k0-complete-source-shard',window_recipe='grid-and-end-v1')
    plan['documents'][0].update(first_window=1,window_count=1)
    save_plan(stage,plan);out=tmp_path/'out';process=run(stage,out)
    assert process.returncode==0,process.stdout+process.stderr
    evidence=R.audit(stage,out,expected_plan_sha256=R.sha(stage/'plan.json'),expected_source_sha256=plan['source']['manifest_sha256'])
    assert evidence['windows']==0 and evidence['output_bucket_pin'] is None
    assert not (out/'tokens.npy').exists() and not (out/'sft_manifest.json').exists()


def test_window_recipe_has_distinct_end_and_no_padding():
    assert R.window_starts(17,8,'grid-and-end-v1')==[0,8]
    assert R.window_starts(18,8,'grid-and-end-v1')==[0,8,9]
    assert R.window_starts(8,8,'grid-and-end-v1')==[]
    assert R.window_starts(9,8,'whole-document-v1')==[0]
    with pytest.raises(ValueError):R.window_starts(10,8,'whole-document-v1')


def test_complete_source_count_cannot_be_redeclared_as_a_prefix(tmp_path):
    sources={};entries={}
    for name,recipe in [('skill','native-skill-v1'),('language','assistant-replay-v1')]:
        base=tmp_path/name;base.mkdir();stage,plan,_=fixture(base,recipe)
        if name=='skill':plan['documents']=[];save_plan(stage,plan)
        sources[name]=plan;entries[name]=dict(stage=str(stage),plan_sha256=R.sha(stage/'plan.json'))
    spec=dict(version=1,kind='complete-ordinary-k0-source-collection',window_grid='stride-N-plus-distinct-end-v1',
              sources=entries,shards=[],reserved_actor_buckets=16,cell_budget=512,
              fixed_capture_profile=sources['skill']['profile'],learner_inventory='synthetic only')
    (tmp_path/'collection.json').write_text(json.dumps(spec)+'\n')
    def original_parent(plan):
        proof=fixture_parent(plan);proof['original_train_document_count']=1;return proof
    with pytest.raises(ValueError,match='omitted TRAIN documents'):
        audit_collection(tmp_path,tmp_path/'unused',expected_collection_sha256=R.sha(tmp_path/'collection.json'),parent_validator=original_parent)
