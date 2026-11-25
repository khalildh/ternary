"""Candidate provenance must survive the shared scorer's legacy display label."""
import json
from pathlib import Path
import pytest
from scripts.model_call_seed_pilot import candidate_report
from tfs.native_capability import file_hash

def fixture(root,checkpoint='candidate-sha'):
    folder=root/'open_loop/heldout/case-0';folder.mkdir(parents=True)
    (folder/'execution.json').write_text(json.dumps(dict(model_sha256=checkpoint,descriptor_id='candidate-descriptor')))
    (root/'candidate_descriptor.json').write_text(json.dumps(dict(descriptor_id='candidate-descriptor',pins=dict(checkpoint_sha256='candidate-sha'))))
    (root/'open_loop/baseline.json').write_text(json.dumps(dict(mode='open_loop_RAW896',rows=[dict(id='case-0',task_pass=False)],task_passes=0)))
    return root/'open_loop/baseline.json'

def test_candidate_report_preserves_scores_and_authenticates_checkpoint(tmp_path):
    original=fixture(tmp_path);pin=file_hash(original)
    result=candidate_report(tmp_path,dict(candidate='/fresh/step_2'))
    assert file_hash(original)==pin and result['scorer_output_sha256']==pin
    assert result['mode']=='open_loop_candidate' and result['checkpoint_sha256']=='candidate-sha'
    assert result['rows']==[dict(id='case-0',task_pass=False)] and result['task_passes']==0

def test_report_rejects_raw_trace_labeled_as_candidate(tmp_path):
    fixture(tmp_path,checkpoint='raw-sha')
    with pytest.raises(AssertionError):candidate_report(tmp_path,dict(candidate='/fresh/step_2'))
    assert not (tmp_path/'candidate_open_loop.json').exists()
