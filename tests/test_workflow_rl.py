"""Proof coverage and signed-loss provenance; no mocked policy accuracy claims."""
import json
from pathlib import Path

import numpy as np
import pytest

from tfs.graph_rl import grouped_batch
from tfs.native import file_sha256
from tfs.workflow_rl import verified_cases, requests


def corpus(tmp_path):
    package = tmp_path/'package'
    for name in ('session','calls','binding_v2'):
        (package/name).mkdir(parents=True)
        (package/name/'manifest.json').write_text('{}')
    data = tmp_path/'data';data.mkdir()
    cases = [dict(id=str(i),prompt=[0,2,7+i,4,3],teacher=[10,11,4],teacher_mask=[1,0,1]) for i in range(2)]
    (data/'cases.json').write_text(json.dumps(cases))
    manifest = dict(split='train',cases=2,cases_sha256=file_sha256(data/'cases.json'))
    (data/'manifest.json').write_text(json.dumps(manifest))
    proof = dict(compiled_verified=True,cases_sha256=manifest['cases_sha256'],
                 source_manifest_sha256=file_sha256(data/'manifest.json'),
                 **{name+'_manifest_sha256':file_sha256(package/subdir/'manifest.json') for name,subdir in
                    [('session','session'),('binding','binding_v2'),('calls','calls')]})
    paths = []
    for i in range(2):
        p = tmp_path/f'proof{i}.json'
        p.write_text(json.dumps(proof|{'cases':[dict(source_index=i,passed=True,id=str(i))]}));paths.append(p)
    return data,paths,package,cases


def test_every_candidate_requires_exact_once_compiled_coverage(tmp_path):
    data,proofs,package,cases = corpus(tmp_path)
    assert verified_cases(data,proofs,package,split='train') == cases
    with pytest.raises(ValueError,match='every candidate'):
        verified_cases(data,proofs[:1],package,split='train')
    with pytest.raises(ValueError,match='duplicate'):
        verified_cases(data,[*proofs,proofs[0]],package,split='train')
    with pytest.raises(ValueError,match='split'):
        verified_cases(data,proofs,package,split='development')
    (data/'cases.json').write_text(json.dumps(cases)+ '\n')
    with pytest.raises(ValueError,match='identity'):
        verified_cases(data,proofs,package,split='train')


def test_forced_tokens_zero_loss_denied_proposals_retain_negative_gradient():
    # The failed model proposes8 after consuming forced11. It is a policy
    # action even though admission prevented execution. Successful END4 gets
    # the opposite signed advantage. The common MODEL10 prefix cancels.
    samples = [dict(prompt=[0,2,7,4,3],reply=[10,11,4],written=[1,0,1]),
               dict(prompt=[0,2,7,4,3],reply=[10,11,8],written=[1,0,1])]
    arrays,_ = grouped_batch([(samples,[65536,0],[])])
    _,targets,weights = arrays
    assert np.all(targets[:,:4] == -1) and np.all(weights[:,:4] == 0)
    assert np.all(targets[:,5] == -1) and np.all(weights[:,5] == 0)
    assert weights[0,6] > 0 and weights[1,6] < 0
    assert weights[:,4].sum() == 0


def test_eval_requests_have_no_teacher_prefix(tmp_path):
    _,_,_,cases = corpus(tmp_path)
    req = requests(cases,2,31,1024,greedy=True)
    assert [r['prompt'] for r in req] == [cases[0]['prompt']]*2+[cases[1]['prompt']]*2
    assert all(r['user_span'] == [2,3] and r['temp_q16'] == 0 for r in req)
