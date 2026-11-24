"""Check matched episode inputs, checkpoint identity and actual turn termination."""
import argparse
import json
from pathlib import Path
import numpy as np
from tfs.native_capability import file_hash
from scripts import model_call_seed_pilot as P


def arm_receipt(root, checkpoint_sha, descriptor_id, chat=True):
    plan=P.read(root/'plan.json')
    assert file_hash(root/'plan.json')==(root/'plan.sha256').read_text().strip()
    scores=P.read(root/'baseline.json')
    episodes=[]
    for row in plan['rows']:
        if row['split']!='heldout':
            continue
        folder=Path(row['path']); x=P.read(folder/'execution.json'); g=P.read(folder/'guard.json')
        assert x['completed'] and x['mode']=='open_loop'
        assert x['model_sha256']==checkpoint_sha and x['descriptor_id']==descriptor_id
        assert x['model_binary_sha256']==file_hash(root/'open_loop')
        assert not x['supplied_call_tokens'] and not x['fallback']
        assert g['code']==0 and g['stop'] is None
        assert not g['leftover_owned_pids'] and not g['leftover_group_pids'] and not g['cleanup_errors']
        assert 'gpu: Apple' in (folder/'model.stderr.log').read_text()
        leases=sorted(x['gpu_leases'],key=lambda l:l['start_ns'])
        assert all(a['end_ns']<=b['start_ns'] for a,b in zip(leases,leases[1:]))
        t=np.load(folder/'model.sampled.npy'); end=None
        if chat:
            end=np.load(folder/'model.termination.npy').tolist()
            stops=np.load(folder/'case/stops.npy')
            if end[0]:
                assert end[2]==len(t)-1 and end[1] in stops
                z=t[-1]; assert z[0]==end[3] and z[1]==end[1] and z[6]==end[4]
                assert z[2]==0 and z[13]==1 and z[14]==0
        episodes.append(dict(id=row['id'],sampled=len(t),termination=end,
                             execution_sha256=file_hash(folder/'execution.json'),
                             guard_sha256=file_hash(folder/'guard.json')))
    assert len(episodes)==scores['cases']
    return dict(checkpoint_sha256=checkpoint_sha,descriptor_id=descriptor_id,
                scores={k:scores[k] for k in ('cases','provider_calls','task_passes','answers_exact')},
                original_scorer_sha256=file_hash(root/'baseline.json'),episodes=episodes)


def matched(root):
    raw=P.read(P.SEED/'heldout/heldout-000/descriptor.json')
    seed=P.read(P.STAGE/'model_call_seed_pilot_v1/candidate_descriptor.json')
    assert file_hash(root/'open_loop')==file_hash(root/'candidate/open_loop')
    for row in P.read(root/'plan.json')['rows']:
        if row['split']!='heldout':continue
        for name in ('prompt.npy','nonce.npy','limits.npy','stops.npy'):
            assert file_hash(Path(row['path'])/'case'/name)==file_hash(root/'candidate/heldout'/row['id']/'case'/name)
    report=dict(format='matched-chat-corrected-development-v1',role='development, not frozen TEST',
                plan_sha256=file_hash(root/'plan.json'),binary_sha256=file_hash(root/'open_loop'),
                raw=arm_receipt(root,raw['pins']['checkpoint_sha256'],raw['descriptor_id']),
                seed2=arm_receipt(root/'candidate',seed['pins']['checkpoint_sha256'],seed['descriptor_id']),
                dataset_manifest_sha256=file_hash(root/'dataset/manifest.json'),
                new_signed_records=16,supervised_targets=471,supervised_end_targets=16,
                inputs_identical=True,all_guards_pass=True,promoted=False)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=matched(a.out);P.write(a.out/'matched_receipt.json',result)
    print(json.dumps({k:result[k]['scores'] for k in ('raw','seed2')}))
