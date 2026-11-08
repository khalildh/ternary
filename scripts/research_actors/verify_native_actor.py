"""Offline certification of fullmodel supplied actor/native/latent execution."""
import json
from pathlib import Path
import sys

import numpy as np

from ternary.paths import BUILD
from tfs.actor_artifact import WireGraph
from tfs.native import file_sha256

def verify(directory):
    p=Path(directory);m=json.loads((p/'staging.json').read_text());run=json.loads((p/'execution.json').read_text())
    assert run['returncode']==0 and run['stop_reason'] is None
    assert run['min_free_percent']>25 and run['peak_group_rss_bytes']<=6*1024**3 and run['seconds']<=90
    assert run['staging_sha256']==file_sha256(p/'staging.json')
    for name,digest in m['files'].items():assert file_sha256(p/name)==digest,name
    pre=p/'coordination/actual';load=lambda suffix:np.load(str(pre)+'.'+suffix+'.npy')
    expected=np.load(p/'coordination/expected.npy');trace=load('trace')
    np.testing.assert_array_equal(trace[:,:14],expected)
    assert np.all(trace[:,14]==0),'supplied positive fixture used a sampler-denied action; disclose before certification'
    assert np.all(trace[:,15]==0),'common registry was unexpectedly enabled'
    state=load('state');n=len(np.load(p/'coordination/state.npy'))
    np.testing.assert_array_equal(state[:n],np.load(p/'coordination/state.npy'))
    np.testing.assert_array_equal(load('arena'),np.load(p/'coordination/arena.npy'))
    auth=load('authority');expected_auth=np.load(p/'coordination/authority.npy')
    np.testing.assert_array_equal(auth[:len(expected_auth)],expected_auth)
    records=np.load(p/'coordination/call_records.npy');calls=load('calls')
    assert calls[1]==len(records)
    np.testing.assert_array_equal(calls[3:3+6*len(records)].reshape(-1,6),records)
    for actor,pos in enumerate(np.load(p/'coordination/positions.npy')):
        assert load('actor'+str(actor)+'.position')[0]==pos
    audited={}
    for name in ('control','gate','auth','mask'):
        graph=WireGraph(p/'actors'/(('system' if name=='control' else name)+'_src'))
        inputs,outputs=load(name+'_input'),load(name+'_output')
        assert len(inputs)==len(outputs)
        for row,(x,y) in enumerate(zip(inputs,outputs)):
            np.testing.assert_array_equal(graph.step(x),y,err_msg=f'{name} row{row}')
        audited[name]=dict(transitions=len(inputs),output_cells=int(outputs.size))
    think=int(json.loads((p/'actors/actor_stage1.json').read_text())['actor_lo'])+7
    thinks=np.flatnonzero(trace[:,1]==think);accepted=np.flatnonzero(trace[:,3]==1)
    assert len(thinks)==5 and len(accepted)==4 and np.count_nonzero(trace[thinks,12]==111)==1
    isolation=load('isolation')
    # An actor not started yet has no skill context. Its numeric/KV buffers and
    # context-presence witness are still checked; a live sibling must additionally
    # exercise the complete private skill history comparison.
    assert np.all(isolation[thinks,0]==1) and np.all(isolation[thinks,1]>=89)
    assert np.any(isolation[thinks,1]>500),'no live sibling skill-history isolation check'
    assert np.any(trace[accepted,0]!=trace[accepted,7]),'no actual scheduler rotation at latent step'
    phases=[]
    for tick in accepted:
        ph=str(pre)+'.phase'+str(tick)
        z0=np.load(ph+'.initial_z.npy');ledger=np.load(ph+'.ledger.npy');tokens=np.load(ph+'.tokens.npy')
        h0,h1=np.load(ph+'.h0.npy'),np.load(ph+'.h1.npy')
        assert think not in tokens
        assert len(tokens)<=64
        assert isolation[tick,2]==isolation[tick,3]
        phases.append(dict(tick=int(tick),actor=int(trace[tick,0]),N=len(tokens),nonzero_initial_z=bool(np.any(z0)),
                           nonzero_ledger=bool(np.any(ledger)),h_changed=bool(np.any(h0!=h1))))
    assert any(x['nonzero_initial_z'] and x['nonzero_ledger'] for x in phases),'no genuine resumed latent history'
    assert state[0]==2 and state[5]==1 and calls[1]==1 and auth[1]==4
    result=dict(status='passed',scope='supplied actor/THINK decisions; real full next6/native GPU execution, not learned coordination',
                actions=len(trace),model_work=int(state[2]),committed_positions=int(np.load(p/'coordination/positions.npy').sum()),
                loaded_actor_slots=m['loaded_actor_slots'],positively_exercised_actors=[0,1],native_call_records=records.tolist(),
                successful_latent_steps=4,refused_latent_steps=1,sampler_denied_proposals=int(trace[:,14].sum()),
                audited=audited,isolation_checks=int(isolation[thinks,1].sum()),phases=phases,
                independent_fullprefix_hidden_parity='not yet run; these raw phase captures are not a promoted training dataset',
                common_bound=False,providers_bound=False,execution=run)
    (p/'verified.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':print(json.dumps(verify(sys.argv[1] if len(sys.argv)>1 else BUILD/'stage1/native_actor_v6'),indent=2))
