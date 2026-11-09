"""Version2 independent replay of the immutable v1 native component evidence.

Only this offline verifier decodes the expected JSON/text. It is never imported
by the Tern runtime, never dispatches tools and never chooses a runnable actor.
The staged v1 verifier remains unchanged: its failed zero-iteration assertion
is preserved. A control-only ERROR step is not native TOKEN/SPAN dispatch.
"""
import json
from pathlib import Path
import sys

import numpy as np

from ternary.paths import ROOT
from tfs.native import file_sha256
from scripts.research_actors.verify_common_retirement import Control


def replay(graph,inputs,outputs):
    assert len(inputs)==len(outputs)
    for x,y in zip(inputs,outputs):np.testing.assert_array_equal(graph.step(x),y)
    return len(inputs),outputs.size


def verify(directory,cases):
    p=Path(directory)
    meta=json.loads((p/'staging.json').read_text())
    tag='-'.join(cases)
    destination=p/('verified-v2-'+tag+'.json')
    if destination.exists():raise ValueError('preserve existing certificate')
    run=json.loads((p/('execution-'+tag+'.json')).read_text())
    guard=json.loads(Path(str(p)+'.gpu-'+tag+'-guard.json').read_text())
    assert run['status']=='runtime-passed-awaiting-independent-certification' and guard['status']=='exited'
    assert guard['returncode']==0 and guard['stop_reason'] is None and not guard['leftovers_after_cleanup']
    assert guard['supervisor']['metal']['confirmed'] and all(row['metal']['confirmed'] for row in run['runs'])
    assert guard['min_free_percent']>25 and run['staging_sha256']==guard['staging_sha256']==file_sha256(p/'staging.json')
    for name,digest in meta['files'].items():assert file_sha256(p/name)==digest,name
    for name,digest in json.loads((p/'source_receipt.json').read_text()).items():
        assert file_sha256(ROOT/name)==digest,name
    program=p/'program'
    config=np.load(program/'config.npy');actors,inbox,caps,calls,context,resultcap=map(int,config[1:7])
    ns=8+actors*(15+3*inbox)+7*actors
    actor_lo=int(config[10])
    helpers=['ingress','preview','admission','scope','adapter_input','accepted','result_open','after','finish','retirement','ack','publication']
    artifacts=[program/(name+'.npy') for name in helpers]
    artifacts += [program/(name+'.npy') for name in ('parser','piece','adapter','ticket','results')]
    artifacts += [Path(meta['retirement'])/'ledger.npy',Path(meta['calls'])/'grant.npy']
    graphs=[Control(path) for path in artifacts]
    core_graphs={name:Control(program/'actors'/(name+'.npy')) for name in ('system','gate','auth','reply','bootstrap')}
    byte_ids=np.load(Path(meta['bundle'])/'canonical_fs/codec/byte_token_ids.npy')
    reports=[];total_transitions=0;total_cells=0
    for name in cases:
        prefix=p/name
        expected=json.loads((p/'inputs'/name/'expected.json').read_text())
        counts=np.load(str(prefix)+'.counts.npy')
        assert counts[0]==meta['cases'][name]['root_tokens'] and counts[1]>0 and counts[2]==len(expected)
        assert counts[3]==len(expected)+1
        summaries=np.load(str(prefix)+'.summary.npy')
        assert summaries.shape==(len(expected),12)
        assert (summaries[:,1]==1).all() and (summaries[:,4]==0).all()  # cursor1, immutable RESULT subject0
        assert (summaries[:,2:4]==[1,8]).all() and (summaries[:,5]==actors*context).all()
        assert (summaries[:,10]==0).all() and (summaries[:,11]>400).all()
        np.testing.assert_array_equal(summaries[:,8],np.arange(1,len(expected)+1))
        np.testing.assert_array_equal(summaries[:,9],np.arange(1,len(expected)+1))
        frames=[]
        for i in range(int(counts[3])):frames.append(np.load(str(prefix)+f'.frame{i}.npy'))
        np.testing.assert_array_equal(frames[0],[actor_lo+12,actor_lo+17,actor_lo+9])
        for i,row in enumerate(expected):
            body=row['expected_reply_body'].encode('utf8')
            reply=np.r_[row['expected_frame'],byte_ids[np.frombuffer(body,np.uint8)],actor_lo+9]
            np.testing.assert_array_equal(frames[i+1],reply)
            assert summaries[i,7]==row['error']
            bank=np.load(str(prefix)+f'.case{i}.bank.npy')
            assert not bank[resultcap:].any(),'protected projection wrote an unrelated actor slice'
        ledger=np.load(str(prefix)+'.calls.npy')
        assert ledger[0]==1 and ledger[1]==len(expected) and ledger[2]==len(expected)+1
        records=ledger[3:3+6*len(expected)].reshape(-1,6)
        np.testing.assert_array_equal(records[:,:3],np.c_[np.arange(1,len(expected)+1),np.zeros(len(expected),int),np.ones(len(expected),int)])
        np.testing.assert_array_equal(records[:,5],[3 if row['error'] else 2 for row in expected])
        assert not (records[:,5]==1).any(),'an ACTIVE logical attempt survived publication'
        order=np.load(str(prefix)+'.audit_order.npy')
        assert order.ndim==2 and order.shape[1]==2
        transitions=cells=0
        audit={}
        for id in np.unique(order[:,0]):
            id=int(id)
            x=np.load(str(prefix)+f'.audit{id}.inputs.npy')
            y=np.load(str(prefix)+f'.audit{id}.outputs.npy')
            slots=order[order[:,0]==id,1]
            np.testing.assert_array_equal(slots,np.arange(len(x)))
            a,b=replay(graphs[id],x,y);transitions+=a;cells+=b
            audit[id]=(x,y)
        assert transitions==len(order)
        assert len(audit[0][0])==counts[0], 'raw peer prose accidentally entered root common context'
        if name=='denied':
            # These are actual captured AFTER inputs, not an inferred dispatch
            # from the result. The pinned runtime only calls Q for kind1/2.
            after=audit[7][0]
            assert len(after)==len(expected) and (summaries[:,0]==1).all()
            np.testing.assert_array_equal(after[:,4],np.arange(1,len(expected)+1))
            assert (after[:,5]==5).all() and not after[:,8].any()  # ERROR, outer0
            assert not after[:,17].any() and not audit[15][1][:,19].any()
            assert not audit[18][1][:,:caps].any() and not audit[9][1].any()
            quiet=np.array([-1,-1,-1,-1,0,0,-1,0,-1,-1,-1,1,0,0],np.int64)
            np.testing.assert_array_equal(after[:,36:50],np.tile(quiet,(len(expected),1)))
            assert not audit[16][1][:,20].any() and not np.load(str(prefix)+'.bank.npy').any()
            # Ordinary source tokens cannot open a native field either; the
            # fixture's separately initialized BOS is the only exception.
            native_starts=np.load(Path(meta['retirement'])/'starts.npy')[:,1]
            source_tokens=np.load(p/'inputs'/name/'root_tokens.npy')
            peer_token=np.load(p/'inputs'/name/'config.npy')[0]
            assert not np.isin(np.r_[source_tokens,peer_token],native_starts).any()
        parser_size=len(graphs[12].outputs)-12
        ledger_size=3+6*calls
        previous={12:np.zeros(parser_size,np.int64),14:np.zeros(35,np.int64),
                  15:np.zeros(9,np.int64),16:np.zeros(20,np.int64),
                  17:np.r_[[1,0,1],np.zeros(ledger_size-3,np.int64)]}
        reference_arena=np.zeros(int(config[7]),np.int64)
        raw_count=0;eof_case=0
        for id,slot in order:
            x,y=audit[int(id)][0][slot],audit[int(id)][1][slot]
            if id==0 and y[0]==1:
                previous[12][:]=0;raw_count=0
            if id in previous:
                size=len(previous[id]);np.testing.assert_array_equal(x[:size],previous[id])
                previous[id]=y[:size].copy()
            if id==13:
                assert x[0]==raw_count;raw_count=int(y[0])
            if id==12:
                count_,at=map(int,y[parser_size:parser_size+2])
                assert 0<=count_<=4
                if count_:
                    assert 0<=at<=len(reference_arena)-count_
                    reference_arena[at:at+count_]=y[parser_size+2:parser_size+2+count_]
                if x[parser_size+1]:
                    np.testing.assert_array_equal(np.load(str(prefix)+f'.case{eof_case}.bytes.npy'),reference_arena)
                    np.testing.assert_array_equal(np.load(str(prefix)+f'.case{eof_case}.parsed.npy'),y)
                    eof_case+=1
        assert eof_case==len(expected)
        # Bounded token selection -> exact immutable byte spans -> parser bytes.
        spans=np.load(Path(meta['bundle'])/'canonical_fs/codec/token_piece_offsets.npy')
        values=np.load(Path(meta['bundle'])/'canonical_fs/codec/token_piece_bytes.npy')
        parser_inputs=iter(audit[12][0]);piece_outputs=iter(audit[13][1]);piece_inputs=iter(audit[13][0])
        pieces=0;eofs=0
        for id,slot in order:
            if id==13:
                inp=next(piece_inputs);out=next(piece_outputs);token=int(inp[1]);offset,length=map(int,spans[token])
                assert out[1]==length and out[2]==offset and out[3]==0
                pieces+=length
            elif id==12:
                inp=next(parser_inputs)
                if inp[parser_size+1]:eofs+=1
        assert eofs==len(expected) and len(audit[12][0])==pieces+eofs
        # Each saved native parser transition is also tied to the precise raw
        # device piece byte sequence, independently of semantic JSON parsing.
        pending=[]
        for id,slot in order:
            if id==13:
                inp=audit[13][0][slot];out=audit[13][1][slot]
                pending=list(map(int,values[int(out[2]):int(out[2]+out[1])]))
            elif id==12:
                inp=audit[12][0][slot]
                if inp[parser_size+1]:assert not pending
                else:assert pending and int(inp[parser_size])==pending.pop(0)
        assert not pending
        for key,artifact in [('control','system'),('gate','gate'),('auth','auth')]:
            x=np.load(str(prefix)+'.'+key+'_input.npy');y=np.load(str(prefix)+'.'+key+'_output.npy')
            a,b=replay(core_graphs[artifact],x,y);transitions+=a;cells+=b
        for key in ('reply','bootstrap'):
            x=np.load(str(prefix)+'.'+key+'.inputs.npy');y=np.load(str(prefix)+'.'+key+'.outputs.npy')
            a,b=replay(core_graphs[key],x,y);transitions+=a;cells+=b
        state=np.load(str(prefix)+'.state.npy')
        assert state[0]==2 and state[5]==0 and state[8]==1 and state[1]==0 and state[ns]==0
        total_transitions+=transitions;total_cells+=cells
        reports.append(dict(case=name,attempts=len(expected),exact_reply_tokens=sum(map(len,frames)),
                            root_actions=int(counts[0]),peer_actions=int(counts[1]),backend_microsteps=int(summaries[:,0].sum()),
                            exact_graph_transitions=transitions,exact_graph_output_cells=cells,
                            other_private_buffers_min=int(summaries[:,11].min())))
    evidence={str(f.relative_to(p)):file_sha256(f) for name in cases for f in sorted(p.glob(name+'.*')) if f.is_file()}
    previous=Path(str(p)+'.cpu-verify-guard.json')
    previous_result=json.loads(previous.read_text())
    assert previous_result['code']==1 and previous_result.get('result_sha256') is None
    result=dict(status='passed',scope=meta['scope'],runtime_guard=guard,staging_sha256=file_sha256(p/'staging.json'),
                verifier_version=2,verifier_sha256=file_sha256(__file__),
                original_verifier_sha256=previous_result['verifier_sha256'],original_failed_verification_receipt_sha256=file_sha256(previous),
                denials='one ERROR-only close step each; no native TOKEN/SPAN, grant, retirement, force or protected write; no direct root history snapshot claim',
                cases=reports,exact_saved_graph_transitions=total_transitions,exact_saved_output_cells=total_cells,
                components_loaded=23,positive_skills=['FS64','calc'],common_capabilities=[0,1],
                available_native=meta['native_available'],evidence=evidence,
                unsupported='no LM/KV/latent/learned selection, generated availability, live providers or serving promotion')
    destination.write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    print(json.dumps(verify(sys.argv[1],sys.argv[2:]),indent=2))
