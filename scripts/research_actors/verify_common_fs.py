"""Independent offline replay of native commonFS outputs; no serving imports."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from ternary.paths import BUILD, ROOT
from tfs.actor_artifact import WireGraph

sys.path.insert(0,str(ROOT/'scripts'))
from stage1_fs_conformance import Reference

def verify(directory):
    p=Path(directory);meta=json.loads((p/'staging.json').read_text())
    for name,digest in meta['files'].items():
        assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest,name
    parser,adapter,calls,clock=(WireGraph(p/(name+'_src')) for name in ('parser','adapter','calls','clock'))
    ps=meta['parser']['state_size'];ref=Reference(meta['profile']);ref.feed(0,0,ticket=-1)
    ledger_state=np.zeros(39,np.int64)
    ledger_state=calls.step(np.r_[ledger_state,np.zeros(10,np.int64)])[:39]
    adapter_state=np.zeros(10,np.int64)
    reports=[];physical=0
    ingress=meta.get('ingress')
    if ingress:
        codec=Path(ingress['codec'])
        for name,digest in ingress['embedding']['files'].items():assert hashlib.sha256((codec/name).read_bytes()).hexdigest()==digest
        spans=np.load(codec/'token_piece_offsets.npy');pieces=np.load(codec/'token_piece_bytes.npy')
    for i,fixture in enumerate(meta['fixtures']):
        pre=p/f'case_{i}';read=lambda name:np.load(str(pre)+'.'+name+'.npy')
        if ingress:
            tokens=read('tokens');assert np.all((tokens>=0)&(tokens<len(spans)))
            raw=b''.join(bytes(pieces[int(spans[t,0]):int(spans[t,0]+spans[t,1])]) for t in tokens)
            assert raw==bytes(read('bytes').tolist())
        state=np.zeros(ps,np.int64);arena=np.zeros(4096,np.int64)
        for byte,eof in [*((int(b),0) for b in read('bytes')),(0,1)]:
            parsed=parser.step(np.r_[state,byte,eof]);state=parsed[:ps]
            count,off=map(int,parsed[ps:ps+2]);arena[off:off+count]=parsed[ps+2:ps+2+count]
        np.testing.assert_array_equal(parsed,read('parsed'))
        # Arena bytes above the current tail are inaccessible; old private bytes
        # may remain after reset, so compare every currently decoded string span.
        actual_arena=read('arena')
        for j in range(int(state[20])):
            key,typ,val,off,length,sym=state[23+6*j:29+6*j]
            if typ==2:np.testing.assert_array_equal(arena[off:off+length],actual_arena[off:off+length])
        ci,co=read('attempt_input'),read('attempt_output')
        np.testing.assert_array_equal(ci[:39],ledger_state)
        np.testing.assert_array_equal(calls.step(ci),co)
        ledger_state=co[:39]
        ticket=int(co[40]);trace=read('trace');result=[]
        start=np.r_[adapter_state,0,parsed[ps+7],parsed[ps+8],parsed[ps+9],0,1,co[39],co[40],
                    parsed[20],parsed[23:71],0]
        initial_adapter=adapter.step(start)
        adapter_state=initial_adapter[:10]
        current_plan=initial_adapter[10:]
        initial_clock=ref.clock
        for j,row in enumerate(trace):
            cin,cout=row[:45],row[45:54]
            ai,ao=row[54:122],row[122:144]
            li,lo=row[144:193],row[193:242]
            event,stable=row[242:254],row[254:275]
            np.testing.assert_array_equal(clock.step(cin),cout)
            np.testing.assert_array_equal(cin[:12],current_plan)
            kind=int(cout[0])
            if kind!=5:
                np.testing.assert_array_equal(ai[:10],adapter_state)
            np.testing.assert_array_equal(adapter.step(ai),ao)
            if kind!=5:
                np.testing.assert_array_equal(li[:39],ledger_state)
                np.testing.assert_array_equal(calls.step(li),lo)
                ledger_state=lo[:39]
            if kind==1:
                token,role=map(int,cout[1:3]);ref.feed(token,role,ticket=ticket)
                if role==1:result.append(token)
            elif kind==2:
                assert cout[3]==4
                off,length=map(int,cout[4:6])
                for byte in arena[off:off+length]:ref.feed(int(ref.byte_ids[int(byte)]),5,ticket=ticket)
            elif kind==4:
                assert cout[7] in (1,2,3) and stable[18]==0
                assert event[3]==0 and event[4]==cout[7]
            else:
                assert i in (5,6) and kind==5
            if kind in (1,2):
                expected=np.asarray(ref.expected[-1])
                np.testing.assert_array_equal(event,expected[:12])
                assert stable[18]==expected[12]
                if stable[18]:
                    forced=sum((1<<b) for b in range(18) if stable[b]>0)
                    assert forced==expected[13]
            adapter_state=ao[:10]
            current_plan=ao[10:]
        summary=read('summary')
        assert summary.tolist()==[initial_clock,ref.clock,len(trace),min(i+1,6)]
        if i==0:assert result==[ref.lay.new(0)]
        if i==1:
            expected=[ref.lay.DATA,*[int(ref.byte_ids[b]) for b in meta['fixtures'][0][1]['text'].encode()],ref.lay.DONE]
            assert result==expected
        if i==2:assert result==[ref.lay.item(0),*[int(ref.byte_ids[b]) for b in 'é'.encode()],ref.lay.DONE]
        if i==3:assert result==[ref.lay.dele(0)]
        if i==4:assert result==[ref.lay.NONE]
        if i>=5:
            assert summary[0]==summary[1] and not result
            assert co[39:43].tolist()==([0,6,1,3] if i==5 else [0,-1,0,2])
        physical+=ref.clock-initial_clock
        reports.append(dict(case=i,name=fixture[0],compiled_micro_ops=len(trace),native_steps=int(summary[1]-summary[0]),
                            forced_tokens=result,calls=int(summary[3]),trace_sha256=hashlib.sha256((Path(str(pre)+'.trace.npy')).read_bytes()).hexdigest()))
    report=dict(status='passed',scope='supplied JSON; native parser/budget/adapter/FS component conformance, no LM/learned policy',
                profile_sha256=meta['profile_sha256'],cases=reports,native_steps=physical,bos_steps=1,
                checks='all parser, adapter, ledger, continuation output wires; native forced IDs and consumed terminal events versus independent semantic FS reference')
    (p/'verified.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    print(json.dumps(verify(sys.argv[1] if len(sys.argv)>1 else BUILD/'stage1/actor_common_fs_v1'),indent=2))
