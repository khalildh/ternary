"""Independent replay of saved native control operands, never a serving router."""
import json
from pathlib import Path
import sys

import numpy as np

from ternary.paths import BUILD, ROOT
from tfs.native import file_sha256
from tfs import tools


class Control:
    """Exact feed-forward trit ReGLU evaluator for serialized native artifacts."""
    def __init__(self,path):
        a=self.a=np.load(path,mmap_mode='r');assert a[3]==a[6]==0
        self.inputs=a[int(a[16]):int(a[16]+a[17])]
        self.outputs=a[int(a[18]):int(a[18]+a[19])]
        self.constants=a[int(a[12]):int(a[12]+2*a[13])].reshape(-1,2)
        self.features=a[int(a[14]):int(a[14]+a[5]*a[7])].reshape(int(a[7]),int(a[5]))
        self.fw=a[int(a[11]):int(a[11]+a[5])]
        ops=a[int(a[10]):int(a[10]+6*a[4])].reshape(-1,6)
        self.layers=[]
        for depth in range(1,int(a[2])+1):
            local=ops[ops[:,0]==depth];terms=[]
            for side in (2,4):
                rows=[];wires=[];coefs=[]
                for row,op in enumerate(local):
                    table=a[int(op[side]):int(op[side]+2*op[side+1])].reshape(-1,2)
                    assert np.isin(table[:,1],[-1,0,1]).all()
                    rows.extend([row]*len(table));wires.extend(table[:,0]);coefs.extend(table[:,1])
                terms.append(tuple(np.array(x,np.int64) for x in (rows,wires,coefs)))
            self.layers.append((local[:,1],*terms))

    def step(self,x):
        assert x.shape==self.inputs.shape
        v=np.zeros(int(self.a[1]),np.int64)
        v[self.constants[:,0]]=self.constants[:,1];v[self.inputs]=x
        if len(self.fw):
            assert self.a[24]>0
            token=int(x[int(self.a[24])-1]);assert 0<=token<len(self.features)
            v[self.fw]=self.features[token]
        for out,left,gate in self.layers:
            l,r=np.zeros(len(out),np.int64),np.zeros(len(out),np.int64)
            np.add.at(l,left[0],left[2]*v[left[1]])
            np.add.at(r,gate[0],gate[2]*v[gate[1]])
            v[out]=l*np.maximum(r,0)
        return v[self.outputs]


def replay(path,prefix,graphs):
    transitions=cells=0
    for name,graph in graphs.items():
        inp=np.load(path/(prefix+'.'+name+'-input.npy'))
        out=np.load(path/(prefix+'.'+name+'-output.npy'))
        for x,y in zip(inp,out):np.testing.assert_array_equal(graph.step(x),y)
        transitions+=len(inp);cells+=out.size
    return dict(transitions=transitions,output_cells=cells)


def verify(directory):
    p=Path(directory);meta=json.loads((p/'staging.json').read_text())
    run=json.loads((p/'execution.json').read_text())
    assert len(run['runs'])==2 and all(row['returncode']==0 and row['stop_reason'] is None for row in run['runs'])
    assert run['staging_sha256']==file_sha256(p/'staging.json')
    for name,digest in meta['files'].items():assert file_sha256(p/name)==digest,name
    bundle=Path(meta['bundle']);calls=Path(meta['calls']);ext=p/'extension'
    old={name:Control(bundle/'router/route.npy' if name=='route' else calls/(name+'.npy')) for name in ('route','binding','ledger')}
    new={name:Control(ext/('route.npy' if name=='route' else name+'.npy')) for name in ('route','binding','ledger')}
    reports=[]
    for mode in ('baseline','adverse'):
        reports.append(replay(p/mode,'prefix-trace',new))
        reports.append(replay(p/mode,'old-prefix-trace',old))
    reports.append(replay(p/'adverse','tail-trace',new))
    actual=np.load(p/'baseline/prefix.npy');expected=np.load(p/'baseline-expected.npy')
    mask=expected!=-(1<<62);mask[:,[3,30]]=False  # no LM sample/position exists
    np.testing.assert_array_equal(actual[mask],expected[mask])
    ledger=np.load(p/'baseline/ledger.npy');records=np.load(p/'baseline-expected_records.npy')
    np.testing.assert_array_equal(ledger[3:3+records.size].reshape(records.shape),records)
    for name,graph in [('cancel',new['ledger']),('reset',Control(ext/'reset.npy'))]:
        np.testing.assert_array_equal(graph.step(np.load(p/f'adverse/{name}-input.npy')),np.load(p/f'adverse/{name}-output.npy'))
    sys.path.insert(0,str(ROOT/'scripts'))
    from stage1_fs_conformance import Reference
    fs=Reference(bundle/'canonical_fs')
    prefix=np.load(p/'adverse/prefix.npy')
    for row in prefix:
        token,role=map(int,row[:2])
        ticket=int(row[8]) if row[6]==0 else fs.ticket
        fs.feed(token,role,ticket)
        expected=fs.expected[-1]
        np.testing.assert_array_equal(row[6:18],expected[:12])
        assert row[4]==expected[12] and row[26]==expected[14]
        if expected[12]:assert row[5]==expected[13]
    assert fs.decoder.getstate()[0]==b'\xc3' and fs.field_bytes==1
    ids=fs.byte_ids
    assert fs.spec.files==[[tuple(int(ids[x]) for x in b'seed'),tuple(int(ids[x]) for x in b'persist')]]
    assert np.load(p/'adverse/fs-history4.npy')[0]==1
    assert np.load(p/'adverse/fs-history5.npy')[0]==1
    assert np.load(p/'adverse/fs-history1.npy')[0]==fs.clock
    tail=np.load(p/'adverse/tail.npy')
    calc_token=int(tail[0,0]);calc=tools.CalcTool(calc_token,meta['vocabulary']).lay
    from tfs.calc import Spec
    spec=Spec(calc);spec.feed(0)
    for row in tail[:10]:
        forced=spec.feed(int(row[0]));assert row[4]==int(forced is not None)
        if forced is not None:assert row[5]==forced
    assert tail[7:10,0].tolist()==[calc.own[4],calc.own[6],calc.DONE]
    assert tail[10,22:26].tolist()==[0,4,1,4]  # charged eligibility denial, not budget
    assert (tail[:,26]==fs.clock).all()
    expected=np.r_[[1,4,5],[1,0,1,0,0,2],[2,0,1,0,0,4],[3,0,1,1,0,2],[4,0,1,0,0,3]]
    np.testing.assert_array_equal(np.load(p/'adverse/ledger.npy')[:len(expected)],expected)
    assert np.load(p/'adverse/owner.npy')[0]==-1
    assert np.load(p/'adverse/retired.npy').tolist()==[1]+[0]*17
    assert np.load(p/'adverse/safe.npy').tolist()==[1]+[0]*17
    ctrl=np.load(p/'adverse/control.npy')
    starts=np.load(ext/'starts.npy')
    assert (ctrl[2+starts[starts[:,0]==0,1]]==1).all() and ctrl[2+calc.CALC]==0
    for lo,hi in np.load(bundle/'blocked_ranges.npy'):assert (ctrl[2+lo:2+hi]==1).all()
    proof_files={str(f.relative_to(p)):file_sha256(f) for directory in ('baseline','adverse') for f in sorted((p/directory).glob('*.npy'))}
    result=dict(status='passed',scope=meta['scope'],runtime=run,
                exact_saved_control_transitions=sum(x['transitions'] for x in reports)+2,
                exact_saved_control_output_cells=sum(x['output_cells'] for x in reports),
                baseline_expected_cells=int(mask.sum()),
                private_comparisons='native GPU equality assertions: zero-retire tool/frontend/codec/private buffers and control prefixes; retired FS persistent history; complete OTHER Q buffers',
                positive_skills=['calc','FS64'],components_loaded=23,
                unsupported='no common JSON executor binding, latent/model actions, external providers, learned choice or performance-benefit claim',
                staging_sha256=file_sha256(p/'staging.json'),proof_files=proof_files)
    (p/'verified.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    print(json.dumps(verify(sys.argv[1] if len(sys.argv)>1 else BUILD/'stage1/common_retirement_v1'),indent=2))
