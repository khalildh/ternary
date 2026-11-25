"""Real-vocabulary Session2 FS operations and private child-state conformance."""
import json
from pathlib import Path
import numpy as np
from stage1_fs_conformance import Reference
from tfs.native import file_sha256
from tfs.skill_calls import prepare as calls


def build(package):
    p=Path(package);root=Reference(p/'fs');child=Reference(p/'fs');l=root.lay
    tape=[];expected=[]
    def put(token,role=0,outer=1,mode=0):
        tape.append([token,role,outer,mode]);expected.append(token)
    def operation(ref,tokens):
        for token in tokens:
            put(token);ref.feed(token)
            while ref.next is not None:
                token=int(ref.next);put(-1,1);expected[-1]=token;ref.feed(token,1)
    def enc(value):return [int(root.byte_ids[x]) for x in value.encode()]
    put(0);root.feed(0)
    # Establish a real prior calculator result before unsupported FS results.
    from tfs.session2 import layouts
    m=json.loads((Path(json.loads((p/'session/manifest.json').read_text())['source_checkpoint'])/'tools.json').read_text())
    lite=layouts(m);b=lite.get('bind').lay;c=lite.get('calc').lay
    put(2,3,0,1)
    for token in (34,39,42,33,35):put(token,3,0,2)
    put(4,3,0,3)
    for token in (b.BIND,c.CALC,b.U[0],c.ADD,b.U[1],c.EQ):put(token)
    for token in (b.GO,c.CALC,c.own[2],c.own[7],c.ADD,c.own[1],c.own[3],c.EQ,c.own[4],c.own[0],c.DONE):
        put(-1,1);expected[-1]=token
    operation(root,[l.WRITE,*enc('key'),l.TEXT,*enc('é<|bind|>'),l.READ,l.END])
    operation(root,[l.READ,*enc('key'),l.END])
    operation(root,[l.LIST,l.END])
    put(0,mode=4);child.feed(0)
    operation(child,[l.READ,*enc('key'),l.END])
    put(42,mode=5)
    operation(root,[l.DELETE,*enc('key'),l.END])
    operation(root,[l.READ,*enc('key'),l.END])
    # Latest FS results must invalidate ARG_R instead of silently using 40.
    for token in (b.BIND,c.CALC,b.R[0],c.ADD,b.U[1],c.EQ):put(token)
    np.save(p/'fs_session_tape.npy' ,np.array(tape,np.int64))
    np.save(p/'fs_session_expected_tokens.npy',np.array(expected,np.int64))
    if not (p/'calls8').exists():
        calls(p/'session',file_sha256(p/'session/manifest.json'),p/'calls8',max_calls=8,actors=8)
    return len(tape)


def check(package,actual,*,binding_profile="binding"):
    p=Path(package);out=np.load(actual)
    np.testing.assert_array_equal(out[:,0],np.load(p/'fs_session_expected_tokens.npy'))
    ledger=np.load(str(actual)+'.ledger.npy');records=ledger[3:51].reshape(8,6)
    np.testing.assert_array_equal(records,[[1,0,1,1,0,2],[2,0,1,0,0,2],[3,0,1,0,1,2],[4,0,1,0,2,2],
        [5,1,1,0,1,2],[6,0,1,0,3,2],[7,0,1,0,1,2],[8,0,1,1,-1,3]])
    assert out[-1,1]==0 and out[-1,4]==0
    assert out[-4,9:12].tolist()==[1,2,107]  # unsafe ARG_R consumes a failed exact ticket
    assert out[-4,20]==out[-5,20]  # rejected reference never enters binder history
    return dict(status='passed',positions=len(out),all_tokens_exact=True,records=records.tolist(),
                canonical_fs_manifest_sha256=file_sha256(p/'fs/manifest.json'),
                session_manifest_sha256=file_sha256(p/'session/manifest.json'),
                binding_manifest_sha256=file_sha256(p/binding_profile/'manifest.json'),
                actual_sha256=file_sha256(actual),scope='actual compiled canonical FS through full24 Session2; supplied actions; native explicit launch requires Metal',
                coverage=['calc27+13 prior result40 followed by stale-result reference rejection','write/read/list/delete','UTF8 payload','quoted binder text','raw foreign control stored as literal bytes',
                          'fresh actor child filesystem isolation','parent persistence after child','missing child/deleted key returns NONE (successful query terminal)' ])

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('action');a.add_argument('package');a.add_argument('actual',nargs='?');a.add_argument('--binding-profile',default='binding');x=a.parse_args()
    print(json.dumps(build(x.package) if x.action=='build' else check(x.package,x.actual,binding_profile=x.binding_profile),indent=2))
