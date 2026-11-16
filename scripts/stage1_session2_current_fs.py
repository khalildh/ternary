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
    operation(root,[l.WRITE,*enc('key'),l.TEXT,*enc('é<|bind|>'),l.READ,l.END])
    operation(root,[l.READ,*enc('key'),l.END])
    operation(root,[l.LIST,l.END])
    put(0,mode=4);child.feed(0)
    operation(child,[l.READ,*enc('key'),l.END])
    put(42,mode=5)
    operation(root,[l.DELETE,*enc('key'),l.END])
    operation(root,[l.READ,*enc('key'),l.END])
    np.save(p/'fs_session_tape.npy',np.array(tape,np.int64))
    np.save(p/'fs_session_expected_tokens.npy',np.array(expected,np.int64))
    calls(p/'session',file_sha256(p/'session/manifest.json'),p/'calls8',max_calls=8,actors=8)
    return len(tape)


def check(package,actual):
    p=Path(package);out=np.load(actual)
    np.testing.assert_array_equal(out[:,0],np.load(p/'fs_session_expected_tokens.npy'))
    ledger=np.load(str(actual)+'.ledger.npy');records=ledger[3:39].reshape(6,6)
    np.testing.assert_array_equal(records,[[1,0,1,0,0,2],[2,0,1,0,1,2],[3,0,1,0,2,2],
        [4,1,1,0,1,3],[5,0,1,0,3,2],[6,0,1,0,1,3]])
    assert not out[:,1].any() and (out[:,20]==1).all()
    return dict(status='passed',positions=len(out),all_tokens_exact=True,records=records.tolist(),
                canonical_fs_manifest_sha256=file_sha256(p/'fs/manifest.json'),
                session_manifest_sha256=file_sha256(p/'session/manifest.json'),
                actual_sha256=file_sha256(actual),scope='actual compiled canonical FS through full24 Session2 on CPU; supplied actions',
                coverage=['write/read/list/delete','UTF8 payload','quoted binder text','raw foreign control stored as literal bytes',
                          'fresh actor child filesystem isolation','parent persistence after child','read after delete fails'])

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('action');a.add_argument('package');a.add_argument('actual',nargs='?');x=a.parse_args()
    print(json.dumps(build(x.package) if x.action=='build' else check(x.package,x.actual),indent=2))
