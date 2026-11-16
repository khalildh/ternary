"""Independent token expectations for real compiled binding and local workflows."""
import json
from pathlib import Path
import numpy as np
from tfs.session2 import layouts
from tfs.native import file_sha256
from tfs.skill_calls import prepare as calls


def build(step,package):
    p=Path(package);lite=layouts(json.loads((Path(step)/'tools.json').read_text()))
    b=lite.get('bind').lay;c=lite.get('calc').lay;s=lite.get('sort').lay;f=lite.get('fs').lay
    tape=[];expected=[];labels=[]
    def put(token,role=0,outer=1,mode=0,label=''):
        tape.append([token,role,outer,mode]);expected.append(token);labels.append(label)
    def force(tokens,label):
        for token in tokens:
            put(-1,1,label=label);expected[-1]=token
    def dec(number,lay):return [lay.own[int(d)] for d in str(number)]
    def skeleton(tokens):
        for token in [b.BIND,*tokens]:put(token,label='model supplied skeleton')
    put(0)
    put(2,3,0,1)
    for token in [b.BIND,c.CALC,b.GO,2,4,34,39,42,33,35]:put(token,3,0,2,'opaque payload; controls inert')
    put(4,3,0,3)
    skeleton([c.CALC,b.U[0],c.ADD,b.U[1]])
    put(f.WRITE,3,0,label='opaque insertion leaves skeleton untouched')
    put(c.EQ)
    put(b.BIND,3,0,label='opaque insertion leaves forced expansion untouched')
    force([b.GO,c.CALC,*dec(27,c),c.ADD,*dec(13,c),c.EQ,*dec(40,c),c.DONE],'27+13=40')
    skeleton([c.CALC,b.R[0],c.MUL,b.U[1],c.EQ])
    force([b.GO,c.CALC,*dec(40,c),c.MUL,*dec(13,c),c.EQ,*dec(520,c),c.DONE],'prior result40*13=520')
    skeleton([s.SORT,b.ALL,s.GO])
    force([b.GO,s.SORT,*dec(27,s),s.SEP,*dec(13,s),s.GO,*dec(13,s),s.SEP,*dec(27,s),s.DONE],'sort original user operands')
    put(0,mode=4,label='fresh child BOS; parent histories remain private')
    skeleton([c.CALC,b.U[0],c.ADD,b.U[1],c.EQ])
    force([b.ERR],'child cannot access parent operands')
    put(42,mode=5,label='return parent context')
    skeleton([c.CALC,b.U[0],c.ADD,b.U[1],c.EQ])
    np.save(p/'binding_tape.npy',np.array(tape,np.int64))
    np.save(p/'binding_expected_tokens.npy',np.array(expected,np.int64))
    (p/'binding_labels.json').write_text(json.dumps(labels,indent=2)+'\n')
    calls(p/'session',file_sha256(p/'session/manifest.json'),p/'calls4',max_calls=4,actors=8)
    return len(tape)


def check(package,actual,*,binding_profile="binding"):
    p=Path(package);out=np.load(actual);expected=np.load(p/'binding_expected_tokens.npy')
    np.testing.assert_array_equal(out[:,0],expected)
    ledger=np.load(str(actual)+'.ledger.npy');records=ledger[3:27].reshape(4,6)
    np.testing.assert_array_equal(records,[[1,0,1,1,0,2],[2,0,1,1,2,2],[3,0,1,5,0,2],[4,1,1,1,-1,3]])
    assert out[-1,1:5].tolist()==[0,-1,-1,0]
    assert out[-1,18:20].tolist()==[4,5]
    tape=np.load(p/'binding_tape.npy')
    for index,row in enumerate(tape):
        if row[1:4].tolist()==[3,0,0]:
            np.testing.assert_array_equal(out[index,[1,2,3,4,5,20,21]],out[index-1,[1,2,3,4,5,20,21]])
    return dict(status='passed',positions=len(out),records=records.tolist(),all_consumed_tokens_exact=True,
                bundle_manifest_sha256=file_sha256(p/'session/manifest.json'),
                binding_manifest_sha256=file_sha256(p/binding_profile/'manifest.json'),
                tape_sha256=file_sha256(p/'binding_tape.npy'),actual_sha256=file_sha256(actual),
                scope='native compiled graph conformance; device must be reported from invocation, not TERN_DEVICE alone; supplied actions; no model-policy/GPU/provider/actor-execution claim',
                covered=['calc reference expansion','prior result references','sort all user operands',
                         'opaque user controls','opaque insertion during skeleton and force','shared call budget',
                         'private child operand history','failed child references','denied fifth call'])


if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('action',choices=['build','check']);a.add_argument('package');a.add_argument('target')
    a.add_argument('--binding-profile',default='binding')
    args=a.parse_args()
    print(json.dumps(build(args.target,args.package) if args.action=='build' else check(args.package,args.target,binding_profile=args.binding_profile),indent=2))
