"""Frozen VALID supplied-action diagnostics, never a learning/admission score.

stage is small metadata only. oracle/check are separate leased research tasks;
production protocol execution is exclusively the native Tern component runner.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import struct

PICKS=[31,0,21,25,36,44,46,51,53,55]
PACKAGE='4e70361267162dc6ef0759f7df054c3e1d9c9488705d2d900da592a57e06e3d6'
RUNTIME='7bd117c132596e3921e867d4d23aed459e112ff17a8983b41d334c5208814a76'
CALLS='400716e3bbaf7360c24761a13f1165e3412d747c6dc32d67725204e1589501ea'
CORPUS='50fc9d3c58cdfb36a65d34718d90931d3cdc23140e9a8126ea80d21bc79c5fff'


def sha(p):
    assert p.stat().st_size<16*2**20,'only small metadata/diagnostic hashes here'
    return hashlib.sha256(p.read_bytes()).hexdigest()


def canonical(p,obj):
    p.write_bytes(json.dumps(obj,sort_keys=True,separators=(',',':')).encode());return sha(p)


def header(path):
    with path.open('rb') as f:
        assert f.read(8)==b'\x93NUMPY\x01\x00'
        n=struct.unpack('<H',f.read(2))[0];h=ast.literal_eval(f.read(n).decode())
    return h,10+n


def read_rows(path,start,count):
    h,offset=header(path);assert h['descr']=='<i8' and not h['fortran_order']
    width=1 if len(h['shape'])==1 else h['shape'][1]
    with path.open('rb') as f:
        f.seek(offset+start*width*8);b=f.read(count*width*8)
    assert len(b)==count*width*8
    a=list(struct.unpack('<'+'q'*(count*width),b))
    return [a[i*width:(i+1)*width] for i in range(count)]


def write_rows(path,rows):
    shape=(len(rows),len(rows[0]));values=[x for row in rows for x in row]
    h=repr(dict(descr='<i8',fortran_order=False,shape=shape)).encode()
    h+=b' '*((64-(10+len(h)+1)%64)%64)+b'\n'
    path.write_bytes(b'\x93NUMPY\x01\x00'+struct.pack('<H',len(h))+h+struct.pack('<'+'q'*len(values),*values))


def stage(repo,out):
    assert not out.exists();out.mkdir(parents=True)
    base=repo/'build/stage1/local_native_prepared_v2/step_00224'
    corpus=repo/'build/stage1/native_corpus_250k_v1'
    evaluated=repo/'build/stage1/native_corpus_250k_eval_v1'
    assert sha(base/'native_binding.json')==PACKAGE
    assert sha(base/'native_session/manifest.json')==RUNTIME and sha(base/'native_calls/manifest.json')==CALLS
    assert sha(corpus/'manifest.json')==CORPUS
    g=json.loads((evaluated/'valid.gold.json').read_text())
    assert g[31]['expected_calls'][0]['supplied_native_input']==[177331,177341,177363,177337]
    lineages=(corpus/'verified_records/lineage.tsv').read_text().splitlines()
    index=read_rows(corpus/'verified_records/index.npy',0,len(lineages))
    cases=[]
    for case_id in PICKS:
        gold=g[case_id];matches=[i for i,x in enumerate(lineages) if x.split('\t')[0]==gold['document_id']]
        assert len(matches)==1;record=matches[0];split,q,nq,b,nb=index[record];assert split==1
        body=read_rows(corpus/'verified_records/body.npy',b,nb)
        start,end=gold['original_split_token_span']
        with (corpus/'valid.bin').open('rb') as f:f.seek(4*start);raw=f.read(4*(end-start))
        ids=list(struct.unpack('<'+'I'*(end-start),raw))
        assert len(ids)==nq+4+nb and ids[0:2]==[0,2] and ids[nq+2:nq+4]==[4,3]
        assert min(ids)>=0 and max(ids)<179334
        assert ids[nq+4:]==[row[0] for row in body]
        assert hashlib.sha256(struct.pack('<'+'I'*len(ids),*(ids[1:]+[0]))).hexdigest()==gold['document_id']
        assert 178363 not in ids
        rows=[[0,0,1,0]]+[[token,2,0,0] for token in ids[1:nq+4]]+body
        assert len(rows)==len(ids) and all(len(row)==4 for row in rows)
        assert all(row[3] in (0,1) and (not row[3] or row[1:3]==[0,1]) for row in rows)
        folder=out/f'case{case_id}';folder.mkdir();write_rows(folder/'tape.npy',rows)
        canonical(folder/'gold.json',gold)
        cases.append(dict(case_id=case_id,record_index=record,document_id=gold['document_id'],family=gold['family'],
            source_split_span=[start,end],prefix_length=nq+4,positions=len(rows),supervised_targets=sum(row[3] for row in rows),
            tape_sha256=sha(folder/'tape.npy'),gold_sha256=sha(folder/'gold.json')))
    plan=dict(version=1,kind='frozen-valid-native-gold-diagnostic',scope='supplied actions, no model/learning/admission',
        base=str(base),bundle=str(base/'native_session'),calls=str(base/'native_calls'),catalog=str(repo/'build/stage1/actor_registry_catalog_v1.json'),
        package_sha256=PACKAGE,runtime_sha256=RUNTIME,calls_sha256=CALLS,corpus_sha256=CORPUS,
        gold_file_sha256=sha(evaluated/'valid.gold.json'),verified_index_sha256=sha(corpus/'verified_records/index.npy'),
        verified_inventory_sha256=sha(corpus/'verified_records/inventory.tsv'),
        source_identity='inherited previously verified package; no model/runtime full rehash at metadata stage',cases=cases)
    (out/'cases.tsv').write_text(''.join(str(out/f"case{x['case_id']}/tape.npy")+'\t'+str(out/f"case{x['case_id']}")+'\n' for x in cases))
    plan['cases_tsv_sha256']=sha(out/'cases.tsv')
    canonical(out/'plan.json',plan);print(json.dumps(dict(plan_sha256=sha(out/'plan.json'),cases=cases)))


def expected(trace,V,C,K):
    import numpy as np
    from tfs.flow import readers
    n=3+6*K;ledger=np.r_[1,0,1,np.zeros(6*K,np.int64)];records=[];rows=[]
    clocks=np.zeros(C,np.int64);routes=np.ones(C,np.int64);force=0;token=-1
    for i,r in enumerate(trace.rows):
        before_force=force;before_token=token
        before_deny=0 if not r['model_target'] else int(trace.d.mask[r['token']])
        # Trace.target_denied was checked while feeding, including JSON's
        # evolving class mask. Thus the independent gold target expectation is0.
        if r['model_target']:before_deny=0
        admission=[0,-1,0,0]
        if r['request']>=0:
            cap=r['request'];ticket=int(ledger[2]);slot=int(ledger[1])
            ledger[3+6*slot:9+6*slot]=[ticket,0,1,cap,r['op_hint'],1]
            ledger[1]+=1;ledger[2]+=1;admission=[1,ticket,1,0]
        for j in range(K):
            at=3+6*j
            if ledger[at+5]==1 and ledger[at+3]==r['after'][0] and ledger[at+4]==-1 and r['resolved_operation']>=0:
                ledger[at+4]=r['resolved_operation']
            if ledger[at+5]==1 and ledger[at]==r['before'][2] and ledger[at+3]==r['event'][3] and r['event'][4]>0:
                ledger[at+5]=r['event'][4]+1
        clocks+=np.asarray(r['clocks'],np.int64)
        # Physical FS byte count is recorded during Trace.feed below.
        clocks[trace.d.components[0]]=r['diagnostic_fs_clock']
        nxt=r['expected_next'];newforce=int(nxt is not None)
        if r['update']:
            force=newforce;token=int(nxt) if newforce else -1
            routes=np.ones(C,np.int64) if not newforce else np.array([int(readers(trace.d.tools[r['after'][0]].kind,kind)) for kind in trace.d.names])
        winner=r['after'][4]
        rows.append([r['token'],r['role'],r['outer'],int(r['model_target']),before_force,before_token,before_deny,
            force,token,winner,*r['event'],*r['after'],r['current_owner'],r['current_actor_enable'],r['resolved_operation'],
            *routes,*clocks,*ledger,*admission])
    return np.array(rows,np.int64),ledger


def oracle(directory):
    # Research only. No Circuit/Verifier/verify_bundle calls here: those would
    # rehash all large graphs. Frozen data was independently graph-certified.
    import numpy as np
    from tfs.native_trace import Description,Trace
    from tfs.session2 import layouts
    p=json.loads((directory/'plan.json').read_text());base=Path(p['base']);bundle=Path(p['bundle'])
    d=Description(layouts(json.loads((base/'tools.json').read_text())),json.loads(Path(p['catalog']).read_text()),
        available=np.load(bundle/'available.npy'),blocked_ranges=np.load(bundle/'blocked_ranges.npy'),fs_profile=bundle/'canonical_fs')
    for case in p['cases']:
        out=directory/f"case{case['case_id']}";assert sha(out/'tape.npy')==case['tape_sha256']
        tape=np.load(out/'tape.npy');tr=Trace(d)
        for token,role,outer,admissible in tape:
            row=tr.feed(int(token),role=int(role),outer=int(outer),trained=bool(admissible))
            row['diagnostic_fs_clock']=tr.fs.clock
        report=tr.finish();want,ledger=expected(tr,d.V,len(d.names),4)
        np.save(out/'expected.npy',want);np.save(out/'expected.ledger.npy',ledger)
        canonical(out/'oracle.json',dict(scope='independent offline protocol/source/control reference; not production execution',
            positions=len(tape),columns=want.shape[1],expected_sha256=sha(out/'expected.npy'),ledger_sha256=sha(out/'expected.ledger.npy'),
            calls=report['calls'],forced=report['forced_tokens']))
        print(json.dumps(dict(case=case['case_id'],family=case['family'],positions=len(tape),forced=report['forced_tokens'])),flush=True)


def check(directory):
    import numpy as np
    p=json.loads((directory/'plan.json').read_text());results=[]
    for case in p['cases']:
        out=directory/f"case{case['case_id']}";want=np.load(out/'expected.npy');got=np.load(out/'actual.npy')
        assert want.shape==got.shape
        compare=np.ones(want.shape,bool)
        compare[:,5]=want[:,4]==1;compare[:,8]=want[:,7]==1
        compare[:,6]=want[:,3]==1
        bad=compare&(want!=got)
        mismatch=None if not bad.any() else list(map(int,np.argwhere(bad)[0]))
        ledger=np.load(out/'actual.npy.ledger.npy');wl=np.load(out/'expected.ledger.npy')
        same_ledger=np.array_equal(ledger[:len(wl)],wl)
        results.append(dict(case=case['case_id'],family=case['family'],positions=len(got),exact=not bad.any() and same_ledger,
            first_mismatch=mismatch,actual=None if mismatch is None else int(got[tuple(mismatch)]),expected=None if mismatch is None else int(want[tuple(mismatch)]),
            denied_gold_positions=np.flatnonzero((got[:,3]==1)&(got[:,6]!=0)).tolist(),ledger_exact=same_ledger))
    canonical(directory/'result.json',dict(scope=p['scope'],passed=all(r['exact'] for r in results),cases=results))
    print(json.dumps(results,indent=2));return not all(r['exact'] for r in results)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['stage','oracle','check']);a.add_argument('directory',type=Path);a.add_argument('--repo',type=Path)
    x=a.parse_args()
    if x.mode=='stage':stage(x.repo.resolve(),x.directory.resolve())
    elif x.mode=='oracle':oracle(x.directory)
    else:raise SystemExit(check(x.directory))
