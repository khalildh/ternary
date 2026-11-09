"""Pinned full-model HM.forward/Dec diagnostic; metadata stage never reads model payloads."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

from stage1_native_gold_diagnostic import CORPUS, canonical, header, read_rows, sha, write_rows


def stage(repo, out):
    assert not out.exists();out.mkdir(parents=True)
    raw=repo/'runs/stage1-local-native-20261108-v3/step_00896'
    corpus=repo/'build/stage1/native_corpus_250k_v1'
    evaldir=repo/'build/stage1/native_corpus_250k_eval_v1'
    assert sha(corpus/'manifest.json')==CORPUS
    gold=json.loads((evaldir/'valid.gold.json').read_text())
    index=read_rows(corpus/'verified_records/index.npy',0,3100)
    lineage=(corpus/'verified_records/lineage.tsv').read_text().splitlines()
    cases=[]
    for case_id in [31,42,55]:
        g=gold[case_id];record=[i for i,x in enumerate(lineage) if x.split('\t')[0]==g['document_id']]
        assert len(record)==1
        split,q,nq,b,nb=index[record[0]];assert split==1
        start,end=g['original_split_token_span']
        with (corpus/'valid.bin').open('rb') as f:f.seek(start*4);blob=f.read((end-start)*4)
        ids=list(struct.unpack('<'+'I'*(end-start),blob))
        assert ids[:2]==[0,2] and ids[nq+2:nq+4]==[4,3] and len(ids)==nq+4+nb
        assert hashlib.sha256(struct.pack('<'+'I'*len(ids),*(ids[1:]+[0]))).hexdigest()==g['document_id']
        body=read_rows(corpus/'verified_records/body.npy',b,nb)
        assert ids[nq+4:]==[x[0] for x in body]
        args=g['expected_calls'][0]['supplied_native_input']
        at=[i for i in range(nq+4,len(ids)-len(args)+1) if ids[i:i+len(args)]==args]
        assert len(at)==1
        actual=repo/f'build/stage1/raw_local_skill_full_valid_v3_896/candidate_case{case_id}/actual.npy'
        ah,_=header(actual);trace=read_rows(actual,0,ah['shape'][0]);observed=[r[0] for r in trace]
        assert observed[:at[0]+1]==ids[:at[0]+1]
        positions=[('opener',at[0]+1)]
        if case_id==42:
            divergence=next(i for i in range(at[0],at[0]+len(args)) if ids[i]!=observed[i])
            assert observed[:divergence]==ids[:divergence]
            positions.append(('first_wrong_instruction',divergence))
        for label,n in positions:
            assert 1<=n<=512 and n<len(ids) and 178363 not in ids[:n]
            name=f'case{case_id}_{label}';folder=out/name;folder.mkdir()
            # Reuse bounded NPY writer, then write rank1 header without NumPy.
            data=ids[:n];h=repr(dict(descr='<i8',fortran_order=False,shape=(n,))).encode();h+=b' '*((64-(10+len(h)+1)%64)%64)+b'\n'
            (folder/'tokens.npy').write_bytes(b'\x93NUMPY\x01\x00'+struct.pack('<H',len(h))+h+struct.pack('<'+'q'*n,*data))
            wrong=trace[n-1][3];assert observed[n]==wrong
            cases.append(dict(id=name,case_id=case_id,family=g['family'],N=n,target=ids[n],observed_actual_next=wrong,
                tokens_sha256=sha(folder/'tokens.npy'),document_id=g['document_id'],source_split_span=[start,end],
                gold_sha256=canonical(folder/'gold.json',g),actual_trace=str(actual),actual_trace_sha256=sha(actual),
                verified_record=record[0],prefix_includes_native_opener=True))
    assert cases[0]['target']==177341 and cases[0]['observed_actual_next']==177342
    assert cases[-1]['target']==178302
    cases[-1]['historical_wrong_comparator']=178339
    raw_table=repo/'.claude/worktrees/codex-stage1-fresh-mixed-pilot/build/mixed_896_v1/selected_step_inventory.json'
    assert sha(raw_table)=='ebe6bde427dd2c21a4f654b6e54451028efe4284d203d7b32f66748b238b2c7e'
    (out/'raw_inventory.json').write_bytes(raw_table.read_bytes())
    from stage1_mixed_input_view import FIXED
    fixed={name:dict(path=str(raw.parent/name),size=(raw.parent/name).stat().st_size,sha256=sha(raw.parent/name)) for name in FIXED if (raw.parent/name).is_file()}
    canonical(out/'fixed_inventory.json',fixed)
    write_rows(out/'cases.npy',[[x['N'],x['target'],x['observed_actual_next']] for x in cases])
    (out/'case_paths.tsv').write_text(''.join(str(out/x['id'])+'\n' for x in cases))
    p=dict(version=1,kind='full-model-hm-dec-paired-diagnostic',source=str(raw),raw_inventory_sha256=sha(out/'raw_inventory.json'),
        inherited_inventory='previous source-authenticated pilot, reauthenticated only during leased model phase',
        fixed_inventory_sha256=sha(out/'fixed_inventory.json'),corpus_manifest_sha256=CORPUS,gold_file_sha256=sha(evaldir/'valid.gold.json'),
        cases=cases,cases_sha256=sha(out/'cases.npy'),case_paths_sha256=sha(out/'case_paths.tsv'),
        profile=dict(D=768,NL=12,V=179334,NG=246,KVQ=4,qlevels=4,rope_int=1,trained_T0=1024,yarn=8192,pbits=15,source_B=4,source_T=512,runtime_B=1,decoder_Tmax=512,prefill=0),
        scope='frozen same-P full12layer and complete grouped head equality; no optimizer/Q/training/quality promotion')
    canonical(out/'plan.json',p);print(json.dumps(dict(plan_sha256=sha(out/'plan.json'),cases=cases),indent=2))


def check(directory):
    import numpy as np
    from tern import intref_head2 as H2
    from tern import intref as R
    plan=json.loads((directory/'plan.json').read_text());groups=np.load(directory/'groups.npy');padding=np.load(directory/'padding.npy')
    _,_,members=H2.check_groups(groups,plan['profile']['V'])
    reports=[]
    for case in plan['cases']:
        p=directory/case['id'];data={k:np.load(p/(k+'.npy')) for k in ['dec.layers','hm.layers','dec.logits','hm.logits','dec.groups','hm.groups','dec.greedy']}
        layers=[bool(np.array_equal(a,b)) for a,b in zip(data['dec.layers'],data['hm.layers'])]
        exact=all(layers) and np.array_equal(data['dec.logits'],data['hm.logits']) and np.array_equal(data['dec.groups'],data['hm.groups'])
        # Exact padded jointQ30 distribution, using the existing independent
        # integer softmax reference. Group scores never renormalize for padding.
        probabilities=[]
        for side in ['dec','hm']:
            lg=data[side+'.logits'].reshape(-1);gl=data[side+'.groups'].reshape(-1)
            pg=H2.isoft(gl);prob=np.zeros(len(lg),np.int64)
            for g,mem in enumerate(members):
                keep=mem[padding[mem]==0];prob[keep]=R.rshr(H2.isoft(lg[keep])*pg[g],30)
            probabilities.append(prob)
        assert np.array_equal(*probabilities),'complete joint probabilities differ'
        prob=probabilities[0];best=int(np.argmax(prob));assert best==int(data['dec.greedy'][0]),'native grouped sampler differs from independent padded reference'
        target=case['target'];wrong=case['observed_actual_next'];lg=data['dec.logits'].reshape(-1);gl=data['dec.groups'].reshape(-1)
        report=dict(id=case['id'],N=case['N'],full_layers_exact=layers,full_token_logits_exact=bool(np.array_equal(data['dec.logits'],data['hm.logits'])),
            all_group_scores_exact=bool(np.array_equal(data['dec.groups'],data['hm.groups'])),complete_joint_Q30_exact=True,native_greedy=best,
            target=dict(token=target,token_score=int(lg[target]),group=int(groups[target]),group_score=int(gl[groups[target]]),joint_Q30=int(prob[target])),
            observed_wrong=dict(token=wrong,token_score=int(lg[wrong]),group=int(groups[wrong]),group_score=int(gl[groups[wrong]]),joint_Q30=int(prob[wrong])),exact=exact)
        if 'historical_wrong_comparator' in case:
            token=case['historical_wrong_comparator'];report['historical_wrong_comparator']=dict(token=token,token_score=int(lg[token]),group=int(groups[token]),group_score=int(gl[groups[token]]),joint_Q30=int(prob[token]))
        reports.append(report)
    result=dict(scope=plan['scope'],passed=all(x['exact'] for x in reports),cases=reports)
    canonical(directory/'result.json',result);print(json.dumps(result,indent=2));assert result['passed']


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['stage','check']);p.add_argument('directory',type=Path);p.add_argument('--repo',type=Path)
    a=p.parse_args();stage(a.repo.resolve(),a.directory.resolve()) if a.mode=='stage' else check(a.directory.resolve())
