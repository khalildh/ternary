"""Add original whole replay documents, explicitly framing each with BOS 0.

Every original token and loss-mask bit is preserved. Over-limit documents are
accounted in an excluded ledger; they are never cut into artificial problems.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from stage1_individual_problems import read,sha,write


def frame(document,mask):
    d=np.asarray(document,dtype='<i8');m=np.asarray(mask,dtype='u1')
    assert len(d)==len(m)>0 and d[0]!=0 and d[-1]==0
    assert d.min()>=0 and d.max()<179334 and np.all(m<=1)
    return np.concatenate([np.array([0],dtype='<i8'),d[:-1]]),np.where(m,d,-1).astype('<i8')


def build(root,old,out):
    assert not out.exists()
    parent=read(old/'manifest.json')
    assert sha(old/'manifest.json')==(old/'SEALED.sha256').read_text().strip()
    out.mkdir(parents=True)
    pools={};pins={str(old/'manifest.json'):sha(old/'manifest.json'),str(Path(__file__).resolve()):sha(__file__)}
    for name,pool in parent['pools'].items():
        pools[name]=pool
        for shard in pool['shards']:
            dest=out/shard['path'];dest.mkdir(parents=True)
            for filename,digest in shard['files'].items():
                src=old/shard['path']/filename
                assert sha(src)==digest
                os.link(src,dest/filename)
    for name in ['assistant','general']:
        source=root/'build/stage1'/(name+'_replay_v1')/'corpus'
        origin=read(source.parent/'manifest.json')
        expected={'train.bin':origin['train_sha256'],'train.mask.bin':origin['mask_sha256'],
            'documents.jsonl':sha(source/'documents.jsonl') if name=='assistant' else origin['lineage_sha256']}
        if name=='assistant':
            accepted=source.parent/'accepted_documents.jsonl'
            assert sha(accepted)==origin['accepted_documents_sha256']
            pins[str(accepted)]=sha(accepted)
            a=[json.loads(l) for l in accepted.open()];b=[json.loads(l) for l in (source/'documents.jsonl').open()]
            assert len(a)==len(b)
            for original,derived in zip(a,b):assert all(original[k]==v for k,v in derived.items())
        for filename,digest in expected.items():
            assert sha(source/filename)==digest
            pins[str(source/filename)]=digest
        pins[str(source.parent/'manifest.json')]=sha(source.parent/'manifest.json')
        tokens=np.memmap(source/'train.bin',dtype='<u4',mode='r');mask=np.memmap(source/'train.mask.bin',dtype='u1',mode='r')
        assert len(tokens)==len(mask)
        groups=defaultdict(list);excluded=[];cursor=0;seen=set();all_targets=0
        for line,doc in enumerate(map(json.loads,(source/'documents.jsonl').open())):
            span=doc['output_token_span'] if name=='assistant' else [doc['output_start'],doc['output_end']]
            a,b=span;assert a==cursor and a<b;cursor=b
            d=tokens[a:b];m=mask[a:b]
            digest=hashlib.sha256(d.tobytes()).hexdigest()
            assert digest==doc['document_sha256'] and digest not in seen
            seen.add(digest);frame(d,m);all_targets+=int(m.sum())
            if name=='assistant':assert m[0]==m[-1]==0
            else:assert np.all(m==1)
            row=dict(source_offset=a,source_length=b-a,source_span=span,source_metadata_line=line,document_id=digest,
                original_document_sha256=digest,source_framing='original document including terminal EOT0',
                added_context='one leading existing BOS/EOT token 0, never a supervised extra token',split='train',supervised_targets=int(m.sum()))
            if b-a>8191:
                excluded.append({**row,'reason':'whole document exceeds the 8191 input-position reader limit; retained in original source'})
            else:groups[b-a].append(row)
        assert cursor==len(tokens) and len(seen)==origin['documents']
        write(out/(name+'.excluded.json'),excluded)
        shards=[];targets_kept=0
        for n,records in sorted(groups.items()):
            for part,start in enumerate(range(0,len(records),128)):
                rs=records[start:start+128];folder=out/name/f'N{n:04d}_{part:03d}';folder.mkdir(parents=True)
                x=np.empty((len(rs),n),dtype='<i8');y=np.empty((len(rs),1,n),dtype='<i8')
                for i,row in enumerate(rs):
                    a,b=row['source_span'];x[i],y[i,0]=frame(tokens[a:b],mask[a:b]);row['index']=i
                np.save(folder/'tokens.npy',x);np.save(folder/'targets.npy',y)
                (folder/'records.jsonl').write_text(''.join(json.dumps(row,sort_keys=True)+'\n' for row in rs))
                files={p.name:sha(p) for p in folder.iterdir()};kept=int(np.count_nonzero(y>=0));targets_kept+=kept
                shards.append(dict(path=str(folder.relative_to(out)),N=n,S=len(rs),K=0,supervised_targets=kept,files=files))
        pools[name]=dict(source=str(source),source_records=sum(len(rs) for rs in groups.values()),original_documents=len(seen),
            source_tokens=sum(n*len(rs) for n,rs in groups.items()),supervised_targets=targets_kept,shards=shards,
            excluded_documents=len(excluded),excluded_tokens=sum(r['source_length'] for r in excluded),
            excluded_targets=all_targets-targets_kept,excluded_ledger=name+'.excluded.json',excluded_sha256=sha(out/(name+'.excluded.json')),
            max_context=max(groups),source_manifest_sha256=sha(source.parent/'manifest.json'))
        print(name,pools[name]['source_records'],'whole docs;',len(excluded),'explicitly over limit',flush=True)
    m={**parent,'format':'tern-stage1-individual-whole-problems-v2','pools':pools,'source_pins':pins,
        'parent_manifest':str(old/'manifest.json'),'records':sum(p['source_records'] for p in pools.values()),
        'supervised_targets':sum(p['supervised_targets'] for p in pools.values()),
        'source_token_positions':sum(p['source_tokens'] for p in pools.values()),
        'language_replay':'Complete original documents independently framed with leading token0. Original first-token and EOT supervision preserved. See explicit over-limit ledgers.',
        'per_row':'Skills retain original BOS-first framing; replay adds token0 as context and retains every original document token as a potential target.'}
    assert sum(len(p['shards']) for p in pools.values())<=4096
    write(out/'manifest.json',m);(out/'SEALED.sha256').write_text(sha(out/'manifest.json')+'\n')
    verify(out)


def verify(out):
    m=read(out/'manifest.json');assert sha(out/'manifest.json')==(out/'SEALED.sha256').read_text().strip()
    for path,digest in m['source_pins'].items():assert sha(path)==digest,path
    counts={}
    for name in ['assistant','general']:
        p=m['pools'][name];source=Path(p['source']);t=np.memmap(source/'train.bin',dtype='<u4',mode='r');mask=np.memmap(source/'train.mask.bin',dtype='u1',mode='r')
        count=0;targets=0;spans=[]
        for s in p['shards']:
            folder=out/s['path']
            for filename,digest in s['files'].items():assert sha(folder/filename)==digest
            x=np.load(folder/'tokens.npy');y=np.load(folder/'targets.npy')
            for i,row in enumerate(map(json.loads,(folder/'records.jsonl').open())):
                a,b=row['source_span'];assert x[i,0]==0 and np.array_equal(x[i,1:],t[a:b-1])
                assert np.array_equal(y[i,0],np.where(mask[a:b],t[a:b].astype('<i8'),-1))
                assert len(x[i])==b-a;count+=1;targets+=int(np.count_nonzero(y[i,0]>=0));spans.append([a,b])
        excluded=read(out/p['excluded_ledger']);assert sha(out/p['excluded_ledger'])==p['excluded_sha256']
        spans+= [r['source_span'] for r in excluded];spans.sort();cursor=0
        for a,b in spans:assert a==cursor;cursor=b
        assert cursor==len(t) and count==p['source_records'] and targets==p['supervised_targets']
        counts[name]=dict(verified_records=count,targets=targets,explicit_exclusions=len(excluded))
    write(out/'replay_verification.json',dict(passed=True,pools=counts,framing='Every original token/mask compared independently; source spans plus exclusion ledger cover entire input exactly'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('old',type=Path);p.add_argument('output',type=Path);a=p.parse_args();build(a.root,a.old,a.output)
