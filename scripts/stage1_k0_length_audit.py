"""Read-only metadata/mask reference audit; no token/model/full-source hashing.

This informs a recipe choice, not source authentication or producer admission.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('skills',type=Path);p.add_argument('assistant',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    index=np.load(a.skills/'verified_records/index.npy',mmap_mode='r')
    mask=np.memmap(a.skills/'train.mask.bin',dtype=np.uint8,mode='r')
    exact=collections.Counter();families={};off=docs=long=0
    with (a.skills/'documents.jsonl').open() as stream:
        for position,line in enumerate(stream):
            row=json.loads(line)
            if row['split']!='train':continue
            _,q,nq,b,nb=map(int,index[position]);length=nq+4+nb;n=length-1
            g=families.setdefault(row['family'],dict(documents=0,min_N=n,max_N=n,policy_targets=0,
                proposed_grid_losses={str(k):dict(policy_targets=0,documents_all_policy_lost=0) for k in (16,32,64,128)}))
            g['documents']+=1;g['min_N']=min(g['min_N'],n);g['max_N']=max(g['max_N'],n)
            g['policy_targets']+=int(mask[off:off+length].sum())
            if n<=512:exact[n]+=1
            else:long+=1
            for width in (16,32,64,128):
                stop=n//width*width+1
                g['proposed_grid_losses'][str(width)]['policy_targets']+=int(mask[off+stop:off+length].sum())
                g['proposed_grid_losses'][str(width)]['documents_all_policy_lost']+=int(not mask[off+1:off+stop].any())
            docs+=1;off+=length
    if docs!=3000 or off!=len(mask):raise ValueError('native metadata/mask count differs')
    lengths=[];short=[];short_policy=0
    language_mask=np.memmap(a.assistant/'corpus/train.mask.bin',dtype=np.uint8,mode='r')
    with (a.assistant/'accepted_documents.jsonl').open() as stream:
        for line in stream:
            row=json.loads(line);lo,hi=row['output_token_span'];lengths.append(hi-lo)
            if hi-lo<257:short.append(hi-lo-1);short_policy+=int(language_mask[lo+1:hi].sum())
    language={}
    for n in (256,512):
        count=sum((length-1)//n+int((length-1)%n!=0) for length in lengths if length>=n+1)
        language[str(n)]=dict(short_documents=sum(length<n+1 for length in lengths),max_windows=count,
            records_per_shard=131072//n,max_shards=(count+131072//n-1)//(131072//n))
    total=len(exact)+1+len(set(short))+sum(v['max_shards'] for v in language.values())
    report=dict(version=1,kind='metadata-mask-only-k0-recipe-audit',source_authentication=False,full_source_hashes=False,
        token_arrays_read=False,model_loaded=False,gpu_executed=False,native_documents=docs,native_exact_N_counts=dict(sorted(exact.items())),
        native_short_exact_buckets=len(exact),native_long_documents=long,native_policy_targets=int(mask.sum()),families=families,
        assistant_documents=len(lengths),assistant_grid_end_bounds=language,assistant_short_documents=len(short),
        assistant_short_exact_N_counts=dict(sorted(collections.Counter(short).items())),assistant_short_policy_targets=short_policy,
        assistant_policy_targets=int(language_mask.sum()),
        collection_bucket_upper_bound=total,remaining_actor_reserve=256-total,
        recipe='whole exact-N native short and assistant<257; native long512 and assistant256/512 stride-plus-distinct-end',
        limits=['metadata/mask inspection only; no source inventory reauthentication or producer certificate'])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('native_documents','native_short_exact_buckets','native_long_documents',
        'native_policy_targets','assistant_documents','assistant_short_documents','collection_bucket_upper_bound','remaining_actor_reserve')}))


if __name__=='__main__':main()
