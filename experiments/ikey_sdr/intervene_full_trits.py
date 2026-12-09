"""Full 5120-D recipient-space compression and real-model factual transfer."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import numpy as np
from .evaluate import load_spaces
from .prepare import load_model,guard,write_json,LAYERS
from .intervene import log_probs
from .paged import suffix
from .trits import TritEncoder
from .full_trit_codec import compress_full


def run(out,emeans=False,joint=False):
    if joint:emeans=True
    import mlx.core as mx
    m,ax,mapped,concept=load_spaces(out)
    ra=json.loads((out/'a_facts.json').read_text());rb=json.loads((out/'b_facts.json').read_text())
    ia={r['id']:i for i,r in enumerate(ra)}
    keep=[j for j,r in enumerate(rb) if r['id'] in ia];rows=[rb[j] for j in keep]
    ha=np.load(out/'a_facts.npy').astype(np.float32)[[ia[r['id']] for r in rows]]
    hb=np.load(out/'b_facts.npy').astype(np.float32)[keep];aligned=mapped(ha)
    known=np.array([r['known'] and ra[ia[r['id']]]['known'] for r in rows])
    # Reproduce the original predetermined swap selection, with no new selection.
    rng=np.random.default_rng(112);swaps=[]
    for recipient in rng.permutation(len(rows)):
        choices=[i for i,r in enumerate(rows) if r['relation']==rows[recipient]['relation'] and r['first']!=rows[recipient]['first']]
        if choices:swaps.append((int(rng.choice(choices)),int(recipient)))
    uniform=swaps[:128];eligible=[]
    for recipient in rng.permutation(np.flatnonzero(known)):
        choices=[i for i,r in enumerate(rows) if known[i] and r['relation']==rows[recipient]['relation'] and r['first']!=rows[recipient]['first']]
        if choices:eligible.append((int(rng.choice(choices)),int(recipient)))
    swaps=list(dict.fromkeys(uniform+eligible[:64]))
    donor=np.array([d for d,r in swaps]);recipient=np.array([r for d,r in swaps])
    ids=[[rows[d]['id'],rows[r]['id']] for d,r in swaps]
    previous=json.loads((out/'interventions_trits_8192_160.json').read_text())
    assert ids==previous['swap_ids']
    a,b=concept(aligned),concept(hb);cr=b[recipient]
    enc128=TritEncoder(bits=8192,k=160)
    patches=dict(no_patch=None,identity_patch=hb[recipient],oracle_within_b=hb[donor],
        oracle_mapped_a=aligned[donor],
        ica_128_donor_delta=hb[recipient]+(a[donor]-cr)@ax['inverse'],
        ica_trits_160=hb[recipient]+(enc128.backproject(enc128.encode(a[donor]))*np.linalg.norm(cr,axis=1,keepdims=True)-cr)@ax['inverse'])
    # Fitting-cloud mean, fixed before all CounterFact evaluations. No ICA truncation.
    mean=m['muB'].astype(np.float32)
    enc=TritEncoder(width=hb.shape[1],bits=8192,k=160,seed=41)
    compression={}
    codebook_stem='emeans_joint' if joint else 'emeans'
    code_prefix=codebook_stem+'_trits' if emeans else 'full_trits'
    result_stem='interventions_'+code_prefix
    if emeans:
        from .emeans_codec import compress_emeans
        from .fit_emeans import assign_centroids
        centers=np.load(out/f'{codebook_stem}_centroids.npy')
        fit_info=json.loads((out/f'{codebook_stem}_fit.json').read_text())
        assert hashlib.sha256((out/f'{codebook_stem}_centroids.npy').read_bytes()).hexdigest()==fit_info['centroid_file_sha256']
        ib,_=assign_centroids(hb,centers);ia_code,_=assign_centroids(aligned,centers)
        patches['emeans_only_donor_b']=centers[ib[donor]]
        patches['emeans_only_donor_a']=centers[ia_code[donor]]
        patches['emeans_only_self_b']=centers[ib[recipient]]
    for k in (160,640,1280):
        guard();enc.k=k
        decoded={}
        for label,values in (('native_b',hb),('mapped_a',aligned)):
            if emeans:
                code_ids,payload,norms,reconstructed,metrics=compress_emeans(values,centers,enc,mean)
            else:
                payload,norms,reconstructed,metrics=compress_full(values,mean,enc)
            decoded[label]=reconstructed;compression[f'{label}_{k}']=metrics
            # Actual compressed files are retained locally; never store clean rows in this format.
            stem=out/f'{code_prefix}_{label}_{k}'
            payload.tofile(str(stem)+'.indices');norms.tofile(str(stem)+'.norms')
            metrics['payload_sha256']=hashlib.sha256(payload.tobytes()).hexdigest()
            metrics['norms_sha256']=hashlib.sha256(norms.tobytes()).hexdigest()
            if emeans:
                code_ids.tofile(str(stem)+'.centroids')
                metrics['centroid_ids_sha256']=hashlib.sha256(code_ids.tobytes()).hexdigest()
        patches[f'{code_prefix}_{k}_donor_b']=decoded['native_b'][donor]
        patches[f'{code_prefix}_{k}_donor_a']=decoded['mapped_a'][donor]
        patches[f'{code_prefix}_{k}_self_b']=decoded['native_b'][recipient]
        print('compressed',k,compression[f'native_b_{k}'],flush=True)
    # Equal-magnitude random corruption checks whether reconstruction errors are special.
    for k in (160,1280):
        err=patches[f'{code_prefix}_{k}_self_b']-hb[recipient]
        noise=np.random.default_rng(311+k).standard_normal(err.shape).astype(np.float32)
        noise*=np.linalg.norm(err,axis=1,keepdims=True)/np.linalg.norm(noise,axis=1,keepdims=True)
        patches[f'random_error_{k}_self_b']=hb[recipient]+noise
    patches[code_prefix+'_rescue']=hb[recipient].copy()
    del enc,enc128,decoded,ha,a,b,ax,m,payload,reconstructed
    gc.collect();mx.clear_cache()
    meta=json.loads((out/'b_prefix_meta.json').read_text());offsets=meta['offsets']
    prefix=np.load(out/'b_fact_prefix.npy',mmap_mode='r')
    model,tok=load_model('b',out,suffix_only=True)
    want=np.array([rows[i]['first'] for i in donor]);orig=np.array([rows[i]['first'] for i in recipient])
    jointly=np.array([known[d] and known[r] for d,r in swaps]);uniform_mask=np.array([pair in uniform for pair in swaps])
    result=dict(model='b',layer=LAYERS['b'],input_dimensions=hb.shape[1],projection_width=8192,
        active_counts=[160,640,1280],storage_matched=False,projection_seed=41,
        centering='fixed B fitting-cloud mean from alignment.npz; no test fitting',
        decoding='normalized sum of packed signed projection columns times stored float32 donor norm, plus mean',
        dictionary_used_to_decode=emeans,compression=compression,swap_ids=ids,methods={})
    if emeans:
        result.update(emeans_fit=fit_info,dictionary_kind='learned training centroids; no held-out activation dictionary',
            centering='nearest e-means centroid fitted on native B and mapped A training states' if joint else 'nearest e-means centroid fitted on B training states',
            decoding='stored centroid ID selects prototype; add packed sparse-trit residual scaled by its stored float32 norm')
    baseline=None
    for name,patch in patches.items():
        tops=[];target_lp=[];kl=[];base_log=[]
        for j,(_,rec) in enumerate(swaps):
            guard();original_index=keep[rec];row=rows[rec]
            hidden=np.asarray(prefix[offsets[original_index]:offsets[original_index+1]])[None]
            lp=log_probs(suffix(model,hidden,patch=None if patch is None else patch[j:j+1],positions=[row['pos']],dtype=meta['dtype']))[0]
            tops.append(int(lp.argmax()));target_lp.append(float(lp[want[j]]))
            if name=='no_patch':base_log.append(lp);kl.append(0.)
            else:kl.append(max(0.,float(np.sum(np.exp(baseline[j])*(baseline[j]-lp)))))
            mx.clear_cache()
        if name=='no_patch':baseline=base_log
        tops=np.asarray(tops);target_lp=np.asarray(target_lp);kl=np.asarray(kl)
        def stats(sel):
            return dict(n=int(sel.sum()),donor_first_token_top1=float(np.mean(tops[sel]==want[sel])),
                recipient_first_token_top1=float(np.mean(tops[sel]==orig[sel])),
                donor_log_probability=float(target_lp[sel].mean()),mean_kl_from_original=float(kl[sel].mean()),
                output_top1_retention=float(np.mean(tops[sel]==np.argmax(np.stack(baseline)[sel],axis=1))))
        result['methods'][name]=dict(uniform=stats(uniform_mask),jointly_known=stats(jointly),
            per_swap=dict(top=tops.tolist(),donor_correct=(tops==want).tolist(),recipient_correct=(tops==orig).tolist(),kl=kl.tolist()))
        write_json(out/f'{result_stem}_partial.json',result)
        print(name,result['methods'][name]['jointly_known'],flush=True)
    for name in ('no_patch','identity_patch','oracle_within_b','oracle_mapped_a','ica_128_donor_delta','ica_trits_160'):
        old='trit_backproject_donor_delta' if name=='ica_trits_160' else name
        for subset in ('uniform','jointly_known'):
            for field,value in previous['methods'][old][subset].items():
                assert result['methods'][name][subset][field]==value,(name,subset,field)
    result['previous_controls_exact']=True
    assert result['methods'][code_prefix+'_rescue']['jointly_known']['mean_kl_from_original']==0
    write_json(out/f'{result_stem}.json',result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--emeans',action='store_true')
    p.add_argument('--emeans-joint',action='store_true')
    args=p.parse_args();run(args.out,args.emeans,args.emeans_joint)
