"""Real-model patching with continuous/binary/trit retrieval and edit controls."""
import argparse
import json
from pathlib import Path
import numpy as np
from .prepare import load_model,guard,write_json,LAYERS
from .facts import forward
from .evaluate import load_spaces
from .sdr import Encoder,unit,overlap,pack_active_indices,packed_index_overlap


def log_probs(logits):
    m=logits.max(-1,keepdims=True)
    return logits-m-np.log(np.exp(logits-m).sum(-1,keepdims=True))


def run(out,width=2048,active=40,packed=False,tag=None,signed=False):
    import mlx.core as mx
    m,ax,mapped,concept=load_spaces(out)
    ra=json.loads((out/'a_facts.json').read_text()); rb=json.loads((out/'b_facts.json').read_text())
    ia={r['id']:i for i,r in enumerate(ra)}
    keep=[j for j,r in enumerate(rb) if r['id'] in ia]
    rows=[rb[j] for j in keep]
    ha=np.load(out/'a_facts.npy').astype(np.float32)[[ia[r['id']] for r in rows]]
    hb=np.load(out/'b_facts.npy').astype(np.float32)[keep]
    aligned=mapped(ha); a,b=concept(aligned),concept(hb)
    known=np.array([r['known'] and ra[ia[r['id']]]['known'] for r in rows])
    rng=np.random.default_rng(112)
    swaps=[]
    for recipient in rng.permutation(len(rows)):
        choices=[i for i,r in enumerate(rows) if r['relation']==rows[recipient]['relation'] and r['first']!=rows[recipient]['first']]
        if choices: swaps.append((int(rng.choice(choices)),int(recipient)))
    uniform=swaps[:128]
    eligible=[]
    for recipient in rng.permutation(np.flatnonzero(known)):
        choices=[i for i,r in enumerate(rows) if known[i] and r['relation']==rows[recipient]['relation'] and r['first']!=rows[recipient]['first']]
        if choices: eligible.append((int(rng.choice(choices)),int(recipient)))
    swaps=list(dict.fromkeys(uniform+eligible[:64]))
    from .trits import TritEncoder,pack_trits,trit_overlap
    enc=(TritEncoder if signed else Encoder)(bits=width,k=active)
    gallery=enc.encode(a)
    # Fixed noisy query in B; the dictionary stores clean A vectors, explicitly.
    query=b+0.25*rng.standard_normal(b.shape).astype(np.float32)
    query_codes=enc.encode(query)
    if packed or signed:
        pack=pack_trits if signed else pack_active_indices
        score=trit_overlap if signed else packed_index_overlap
        pg,w,k=pack(gallery);pq,_,_=pack(query_codes)
        scores=score(pq,pg,w,k)
    else:
        scores=overlap(query_codes,gallery)
    # Random tie break seeded independently of identity; do not pick first row.
    retrieval=np.array([rng.choice(np.flatnonzero(s==s.max())) for s in scores])
    continuous=(unit(query)@unit(a).T).argmax(1)
    donor=np.array([s[0] for s in swaps]); recipient=np.array([s[1] for s in swaps])
    want=np.array([rows[i]['first'] for i in donor]); orig=np.array([rows[i]['first'] for i in recipient])
    cr=b[recipient]; bits=enc.encode(cr)
    edited=bits.copy()
    strength=cr@enc.projection
    cleared=max(1,active//5)
    delete=np.argsort(-np.abs(strength) if signed else -strength,axis=1,kind='stable')[:,:cleared]
    np.put_along_axis(edited,delete,False,axis=1)
    norms=np.linalg.norm(cr,axis=1,keepdims=True)
    delta=(enc.backproject(edited)-enc.backproject(bits))*norms
    hdelta=delta@ax['inverse']
    random_delta=rng.standard_normal(hdelta.shape).astype(np.float32)
    random_delta=unit(random_delta)*np.linalg.norm(hdelta,axis=1,keepdims=True)
    # Compare one genuine ICA coordinate ablation; expansion bits are mixed directions.
    ablate=np.zeros_like(cr); largest=np.argmax(np.abs(cr),axis=1)
    ablate[np.arange(len(cr)),largest]=-cr[np.arange(len(cr)),largest]
    patches={
        'no_patch':None,
        'identity_patch':hb[recipient],
        'oracle_within_b':hb[donor],
        'oracle_mapped_a':aligned[donor],
        'continuous_retrieved_a':aligned[continuous[donor]],
        'sdr_retrieved_a':aligned[retrieval[donor]],
        'random_a_control':aligned[rng.integers(0,len(aligned),len(swaps))],
        'ica_128_donor_delta':hb[recipient]+(a[donor]-cr)@ax['inverse'],
        'sdr_backproject_donor_delta':hb[recipient]+(enc.backproject(enc.encode(a[donor]))*norms-cr)@ax['inverse'],
        'clear_eight_bits':hb[recipient]+hdelta,
        'random_equal_norm_delta':hb[recipient]+random_delta,
        'clear_eight_rescue':hb[recipient]+hdelta-hdelta,
        'ica_coordinate_ablation':hb[recipient]+ablate@ax['inverse'],
        'ica_coordinate_rescue':hb[recipient]+ablate@ax['inverse']-ablate@ax['inverse'],
    }
    clear_name='clear_eight' if cleared==8 else f'clear_{cleared}'
    if cleared!=8:
        patches[clear_name+'_bits']=patches.pop('clear_eight_bits')
        patches[clear_name+'_rescue']=patches.pop('clear_eight_rescue')
    if signed:
        patches={name.replace('sdr_','trit_').replace('_bits','_trits'):value for name,value in patches.items()}
    if signed and tag is None:tag=f'trits_{width}_{active}'
    stem='interventions' if tag is None else f'interventions_{tag}'
    from .paged import suffix
    meta=json.loads((out/'b_prefix_meta.json').read_text())
    offsets=meta['offsets'];prefix_states=np.load(out/'b_fact_prefix.npy',mmap_mode='r')
    model,tok=load_model('b',out,suffix_only=True)
    output={}; baseline=None
    for name,patch in patches.items():
        tops=np.empty(len(swaps),int); target_lp=np.empty(len(swaps)); orig_lp=np.empty(len(swaps)); kl=np.zeros(len(swaps))
        base_log=[]
        for j,(_,rec) in enumerate(swaps):
            guard()
            row=rows[rec]
            original_index=keep[rec]
            hidden=np.asarray(prefix_states[offsets[original_index]:offsets[original_index+1]])[None]
            logits=suffix(model,hidden,patch=None if patch is None else patch[j:j+1],positions=[row['pos']],dtype=meta['dtype'])
            lp=log_probs(logits)[0]
            tops[j]=int(lp.argmax()); target_lp[j]=float(lp[want[j]]); orig_lp[j]=float(lp[orig[j]])
            if name=='no_patch': base_log.append(lp)
            else:
                bl=baseline[j]
                kl[j]=max(0,float(np.sum(np.exp(bl)*(bl-lp))))
            mx.clear_cache()
        if name=='no_patch': baseline=base_log
        idx=np.array([known[d] and known[r] for d,r in swaps])
        uniform_idx=np.array([pair in uniform for pair in swaps])
        def stats(sel):
            return dict(n=int(sel.sum()),donor_first_token_top1=float(np.mean(tops[sel]==want[sel])) if sel.any() else None,
                        recipient_first_token_top1=float(np.mean(tops[sel]==orig[sel])) if sel.any() else None,
                        donor_log_probability=float(target_lp[sel].mean()) if sel.any() else None,
                        mean_kl_from_original=float(kl[sel].mean()) if sel.any() else None)
        output[name]=dict(uniform=stats(uniform_idx),jointly_known=stats(idx))
        write_json(out/f'{stem}_partial.json',output)
        print(name,output[name],flush=True)
    packed_bytes=(((width-1).bit_length()+int(signed))*active+7)//8
    write_json(out/f'{stem}.json',dict(model='b',bits=width,active=active,signed_trits=signed,
        packed_bytes_per_code=packed_bytes if packed or signed else None,cleared_bits=cleared,packed_indices=packed or signed,
        layer=LAYERS['b'],query_noise_std=.25,candidate_facts=len(rows),
        known_in_b=sum(r['known'] for r in rows),jointly_known_facts=int(known.sum()),swaps=len(swaps),
        continuous_retrieval_accuracy=float(np.mean(continuous==np.arange(len(rows)))),
        sdr_retrieval_accuracy=float(np.mean(retrieval==np.arange(len(rows)))),
        code_kind='trits' if signed else 'bits',
        retrieval_tie_fraction=float(np.mean((scores==scores.max(1,keepdims=True)).sum(1)>1)),
        bit_edit_effective_ica_coordinates=float(np.mean(np.sum(delta**2,axis=1)**2/np.maximum(np.sum(delta**4,axis=1),1e-20))),
        methods=output,swap_ids=[[rows[d]['id'],rows[r]['id']] for d,r in swaps]))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bits',type=int,default=2048);p.add_argument('--active',type=int,default=40)
    p.add_argument('--packed-indices',action='store_true');p.add_argument('--tag');p.add_argument('--trits',action='store_true')
    args=p.parse_args();run(args.out,args.bits,args.active,args.packed_indices,args.tag,args.trits)
