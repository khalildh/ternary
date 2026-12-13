"""Exact prefix/suffix execution without keeping all 14B weights resident.

The entire sequence's residual states are retained; suffix attention can still
read every earlier position. No layers, tokens, heads or state dimensions are
removed. Float32 cache arrays preserve the checkpoint's activation dtype.
"""
import argparse
import gc
import json
from pathlib import Path
import numpy as np
from .prepare import load_model,prefix,LAYERS,guard,write_json
from .facts import encode_facts,load_facts


def suffix(model,hidden,patch=None,positions=None,dtype='float16',normal=False):
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    h=mx.array(hidden,dtype=getattr(mx,dtype))
    if patch is not None:
        h[mx.arange(h.shape[0]),mx.array(positions)]=mx.array(patch).astype(h.dtype)
    if normal:
        logits=model(mx.zeros(h.shape[:2],dtype=mx.int32),input_embeddings=h)[:,-1]
    else:
        mask=create_attention_mask(h,None)
        for block in model.model.layers:
            h=block(h,mask=mask,cache=None)
        h=model.model.norm(h[:,-1:])
        logits=(model.model.embed_tokens.as_linear(h) if model.args.tie_word_embeddings else model.lm_head(h))[:,0]
    mx.eval(logits)
    return np.asarray(logits.astype(mx.float32))


def validate_prefix(out,model,tok):
    import mlx.core as mx
    import mlx.nn as nn
    data=json.loads((out/'data.json').read_text())['groups']['test']
    layer=LAYERS['b'];cases=[]
    for selected in ([0],[1,2,3],[31,129],list(range(16))):
        ids=[data['rows'][i]['ids'] for i in selected]
        box=[];original=model.model.layers[layer-1]
        class Tap(nn.Module):
            def __init__(self,block):super().__init__();self.block=block
            def __call__(self,*a,**kw):
                h=self.block(*a,**kw);box.append(h);return h
        try:
            model.model.layers[layer-1]=Tap(original)
            result=model.model(mx.array(ids));mx.eval(result)
            ref=np.asarray(box[0].astype(mx.float32))
        finally:model.model.layers[layer-1]=original
        h=prefix(model,ids,layer);mx.eval(h);value=np.asarray(h.astype(mx.float32))
        saved=np.load(out/'b_test.npy',mmap_mode='r')
        disk=np.concatenate([saved[i*8:(i+1)*8] for i in selected]).astype(np.float32)
        fresh=np.concatenate([ref[j,data['positions'][i]] for j,i in enumerate(selected)]).astype(np.float16).astype(np.float32)
        error=float(np.max(np.abs(ref-value)))
        assert error==0,error
        cases.append(dict(batch=len(ids),positions=len(ids)*48,prefix_max_abs=error,saved_states_max_abs=float(np.max(np.abs(disk-fresh))),saved_relative_l2=float(np.linalg.norm(disk-fresh)/np.linalg.norm(fresh))))
        if len(ids)==16: assert cases[-1]['saved_states_max_abs']==0,cases[-1]
        if selected==[0]: np.save(out/'b_validation_prefix.npy',value)
        del h,ref,value,result,box
        mx.clear_cache()
    plain=tok._tokenizer;start=plain.bos_token_id if plain.bos_token_id is not None else plain.eos_token_id
    assert all(r['ids'][0]==start for r in data['rows'])
    rows=encode_facts(tok,load_facts(out))
    for r in rows:
        enc=plain(r['prompt'],return_offsets_mapping=True,add_special_tokens=False)
        pos=max((i for i,(a,b) in enumerate(enc['offset_mapping']) if b>a and a<r['end']),default=-1)+1
        assert pos==r['pos']
    return dict(model='b',layer=layer,cases=cases,subject_positions_checked=len(rows),start_token=start,
                excluded_start_position=True,scope='normal MLX prefix hook and normal MLX suffix API; full model not simultaneously resident')


def prepare_b(out):
    import mlx.core as mx
    if not (out/'b_prefix_meta.json').exists():
        model,tok=load_model('b',out,prefix_only=True)
        validation=validate_prefix(out,model,tok)
        rows=encode_facts(tok,load_facts(out));states=[None]*len(rows);dtype=None
        for length in sorted(set(len(r['ids']) for r in rows)):
            inds=[i for i,r in enumerate(rows) if len(r['ids'])==length]
            for c in range(0,len(inds),8):
                guard();sel=inds[c:c+8]
                h=prefix(model,[rows[i]['ids'] for i in sel],LAYERS['b']);mx.eval(h)
                dtype=str(h.dtype).split('.')[-1]
                hs=np.asarray(h.astype(mx.float32))
                for j,i in enumerate(sel):states[i]=hs[j].copy()
                del h,hs;mx.clear_cache()
        offsets=np.r_[0,np.cumsum([len(r['ids']) for r in rows])]
        np.save(out/'b_fact_prefix.npy',np.concatenate(states))
        np.save(out/'b_facts.npy',np.stack([h[r['pos']] for h,r in zip(states,rows)]).astype(np.float16))
        write_json(out/'b_prefix_meta.json',dict(offsets=offsets.tolist(),dtype=dtype,rows=rows,validation=validation))
        del model,states;gc.collect();mx.clear_cache()
    meta=json.loads((out/'b_prefix_meta.json').read_text());rows=meta['rows'];offsets=meta['offsets'];dtype=meta['dtype']
    h=np.load(out/'b_fact_prefix.npy',mmap_mode='r')
    model,tok=load_model('b',out,suffix_only=True)
    from . import prepare
    prepare._last_guard=0;guard()
    sample=np.load(out/'b_validation_prefix.npy')
    standard=suffix(model,sample,dtype=dtype,normal=True)
    custom=suffix(model,sample,dtype=dtype)
    identity=suffix(model,sample,patch=sample[:,7],positions=[7],dtype=dtype)
    validation=meta['validation']
    validation['suffix_logits_max_abs']=float(np.max(np.abs(standard-custom)))
    validation['suffix_logits_top1_equal']=bool(np.all(standard.argmax(1)==custom.argmax(1)))
    validation['identity_patch_logits_max_abs']=float(np.max(np.abs(custom-identity)))
    assert validation['suffix_logits_top1_equal'] and validation['suffix_logits_max_abs']<=.25,validation
    assert validation['identity_patch_logits_max_abs']==0,validation
    write_json(out/'b_extraction_validation.json',validation)
    print('B extraction validated:',validation,flush=True)
    for length in sorted(set(len(r['ids']) for r in rows)):
        inds=[i for i,r in enumerate(rows) if len(r['ids'])==length]
        for c in range(0,len(inds),8):
            guard();sel=inds[c:c+8]
            hidden=np.stack([h[offsets[i]:offsets[i+1]] for i in sel])
            logits=suffix(model,hidden,dtype=dtype)
            for j,i in enumerate(sel):
                rows[i]['top']=int(logits[j].argmax());rows[i]['known']=rows[i]['top']==rows[i]['first']
            mx.clear_cache()
    write_json(out/'b_facts.json',rows)
    print(f'B: {sum(r["known"] for r in rows)}/{len(rows)} first tokens correct',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    prepare_b(p.parse_args().out)
