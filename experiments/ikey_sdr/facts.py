"""CounterFact subject-state patches, evaluated through the complete MLX model."""
import json
import random
import urllib.request
from pathlib import Path
import numpy as np


def load_facts(out,n=1024):
    path=out/'counterfact.json'
    if not path.exists():
        urllib.request.urlretrieve('https://rome.baulab.info/data/dsets/counterfact.json',path)
    records=sorted(json.loads(path.read_text()),key=lambda r:r['case_id'])
    random.Random(0).shuffle(records)
    rows=[]
    seen=set()
    for r in records:
        rw=r['requested_rewrite']; template=rw['prompt']; subject=rw['subject']
        if template.count('{}')!=1 or template.endswith('{}') or subject in seen: continue
        seen.add(subject)
        rows.append(dict(id=r['case_id'],prompt=template.replace('{}',subject),subject=subject,
                         relation=rw['relation_id'],end=template.index('{}')+len(subject),answer=rw['target_true']['str']))
        if len(rows)==n: break
    return rows


def encode_facts(tok,rows):
    if not callable(tok):
        tok = tok._tokenizer
    start_token=getattr(tok,'bos_token_id',None)
    if start_token is None: start_token=tok.eos_token_id
    result=[]
    for r in rows:
        enc=tok(r['prompt'],add_special_tokens=False,return_offsets_mapping=True)
        ids=enc['input_ids']; offsets=enc['offset_mapping']
        full=tok.encode(r['prompt']+' '+r['answer'],add_special_tokens=False)
        pos=[i+1 for i,(start,end) in enumerate(offsets) if end>start and start<r['end']]
        if len(full)<=len(ids) or full[:len(ids)]!=ids or not pos or pos[-1]>=len(ids): continue
        result.append(dict(**r,ids=[start_token]+ids,pos=pos[-1],first=full[len(ids)]))
    return result


def forward(model,ids,layer=9,patch=None,positions=None):
    import mlx.core as mx
    from mlx_lm.models.base import create_attention_mask
    h=model.model.embed_tokens(mx.array(ids))
    mask=create_attention_mask(h,None)
    state=None
    for i,block in enumerate(model.model.layers,1):
        h=block(h,mask=mask,cache=None)
        if i==layer:
            state=h
            if patch is not None:
                h=mx.array(h)
                h[mx.arange(h.shape[0]),mx.array(positions)]=mx.array(patch).astype(h.dtype)
    h=model.model.norm(h[:,-1:])
    logits=(model.model.embed_tokens.as_linear(h) if model.args.tie_word_embeddings else model.lm_head(h))[:,0].astype(mx.float32)
    mx.eval(state,logits)
    return np.asarray(state.astype(mx.float32)),np.asarray(logits)


def extract_facts(out,which,model,tok):
    from .prepare import guard,write_json,LAYERS
    import mlx.core as mx
    from .validate import validate_loaded
    if not (out/f'{which}_extraction_validation.json').exists():
        validate_loaded(out,which,model,tok)
    rows=encode_facts(tok,load_facts(out))
    states=np.empty((len(rows),model.args.hidden_size),np.float16)
    # Group identical lengths: no padding changes or position ambiguity.
    for length in sorted(set(len(r['ids']) for r in rows)):
        inds=[i for i,r in enumerate(rows) if len(r['ids'])==length]
        for start in range(0,len(inds),8):
            guard(); sel=inds[start:start+8]
            h,logits=forward(model,[rows[i]['ids'] for i in sel],layer=LAYERS[which])
            for j,i in enumerate(sel):
                states[i]=h[j,rows[i]['pos']]
                rows[i]['top']=int(logits[j].argmax())
                rows[i]['known']=rows[i]['top']==rows[i]['first']
            mx.clear_cache()
    np.save(out/f'{which}_facts.npy',states)
    write_json(out/f'{which}_facts.json',rows)
    print(f'{which}: {sum(r["known"] for r in rows)}/{len(rows)} facts known',flush=True)
