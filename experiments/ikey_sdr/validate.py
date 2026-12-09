"""Validate extraction against normal MLX forward calls and upstream token rules."""
import argparse
import json
from pathlib import Path
import numpy as np
from .prepare import LAYERS,load_model,prefix,guard,write_json


def validate_loaded(out,which,model,tok):
    import mlx.core as mx
    import mlx.nn as nn
    from .facts import forward,encode_facts,load_facts
    from . import prepare
    prepare._last_guard=0
    guard()
    layer=LAYERS[which]
    data=json.loads((out/'data.json').read_text())['groups']['test']
    # Different batches, every position, plus position-selection and serialization.
    cases=[]
    for selected in ([0],[1,2,3],[31,129],list(range(16))):
        guard()
        ids=[data['rows'][i]['ids'] for i in selected]
        box=[]; original=model.model.layers[layer-1]
        class Tap(nn.Module):
            def __init__(self,block):
                super().__init__();self.block=block
            def __call__(self,*args,**kwargs):
                h=self.block(*args,**kwargs);box.append(h);return h
        try:
            model.model.layers[layer-1]=Tap(original)
            logits=model(mx.array(ids))
            mx.eval(logits)
            reference=np.asarray(box[0].astype(mx.float32))
            expected_logits=np.asarray(logits[:,-1].astype(mx.float32))
        finally:
            model.model.layers[layer-1]=original
        h=prefix(model,ids,layer);mx.eval(h)
        extracted=np.asarray(h.astype(mx.float32))
        custom_h,custom_logits=forward(model,ids,layer=layer)
        from .paged import suffix
        original_layers=model.model.layers
        try:
            model.model.layers=original_layers[layer:]
            split_logits=suffix(model,extracted,dtype=str(h.dtype).split('.')[-1],normal=True)
        finally:
            model.model.layers=original_layers
        split_error=float(np.max(np.abs(split_logits-expected_logits)))
        assert split_error==0,split_error
        _,identity_logits=forward(model,ids,layer=layer,patch=reference[:,7],positions=[7]*len(ids))
        identity_error=float(np.max(np.abs(identity_logits-custom_logits)))
        assert identity_error==0, identity_error
        saved=np.load(out/f'{which}_test.npy',mmap_mode='r')
        selected_saved=np.concatenate([saved[i*8:(i+1)*8] for i in selected])
        selected_ref=np.concatenate([reference[j,data['positions'][i]] for j,i in enumerate(selected)]).astype(np.float16)
        metric=dict(batch=len(ids),positions=len(ids)*48,layer=layer,
                    identity_patch_logits_max_abs=identity_error,
                    split_vs_full_logits_max_abs=split_error,
                    prefix_max_abs=float(np.max(np.abs(reference-extracted))),
                    custom_forward_hidden_max_abs=float(np.max(np.abs(reference-custom_h))),
                    logits_max_abs=float(np.max(np.abs(expected_logits-custom_logits))),
                    logits_top1_equal=bool(np.all(expected_logits.argmax(1)==custom_logits.argmax(1))),
                    saved_states_max_abs=float(np.max(np.abs(selected_saved.astype(np.float32)-selected_ref.astype(np.float32)))),
                    saved_relative_l2=float(np.linalg.norm(selected_saved.astype(np.float32)-selected_ref.astype(np.float32))/np.linalg.norm(selected_ref.astype(np.float32))))
        if metric['prefix_max_abs']!=0 or metric['custom_forward_hidden_max_abs']!=0:
            raise AssertionError(metric)
        # Different batch sizes can choose different quantized kernels. Measure
        # saved-vs-current drift rather than incorrectly demanding bit identity.
        if not metric['logits_top1_equal'] or metric['logits_max_abs']>.25:
            raise AssertionError(metric)
        if len(ids)==16: assert metric['saved_states_max_abs']==0,metric
        cases.append(metric)
        del logits,h,box,reference,custom_h,saved
        mx.clear_cache()
    plain=getattr(tok,'_tokenizer',tok)
    start=plain.bos_token_id if plain.bos_token_id is not None else plain.eos_token_id
    assert all(r['ids'][0]==start for r in data['rows'])
    assert all(0 not in pos and all(1<=p<48 for p in pos) for pos in data['positions'])
    # Compare our subject offset arithmetic to iKey's public encode_name rule.
    rows=encode_facts(tok,load_facts(out))
    for row in rows:
        enc=plain(row['prompt'],return_offsets_mapping=True,add_special_tokens=False)
        pos=max((i for i,(a,b) in enumerate(enc['offset_mapping']) if b>a and a<row['end']),default=-1)+1
        assert row['pos']==pos and row['ids']==[start]+enc['input_ids']
    result=dict(model=which,layer=layer,cases=cases,subject_positions_checked=len(rows),
                start_token=start,excluded_start_position=True,scope='same-checkpoint normal MLX forward; not PyTorch numerical parity')
    write_json(out/f'{which}_extraction_validation.json',result)
    print('Extraction validated:',result,flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--model',choices=['a','b'],required=True)
    a=p.parse_args();model,tok=load_model(a.model,a.out);validate_loaded(a.out,a.model,model,tok)
