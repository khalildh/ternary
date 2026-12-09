"""Source-model comparison with iKey's actual PyTorch capture hook (float32)."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--upstream',type=Path,required=True)
    args=p.parse_args();sys.path.insert(0,str(args.upstream))
    import torch
    from transformers import AutoConfig,AutoModelForCausalLM
    from huggingface_hub import snapshot_download
    from identifiable_key.models import capture
    from .prepare import MODELS,LAYERS,write_json,guard
    torch.set_num_threads(6)
    path=snapshot_download(MODELS['a'][0],revision=MODELS['a'][1],local_files_only=True,allow_patterns=['*.json','*.safetensors','*.txt'])
    cfg=AutoConfig.from_pretrained(path,local_files_only=True)
    # Instantiate only the prefix; later blocks cannot affect this block output.
    cfg.num_hidden_layers=LAYERS['a']
    model=AutoModelForCausalLM.from_pretrained(path,config=cfg,dtype=torch.float32,
        local_files_only=True,attn_implementation='eager').eval().requires_grad_(False)
    data=json.loads((args.out/'data.json').read_text())['groups']['test']
    indices=[0,1,31,129]
    ids=torch.tensor([data['rows'][i]['ids'] for i in indices])
    guard()
    with torch.inference_mode(),capture(model,LAYERS['a']) as box:
        model.model(input_ids=ids,use_cache=False)
        h=box['h'].cpu().numpy()
    actual=np.concatenate([h[j,data['positions'][i]] for j,i in enumerate(indices)])
    saved=np.load(args.out/'a_test.npy',mmap_mode='r')
    mlx=np.concatenate([saved[i*8:(i+1)*8] for i in indices]).astype(np.float32)
    cosine=np.sum(actual*mlx,axis=1)/(np.linalg.norm(actual,axis=1)*np.linalg.norm(mlx,axis=1))
    result=dict(model='a',states=len(actual),layer=LAYERS['a'],reference='iKey capture hook, PyTorch float32 eager',
                compared='MLX checkpoint bfloat16 execution, stored float16',
                mean_cosine=float(cosine.mean()),minimum_cosine=float(cosine.min()),
                relative_l2=float(np.linalg.norm(actual-mlx)/np.linalg.norm(actual)),max_abs=float(np.max(np.abs(actual-mlx))),
                bit_identical=bool(np.array_equal(actual,mlx)))
    write_json(args.out/'a_pytorch_comparison.json',result);print(result,flush=True)

if __name__=='__main__': main()
