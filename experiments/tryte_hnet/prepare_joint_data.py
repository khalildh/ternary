"""CPU-only, pinned larger mixed-frontend corpus with complete skill windows.

Reference force schedules annotate provenance independently of training masks.
The native converter and independent piece/frame audit validate representation.
No model, native tool dispatch, optimizer, GPU or held-out selection runs here.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.stage1_annotate_mixed_graph import annotate
from experiments.tryte_hnet.prepare_mixed import pieces,sha,verify


def extract(step,tokens,masks,out,documents,maximum_symbols=None,excluded_prompts=()):
    ids=np.memmap(tokens,dtype=np.uint32,mode='r');weights=np.memmap(masks,dtype=np.int8,mode='r')
    if len(ids)!=len(weights):raise ValueError('source mask length mismatch')
    table=pieces(step/'tokenizer.json');controls=np.zeros(len(table),np.int8)
    tok=json.loads((step/'tokenizer.json').read_text())
    for t in tok.get('added_tokens',[]):
        if t.get('special'):controls[t['id']]=1
    selected=[];rejected=0;scanned=0;duplicate=0;seen=set(excluded_prompts);selected_prompts=[]
    # Graph corpus is20M IDs; this memmap boundary scan materializes only indices.
    starts=np.flatnonzero(ids==0)
    for begin,end in zip(starts[:-1],starts[1:]):
        begin,end=int(begin),int(end);doc=ids[begin:end]
        if len(selected)>=documents:break
        scanned+=1
        if len(doc)<5 or doc[1]!=2:raise ValueError('graph chat header differs')
        stops=np.flatnonzero(doc==4)
        if not len(stops) or doc[int(stops[0])+1]!=3:raise ValueError('graph explicit prompt boundary differs')
        prompt_end=int(stops[0])+2
        prompt_hash=hashlib.sha256(np.asarray(doc[:prompt_end],np.int64).tobytes()).hexdigest()
        if prompt_hash in seen:duplicate+=1;continue
        # Conservative complete-window bound: all post-prompt IDs are framed.
        # Idle prose may later shorten or lengthen in exact annotation; checked
        # again after native conversion before publishing a training dataset.
        estimated=5*(len(doc)-(prompt_end-4))+sum(len(table[int(t)]) for t in doc[2:prompt_end-2])
        if maximum_symbols is not None and estimated>maximum_symbols:
            rejected+=1;continue
        selected.append((begin,end))
        seen.add(prompt_hash);selected_prompts.append(prompt_hash)
    if len(selected)!=documents:raise ValueError(f'only {len(selected)} complete bounded documents')
    out.mkdir(parents=True,exist_ok=False)
    lens=[end-begin for begin,end in selected];offset=np.cumsum([0,*lens])
    flat=np.concatenate([ids[b:e] for b,e in selected]).astype(np.int64)
    loss=np.concatenate([weights[b:e] for b,e in selected])
    rows=np.zeros((len(selected),6),np.int64);rows[:,:2]=np.stack([offset[:-1],offset[1:]],axis=1)
    for name,value in [('legacy_ids',flat),('legacy_mask',loss),('documents',rows),('controls',controls)]:
        np.save(out/(name+'.npy'),value)
    report=dict(format='mixed-joint-source-v1',tokens=str(tokens),masks=str(masks),
        tokens_sha256=sha(tokens),masks_sha256=sha(masks),source_intervals=selected,
        selected_documents=len(selected),scanned_documents=scanned,rejected_length=rejected,
        rejected_duplicate_prompt=duplicate,prompt_sha256=selected_prompts,
        conservative_maximum_symbols=maximum_symbols,tokenizer_sha256=sha(step/'tokenizer.json'))
    (out/'source.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def convert(step,legacy,annotations,out):
    annotation=annotate(step,legacy,annotations)
    binary=ROOT/'build/tryte_hnet_mixed_data'
    command=[str(binary),str(step/'tokenizer.json'),str(legacy),str(annotations),str(out)]
    p=subprocess.run(command,cwd=ROOT,env=os.environ,capture_output=True,text=True,timeout=300)
    if p.returncode:raise RuntimeError(p.stdout+p.stderr)
    results=verify(legacy,annotations,out,step/'tokenizer.json')
    report=dict(format='tryte-mixed-data-v1',source=str(legacy),annotation_manifest_sha256=sha(annotations/'manifest.json'),
        command=command,binary_sha256=sha(binary),verification=results,
        source_sha256=sha(Path(__file__)),output_sha256={p.name:sha(p) for p in sorted(out.glob('*.npy'))})
    (out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('step',type=Path);p.add_argument('graph_source',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--train-documents',type=int,default=2048);p.add_argument('--valid-documents',type=int,default=128)
    a=p.parse_args()
    if os.environ.get('TERN_NO_GPU')!='1':raise ValueError('explicit GPU prohibition required')
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=False)
    report={};training_prompts=[]
    for split,count in [('train',a.train_documents),('valid',a.valid_documents)]:
        legacy=a.out/(split+'-legacy');annotations=a.out/(split+'-annotations');out=a.out/(split+'-mixed')
        source=extract(a.step,a.graph_source/(split+'.bin'),a.graph_source/(split+'.mask.bin'),legacy,count,
                       maximum_symbols=2000,excluded_prompts=training_prompts)
        if split=='train':training_prompts=source['prompt_sha256']
        print(json.dumps(dict(split=split,source_selected=count,scanned=source['scanned_documents'])),flush=True)
        report[split]=convert(a.step,legacy,annotations,out)
        rows=np.load(out/'documents.npy')
        maximum=int(np.max(rows[:,3]-rows[:,2]))
        if maximum>2049:raise ValueError(f'complete skill windows exceed2049 symbols:{maximum}')
        report[split]['complete_maximum_symbols']=maximum
        print(json.dumps(dict(split=split,verification=report[split]['verification'])),flush=True)
    (a.out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
