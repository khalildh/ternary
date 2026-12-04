"""Independent language retention audit excluding the campaign's old eval windows."""
import argparse
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from crowd import agent_package as P
from scripts.webgpu_train.launch_tuning import score


def prepare(campaign, corpus, previous, output, count=512):
    campaign,corpus,previous,output=map(Path,(campaign,corpus,previous,output))
    output.mkdir(parents=True,exist_ok=False)
    model=P.check_package(campaign/'package')
    old=json.loads(previous.read_text())
    proof=old[0]['provenance']
    assert P.J.file_sha(corpus/'meta.json')==proof['corpus_meta_sha256']
    assert P.J.file_sha(corpus/'tokenizer.json')==proof['corpus_tokenizer_sha256']
    source=Tokenizer.from_file(str(corpus/'tokenizer.json'));target=Tokenizer.from_file(str(campaign/'package/tokenizer.json'))
    used=[(x['provenance']['offset'],x['provenance']['offset']+x['provenance']['length'])
          for x in old if x['provenance']['source_file']=='valid.bin']
    selected=output/'selected'
    P.J.run([campaign/'native/crowd_llm_tool','jobdata',corpus/'valid.bin',selected,count*3,128,20261203,
             corpus/'valid.bin',128],threads=1)
    ids=np.fromfile(selected/'train.bin','<u4').reshape(count*3,129)
    masks=np.fromfile(selected/'train.mask.bin',np.uint8).reshape(count*3,129)
    offsets=list(map(int,(selected/'windows.txt').read_text().split()[3:]))
    assert len(offsets)==len(ids)
    windows=[];tokens=[];loss=[];seen=set()
    for row,mask,offset in zip(ids,masks,offsets,strict=True):
        if any(offset<end and start<offset+129 for start,end in used) or not mask[1:].any():continue
        used.append((offset,offset+129));mask=mask.copy();mask[0]=0
        assert set(mask.tolist())<={0,1}
        for t in set(row.tolist())-seen:
            assert source.id_to_token(t) is not None and source.id_to_token(t)==target.id_to_token(t)
            seen.add(t)
        tokens.extend(row.tolist());loss.extend(mask.tolist());windows.append(offset)
        if len(windows)==count:break
    assert len(windows)==count
    assert count % 32 == 0
    groups=[]
    for block in range(count//32):
        family=f'language.audit.{block:02d}'
        d=output/family;d.mkdir()
        start,end=block*32*129,(block+1)*32*129
        np.asarray(tokens[start:end]+[0],'<u4').tofile(d/'valid.bin')
        np.asarray(loss[start:end]+[0],np.uint8).tofile(d/'valid.mask.bin')
        (d/'meta.json').write_bytes(P.canonical(dict(dtype='uint32',token_files=['valid.bin'])))
        groups.append(dict(family=family,seq=129,eval_tokens=32*129,supervised_tokens=sum(loss[start:end]),rows=32))
    (output/'groups.json').write_bytes(P.canonical(groups))
    record=dict(corpus_tokens_sha256=P.J.file_sha(corpus/'valid.bin'),corpus_mask_sha256=P.J.file_sha(corpus/'valid.mask.bin'),
                old_records_sha256=P.J.file_sha(previous),tokenizer_identity_checked=True,
                excluded_existing_windows=sum(x['provenance']['source_file']=='valid.bin' for x in old),
                offsets=windows,window_length=129,groups=groups,seed=20261203,
                scope='unused nonoverlapping source validation windows; independent of configuration selection')
    (output/'provenance.json').write_bytes(P.canonical(record));return record


def evaluate(campaign, data, state, output):
    campaign,data,state,output=map(Path,(campaign,data,state,output));output.mkdir(parents=True,exist_ok=False)
    def report(stage,**values):print(json.dumps(dict(stage=stage,**values)),flush=True)
    groups=json.loads((data/'groups.json').read_text())
    result=score(campaign,state,data,groups,output/'logs',report)
    (output/'result.json').write_text(json.dumps(result,indent=2));return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    a=sub.add_parser('prepare')
    for n in ['campaign','corpus','previous','output']:a.add_argument(n)
    a=sub.add_parser('evaluate')
    for n in ['campaign','data','state','output']:a.add_argument(n)
    args=vars(p.parse_args());mode=args.pop('mode');result=(prepare if mode=='prepare' else evaluate)(**args)
    print(json.dumps(result,indent=2))
