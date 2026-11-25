"""Verify pinned source annotations, invoke native CPU conversion, audit every symbol.

Offline data tooling only. Independent Python byte-piece/frame checks verify the
Tern converter; no model forward, optimizer, or compiled skill executes here.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pieces(tokenizer):
    config=json.loads(Path(tokenizer).read_text())
    values=list(range(33,127))+list(range(161,173))+list(range(174,256))
    mapping={chr(x):x for x in values}
    for n,x in enumerate(x for x in range(256) if x not in values):mapping[chr(256+n)]=x
    result={int(i):bytes(mapping[c] for c in text) for text,i in config['model']['vocab'].items()}
    for token in config.get('added_tokens',[]):result[int(token['id'])]=token['content'].encode('utf8')
    return result


def verify(data,annotations,out,tokenizer):
    ids=np.load(data/'legacy_ids.npy');masks=np.load(data/'legacy_mask.npy')
    roles=np.load(annotations/'role.npy');modes=np.load(annotations/'mode.npy')
    np.testing.assert_array_equal(np.load(out/'legacy_ids.npy'),ids)
    np.testing.assert_array_equal(np.load(out/'legacy_mask.npy'),masks)
    for src,dst in [('role','source_roles'),('mode','native_mode'),('prompt_end','prompt_end')]:
        np.testing.assert_array_equal(np.load(annotations/(src+'.npy')),np.load(out/(dst+'.npy')))
    symbols=np.load(out/'symbols.npy');labels=np.load(out/'labels.npy');flags=np.load(out/'byte_flags.npy')
    offsets=np.load(out/'legacy_offsets.npy');controls=np.load(out/'controls.npy');table=pieces(tokenizer)
    assert len(offsets)==len(ids)+1 and offsets[0]==0 and offsets[-1]==len(symbols)
    for at,token in enumerate(ids):
        lo,hi=offsets[at:at+2];t=int(token)
        expected=list(table[t]) if modes[at]==0 else [257 if controls[t] else 256,259+t%256,259+(t//256)%256,259+t//65536,258]
        np.testing.assert_array_equal(symbols[lo:hi],expected)
        np.testing.assert_array_equal(labels[lo:hi],expected if masks[at] else np.full(len(expected),-1))
        np.testing.assert_array_equal(flags[lo:hi],1-int(modes[at]))
        if roles[at]==1:assert modes[at]==1 and masks[at]==0
    for d in np.load(out/'documents.npy'):
        first,end,lo,hi,raw,supervised=map(int,d)
        assert offsets[first]==lo and offsets[end]==hi
        assert raw==int(flags[lo:hi].sum())
        assert supervised==int(flags[lo:hi][labels[lo:hi]>=0].sum())
    return dict(native_ids=len(ids),symbols=len(symbols),raw_byte_symbols=int(flags.sum()),
                supervised_raw_bytes=int(flags[labels>=0].sum()),supervised_symbols=int((labels>=0).sum()),
                actual_forced_native_events=int((roles==1).sum()),
                zero_weight_model_events=int(((roles==0)&(masks==0)).sum()),
                zero_weight_assistant_events_excluding_bos=int(((roles==0)&(masks==0)&(ids!=0)).sum()),
                exact_every_token_piece_frame_label_and_byte_flag=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path);p.add_argument('annotations',type=Path)
    p.add_argument('annotation_sha256');p.add_argument('out',type=Path)
    a=p.parse_args();a.data=a.data.resolve();a.annotations=a.annotations.resolve();a.out=a.out.resolve()
    manifest_path=a.annotations/'manifest.json'
    if sha(manifest_path)!=a.annotation_sha256:raise ValueError('annotation manifest differs')
    manifest=json.loads(manifest_path.read_text());step=Path(manifest['step'])
    for name,digest in manifest['input_sha256'].items():
        if sha(a.data/name)!=digest:raise ValueError('source differs: '+name)
    for name,digest in manifest['output_sha256'].items():
        if sha(a.annotations/name)!=digest:raise ValueError('annotation differs: '+name)
    for name,digest in manifest['package_sha256'].items():
        if sha(step/name)!=digest:raise ValueError('metadata differs: '+name)
    binary=ROOT/'build/tryte_hnet_mixed_data'
    command=[str(binary),str(step/'tokenizer.json'),str(a.data),str(a.annotations),str(a.out)]
    env={**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1','TERN_THREADS':'2'}
    completed=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=120)
    if completed.returncode:raise RuntimeError(completed.stdout+completed.stderr)
    results=verify(a.data,a.annotations,a.out,step/'tokenizer.json')
    report=dict(format='tryte-mixed-data-v1',source=str(a.data),annotations=str(a.annotations),
                annotation_manifest_sha256=a.annotation_sha256,binary_sha256=sha(binary),command=command,
                environment={k:env[k] for k in ['TERN_DEVICE','TERN_NO_GPU','TERN_THREADS']},
                sources={name:sha(ROOT/'examples'/name) for name in ['tryte_hnet_mixed_data.tern','tryte_mixed.tern','tryte_codec.tern']},
                verification=results,output_sha256={f.name:sha(f) for f in sorted(a.out.glob('*.npy'))})
    (a.out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    (a.out/'conversion.log').write_text(completed.stdout+completed.stderr)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
