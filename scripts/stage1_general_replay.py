"""Process/metadata glue and independent reference for native general replay.

Native Tern alone selects complete documents and emits tokens/masks. Children
exit between stages so compiler/NumPy heaps cannot accumulate beside selection.
No HF decoding/retokenization or model inference is used.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
RETENTION='45f70dbfad89eade1d743995bf44790d57b32c7bb729fde453ce79a83ec29476'
VALIDATION='c1e71dcb07dd7e1355ed7c3e30a15def3f56be8b23d03c83fed5b39fbf672fd8'
REPLAY='6f02d9c96748c4f80fe9f354741c63677bd73508d0bd25e45f92cf8773ad3921'
PACKAGE='4e70361267162dc6ef0759f7df054c3e1d9c9488705d2d900da592a57e06e3d6'
TOKENIZER='010108602544f60adcd8ae2fad24fa3a62d4770ca588f54b5acb3f6c50527077'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def read_pinned(path,pin):
    if sha(path)!=pin:raise ValueError('input identity differs: '+str(path))
    return json.loads(Path(path).read_text())


def stage(a):
    import numpy as np
    source,package,retention,validation,replay,out=map(Path,a.inputs)
    if out.exists():raise FileExistsError(out)
    r=read_pinned(retention,RETENTION);v=read_pinned(validation,VALIDATION)
    ar=read_pinned(replay/'manifest.json',REPLAY)
    bound=read_pinned(package/'native_binding.json',PACKAGE)
    if (package/'BOUND.sha256').read_text().strip()!=PACKAGE:raise ValueError('baseline package seal differs')
    meta=json.loads((source/'meta.json').read_text())
    if meta['dtype']!='uint32' or meta['vocab_size']!=177147 or meta['train_tokens']!=80162295 or len(meta['sources'])!=16:
        raise ValueError('matching general corpus metadata differs')
    if sha(source/'meta.json')!=r['corpus_metadata_sha256']:raise ValueError('retention/source metadata differs')
    if sha(source/'tokenizer.json')!=r['base_tokenizer_sha256'] or sha(package/'tokenizer.json')!=TOKENIZER:
        raise ValueError('previously verified base-token identity differs')
    if ar['base_token_ids_verified']!=177147 or r['base_token_ids_verified']!=177147:raise ValueError('missing base-ID compatibility evidence')
    if (source/'train.bin').stat().st_size!=4*meta['train_tokens']:raise ValueError('train file count differs')
    if sha(source/'valid.bin')!=v['source_sha256']:raise ValueError('matching full validation stream differs')
    if sha(replay/'excluded_hashes.txt')!=ar['excluded_hashes_sha256']:raise ValueError('original validation exclusions differ')
    excluded=set((replay/'excluded_hashes.txt').read_text().split())
    eval_docs=set(r['retention_document_hashes'])|set(v['evaluation_document_hashes'])
    if len(eval_docs)!=245:raise ValueError('sealed evaluation population differs')
    excluded.update(eval_docs)
    if sha(retention.parent/'generation_prompts.json')!=r['generation_prompt_sha256']:
        raise ValueError('fixed generation prompts differ')
    prompts=json.loads((retention.parent/'generation_prompts.json').read_text())
    # Independent byte-table decoding checks every cached exact prompt variant;
    # no tokenization or text normalization is performed.
    codec=package/'native_session/canonical_fs/codec'
    for name in ('token_piece_offsets.npy','token_piece_bytes.npy'):
        rel='native_session/canonical_fs/codec/'+name
        if sha(codec/name)!=bound['files'][rel]:raise ValueError('pinned byte table differs')
    offsets=np.load(codec/'token_piece_offsets.npy',mmap_mode='r');payload=np.load(codec/'token_piece_bytes.npy',mmap_mode='r')
    phrases=np.load(replay/'phrases.npy');lengths=np.load(replay/'lengths.npy')
    expected={(space+row['prompt']).encode() for row in prompts for space in ('',' ')}
    decoded=set()
    for row,n in zip(phrases,lengths):
        text=bytearray()
        for token in row[:int(n)]:
            if not 0<int(token)<177147:raise ValueError('phrase outside ordinary base vocabulary')
            off,count=map(int,offsets[token]);text.extend(int(b) for b in payload[off:off+count])
        decoded.add(bytes(text))
    if decoded!=expected or len(lengths)!=len(expected):raise ValueError('cached fixed phrase vectors differ')
    out.mkdir(parents=True)
    (out/'empty.txt').write_text('')
    (out/'excluded_base.txt').write_text('\n'.join(sorted(excluded))+'\n')
    shutil.copyfile(replay/'phrases.npy',out/'phrases.npy');shutil.copyfile(replay/'lengths.npy',out/'lengths.npy')
    plan=dict(version=1,kind='general-pretraining-replay-preparation',scan_tokens=a.scan,output_token_budget=a.tokens,
        framing='uint32-le-eot0-v1/original-pretrain-text',mask='all-targets1 including terminal EOT',
        source_coverage='unclassified inherited16-source stratified shuffle; exact/all16 coverage not certified',
        source_metadata_sha256=sha(source/'meta.json'),source_train_sha256=sha(source/'train.bin'),
        source_train_tokens=meta['train_tokens'],matching_valid_sha256=sha(source/'valid.bin'),
        declared_original_target_shares={name:row['target_share'] for name,row in meta['sources'].items()},
        base_tokenizer_sha256=r['base_tokenizer_sha256'],tokenizer_sha256=TOKENIZER,
        base_id_compatibility_evidence=RETENTION,package_binding_sha256=PACKAGE,
        evaluation_manifests={'retention_v3':RETENTION,'assistant_validation_v1':VALIDATION},evaluation_documents=245,
        original_validation_exclusion_source_sha256=REPLAY,original_validation_exclusions_sha256=ar['excluded_hashes_sha256'],
        generation_prompt_sha256=r['generation_prompt_sha256'],phrase_files={n:sha(out/n) for n in ('phrases.npy','lengths.npy')},
        source_files={n:sha(ROOT/n) for n in ('examples/build_general_replay.tern','examples/seal_language_retention.tern',
            'scripts/stage1_general_replay.py','tfs/skill_data_contract.py','docs/canonical_document_hash_v1.json')},
        model_present=False,gpu_executed=False,mixed_profile_claim=False)
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')


def exclusions(a):
    *_,out=map(Path,a.inputs)
    base=set((out/'excluded_base.txt').read_text().split())
    valid=set((out/'matching_validation/document_hashes.txt').read_text().split())
    (out/'excluded_used.txt').write_text('\n'.join(sorted(base|valid))+'\n')


def postcheck(a):
    import numpy as np
    from tfs.skill_data_contract import document_sha256
    source,package,_,_,_,out=map(Path,a.inputs)
    plan=json.loads((out/'plan.json').read_text());data=out/'corpus'
    if sha(source/'train.bin')!=plan['source_train_sha256']:raise ValueError('source changed during native selection')
    raw=np.memmap(source/'train.bin',dtype='<u4',mode='r');prefix=raw[:a.scan]
    valid=np.memmap(source/'valid.bin',dtype='<u4',mode='r');valid_hashes=set();lo=0
    for end in np.flatnonzero(valid==0)+1:
        if end-lo>1:valid_hashes.add(document_sha256(valid[lo:end]))
        lo=int(end)
    if lo!=len(valid) or valid_hashes!=set((out/'matching_validation/document_hashes.txt').read_text().split()):
        raise ValueError('native full validation hash inventory differs')
    excluded=set((out/'excluded_used.txt').read_text().split())
    output=np.memmap(data/'train.bin',dtype='<u4',mode='r');mask=np.memmap(data/'train.mask.bin',dtype=np.uint8,mode='r')
    if len(mask)!=len(output) or np.any(mask!=1):raise ValueError('ordinary all-target mask differs')
    phrases=np.load(out/'phrases.npy');lengths=np.load(out/'lengths.npy')
    records=[json.loads(line) for line in (data/'documents.jsonl').open()]
    seen=set();chosen=[];lo=0;total=0
    for end in np.flatnonzero(prefix==0)+1:
        end=int(end);n=end-lo
        if n>1 and total+n<=a.tokens:
            doc=prefix[lo:end];digest=document_sha256(doc)
            phrase=any(np.array_equal(doc[i:i+int(nq)],p[:int(nq)]) for p,nq in zip(phrases,lengths)
                       for i in np.flatnonzero(doc==p[0]) if i+int(nq)<=len(doc))
            if digest not in excluded and digest not in seen and not phrase:
                chosen.append((digest,lo,end,total,total+n));seen.add(digest);total+=n
        lo=end
    if len(records)!=len(chosen) or total!=len(output):raise ValueError('native/reference complete-document selection differs')
    for row,(digest,lo,hi,start,end) in zip(records,chosen):
        if row['document_sha256']!=digest or (row['source_start'],row['source_end'],row['output_start'],row['output_end'])!=(lo,hi,start,end):
            raise ValueError('native whole-document lineage differs')
        np.testing.assert_array_equal(output[start:end],raw[lo:hi])
    if np.any(output>=177147):raise ValueError('raw source IDs changed/new token introduced')
    shutil.copyfile(package/'tokenizer.json',data/'tokenizer.json')
    meta=json.loads((data/'meta.json').read_text())
    result=dict(version=1,kind='sealed-general-pretraining-replay',plan_sha256=sha(out/'plan.json'),
        source_plan=plan,framing='uint32-le-eot0-v1/original-pretrain-text',dtype='uint32',train_tokens=len(output),
        supervised_tokens=len(mask),documents=len(records),base_token_ids_unchanged=True,tokenizer_sha256=sha(data/'tokenizer.json'),
        train_sha256=sha(data/'train.bin'),mask_sha256=sha(data/'train.mask.bin'),lineage_sha256=sha(data/'documents.jsonl'),
        native_metadata_sha256=sha(data/'meta.json'),excluded_documents=len(excluded),matching_validation_documents=len(valid_hashes),
        excluded_hashes_sha256=sha(out/'excluded_used.txt'),native_summary=meta,
        selector_source_sha256=sha(ROOT/'examples/build_general_replay.tern'),selector_binary_sha256=sha(out/'selector'),
        validation_indexer_source_sha256=sha(ROOT/'examples/seal_language_retention.tern'),validation_indexer_binary_sha256=sha(out/'index_valid'),
        verifier_source_sha256=sha(Path(__file__)),independent_selection_and_all_output_bytes_equal=True,
        complete_document_duplicates=0,train_validation_overlap=0,added_token_ids=0,model_present=False,gpu_executed=False,
        limits=['inherited approximate shuffle; individual source labels/all16 presence unclassified',
                'exact phrase exclusion only; semantic near-duplicate exclusion not certified',
                'not chat assembly, assistant-only masks, model quality evidence or mixed-K0 producer admission'])
    (out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    (out/'SEALED.sha256').write_text(sha(out/'manifest.json')+'\n')
    print(json.dumps(dict(tokens=len(output),documents=len(records),manifest_sha256=sha(out/'manifest.json'))),flush=True)


def orchestrate(a):
    source,_,_,_,_,out=map(Path,a.inputs)
    env={**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1','TERN_GC_MAX_MB':'64'}
    def run(command,log=None):
        result=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=50)
        if log is not None:Path(log).write_text(result.stdout+result.stderr)
        if result.returncode:raise RuntimeError(result.stdout+result.stderr)
    common=[*a.inputs,'--scan',str(a.scan),'--tokens',str(a.tokens)]
    run([sys.executable,str(Path(__file__)),'stage',*common])
    for name,module in (('index_valid','seal_language_retention'),('selector','build_general_replay')):
        run([sys.executable,'-m','tern.compiler',str(ROOT/f'examples/{module}.tern'),'-o',str(out/name)],out/(name+'.build.log'))
    run([str(out/'index_valid'),str(source/'valid.bin'),str(out/'empty.txt'),str(out/'matching_validation'),'matching-valid','512','hashes_only'],out/'validation.log')
    run([sys.executable,str(Path(__file__)),'exclusions',*common])
    run([str(out/'selector'),str(source/'train.bin'),str(out/'excluded_used.txt'),str(out/'phrases.npy'),str(out/'lengths.npy'),
         str(out/'corpus'),str(a.scan),str(a.tokens)],out/'selector.log')
    run([sys.executable,str(Path(__file__)),'postcheck',*common],out/'postcheck.log')
    print((out/'postcheck.log').read_text(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['run','stage','exclusions','postcheck'])
    p.add_argument('inputs',nargs=6,metavar='SOURCE_PACKAGE_RETENTION_VALIDATION_REPLAY_OUT')
    p.add_argument('--scan',type=int,default=4000000);p.add_argument('--tokens',type=int,default=2000000)
    a=p.parse_args();{'run':orchestrate,'stage':stage,'exclusions':exclusions,'postcheck':postcheck}[a.mode](a)
