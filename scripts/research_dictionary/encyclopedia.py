"""Offline corpus/tokenizer/export harness for a combined compiled reference skill."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from grow import core as G
from tern.compiler import build
from ternary.paths import ROOT
from tfs import data as D, native as N, tools as TL
from tfs.native_dataset import Writer
from tfs.sft import template
from . import policy as P
from .measure import read_entries

CORPUS=ROOT/'examples/wire/encyclopedia50.jsonl'
ARTICLE_PROMPTS=('Read the encyclopedia entry for {title}.','Look up {title} in the encyclopedia.',
                 'Please retrieve the encyclopedia article about {title}.','Show the encyclopedia entry titled {title}.')


def articles(path=CORPUS):
    rows=[json.loads(line) for line in Path(path).read_text().splitlines() if line]
    ids=set();keys=set()
    for row in rows:
        if row['id'] in ids or not row['text'].strip(): raise ValueError('duplicate article id or empty article')
        ids.add(row['id'])
        for title in [row['title'],*row['aliases']]:
            if not title or title!=title.strip() or title in keys: raise ValueError('duplicate or invalid article title')
            keys.add(title)
    return rows


def key(title): return 'encyclopedia '+title


def combined(rows):
    entries=read_entries()
    for row in rows:
        for title in [row['title'],*row['aliases']]: entries[key(title)]=row['text']
    return entries


def split_families(rows,seed=7):
    ids=sorted(r['id'] for r in rows)
    shuffled=np.random.default_rng(seed).permutation(ids).tolist()
    return {name:shuffled[a:b] for name,a,b in [('test',0,10),('valid',10,15),('train',15,len(ids))]}


def clone_model(source,dest):
    """Borrow immutable parameter files; replace only the compiled skill bundle."""
    source=Path(source).resolve();dest=Path(dest)
    dest.mkdir(parents=True)
    excluded={'tools.json','native_bundle.json','padding.npy','cfg.npy','tokenizer.json'}
    hashes={}
    for p in source.iterdir():
        if p.is_file() and p.name not in excluded:
            os.link(p,dest/p.name)
            if p.suffix=='.npy': hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    for name in ['cfg.npy','tokenizer.json','groups.npy','window.npy','rope.npy','ropeint.npy','rope_glob.npy',
                 'qlevels.npy','codegate.npy','E.tset.txt']:
        p=G.run_file(str(source),name)
        if p is not None and not (dest/name).exists(): shutil.copy2(p,dest/name)
    return hashes


def certify_reference(ts,text):
    tool=ts.get('dictionary');lay=tool.lay
    cases=[(w,t) for w,t in text.items()]
    # Unknowns and strict prefixes must be missed, rather than match another entry.
    cases.extend((w,None) for w in ['encyclopedia','encyclopedia unknown title','encyclopedia solar','encyclopedia black holes extra','notaword'])
    for index,(word,answer) in enumerate(cases):
        enc=ts._encyclopedia_encode
        writer=Writer(ts);writer.put([0,*lay.call(enc(' '+word))])
        response=writer.ids[len(lay.call(enc(' '+word)))+1:]
        expected=[*enc(' '+answer),lay.DONE] if answer is not None else [lay.NONE]
        if response!=expected: raise AssertionError(f'wrong reference answer for {word}')
        decoder=tool.net.decoder();spec=tool.spec()
        for token in writer.ids:
            want=spec.feed(token);code,fire,nf=decoder.step(token)
            got=tool.net.decode_code(code) if fire else None
            if got!=want or (want is None and (code.any() or nf!=tool.net.nb)):
                raise AssertionError(f'compiled circuit mismatch for {word}')
        if (index+1)%10==0: print(f'Certified {index+1}/{len(cases)} reference lookups',flush=True)
    return dict(known=len(text),unknown=len(cases)-len(text),all_next_tokens_equal=True)


def write_dataset(out,ts,tok,rows,splits):
    enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    tm=template(tok);lay=ts.get('dictionary').lay
    text=combined(rows);directory=out/'dataset';directory.mkdir()
    train_words=sorted(set(read_entries())-set(P.TEST)-set(P.VALID))
    info={};keys_by_split={}
    for split,dict_words in [('train',train_words),('valid',P.VALID)]:
        cases=[dict(word=w,question=pattern.format(w=w),kind='dictionary') for w in dict_words
               for pattern in (P.TRAIN_PROMPTS if split=='train' else P.EVAL_PROMPTS)]
        for row in rows:
            if row['id'] in splits[split]:
                for title in [row['title'],*row['aliases']]:
                    for pattern in ARTICLE_PROMPTS if split=='train' else ARTICLE_PROMPTS[:2]:
                        cases.append(dict(word=key(title),question=pattern.format(title=title),kind='encyclopedia',family=row['id']))
        # Shuffle complete documents deterministically, leaving family assignment fixed.
        np.random.default_rng(7).shuffle(cases)
        ids=[];mask=[];records=[]
        for case in cases:
            w=Writer(ts);w.put([0,tm['user'],*enc(' '+case['question']),tm['end'],tm['assistant']])
            w.put(lay.call(enc(' '+case['word'])),True);w.put([tm['end']],True)
            records.append({**case,'tokens':len(w.ids),'trained_tokens':sum(w.mask)})
            ids.extend(w.ids+[0]);mask.extend(w.mask+[0])
        original=len(ids);copies=1
        if split=='valid': ids,mask,copies=P.validation_window(ids,mask,minimum=1025)
        D.write_tokens(directory/f'{split}.bin',ids,vocabulary=ts.V)
        np.asarray(mask,np.uint8).tofile(directory/f'{split}.mask.bin')
        keys_by_split[split]=sorted({c['word'] for c in cases})
        info[split]=dict(documents=len(cases),unique_tokens=original,stored_tokens=len(ids),repeat_factor=copies,
                         kinds=dict(Counter(c['kind'] for c in cases)))
        (directory/f'{split}.documents.json').write_text(json.dumps(records,indent=2)+'\n')
    test_keys={key(t) for row in rows if row['id'] in splits['test'] for t in [row['title'],*row['aliases']]}
    assert not test_keys.intersection(keys_by_split['train'])
    assert not set(keys_by_split['train']).intersection(keys_by_split['valid'])
    shutil.copy2(out/'prepared/step_01024/tokenizer.json',directory/'tokenizer.json')
    D.write_meta(directory,dict(kind='dictionary-encyclopedia-policy',family_splits=splits,seed=7,stats=info,
                              forced_content_trained=False,article_aliases_grouped_by_family=True))
    D.validate_dataset(directory,ts.V,padding=ts.padding,provenance=dict(kind='dictionary-encyclopedia-policy',seed=7))
    return info,train_words


def prepare(source,out):
    source=Path(source).resolve();out=Path(out).resolve()
    if out.exists() and any(out.iterdir()): raise FileExistsError('output must be new or empty')
    schema=source/'tools.json'
    if not schema.exists() or [t['kind'] for t in json.loads(schema.read_text())['tools']]!=['dictionary']:
        raise ValueError('this extension requires a dictionary-only checkpoint; full-toolset models require offset-aware merging and re-export')
    out.mkdir(parents=True,exist_ok=True)
    rows=articles();assert len(rows)==50
    text=combined(rows);splits=split_families(rows)
    tok=P.checkpoint_tokenizer(source);enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    old=TL.Toolset.load(source);cfg=G.load_cfg(str(source))
    ts=TL.Toolset.plan(old.v0,['dictionary'],configs={'dictionary':dict(entries=[(enc(' '+w),enc(' '+t)) for w,t in text.items()])},
                       group_size=cfg.V//cfg.NG)
    assert ts.V==old.V and ts.get('dictionary').lo==old.get('dictionary').lo
    step=out/'prepared/step_01024'
    model_hashes=clone_model(source,step)
    np.save(step/'padding.npy',ts.padding)
    print('Compiling dictionary, articles, and aliases into shared circuit weights',flush=True)
    ts.export(step)
    ts=TL.Toolset.load(step);ts._encyclopedia_encode=enc
    certification=certify_reference(ts,text)
    stats,train_words=write_dataset(out,ts,tok,rows,splits)
    max_answer=max(len(enc(' '+t)) for t in text.values())
    max_key=max(len(enc(' '+w)) for w in text)
    max_generated=max_answer+max_key+10
    capacity=512
    assert max_generated+64<capacity,'increase native capacity for longer articles'
    N.export_toolset(step,out/'artifacts',capacity=capacity)
    for name,program in [('evaluate','dictionary_policy_run.tern'),('train','hybrid_int_train.tern')]:
        p=ROOT/'examples'/program;build(p.read_text(),out/name,str(p))
    report=dict(source_checkpoint=str(source),prepared=str(step),model_cfg=np.load(step/'cfg.npy').tolist(),
                dictionary_entries=50,articles=len(rows),article_aliases=sum(len(r['aliases']) for r in rows),
                total_lookup_keys=len(text),unique_content_bodies=len(set(text.values())),family_splits=splits,
                train_words=train_words,stats=stats,reference_certification=certification,max_answer_tokens=max_answer,
                key_token_lengths=dict(Counter(len(enc(' '+w)) for w in text if w.startswith('encyclopedia '))),
                max_generated=max_generated,native_capacity=capacity,model_files_sha256=model_hashes,
                corpus_sha256=hashlib.sha256(CORPUS.read_bytes()).hexdigest(),source_content_kind='authored educational fixture',
                source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    (out/'experiment.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('model_files_sha256','stats')},indent=2),flush=True)
    return report


def publish(step,out,dest):
    """Keep a self-contained local model package outside disposable worktrees."""
    step=Path(step).resolve();out=Path(out).resolve();dest=Path(dest).resolve()
    if dest.exists() and any(dest.iterdir()):raise FileExistsError('snapshot output must be new or empty')
    dest.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((out/'experiment.json').read_text())
    prepared=Path(manifest['prepared'])
    assert json.loads((prepared/'tools.json').read_text())==json.loads((step/'tools.json').read_text())
    def immutable_copy(src,target):
        try:os.link(src,target)
        except OSError:shutil.copy2(src,target)
        return target
    compiled=dest/'compiled';compiled.mkdir()
    shutil.copytree(prepared/'dictionary',compiled/'dictionary',copy_function=immutable_copy)
    shutil.copy2(prepared/'tools.json',compiled/'tools.json')
    model=dest/'model';model.mkdir()
    for p in step.iterdir():
        if p.is_file() and p.name!='native_bundle.json':immutable_copy(p,model/p.name)
    for name in ['cfg.npy','tokenizer.json','groups.npy','window.npy','rope.npy','ropeint.npy','rope_glob.npy','qlevels.npy','codegate.npy','E.tset.txt']:
        p=G.run_file(str(step),name)
        if p is not None and not (model/name).exists():shutil.copy2(p,model/name)
    (model/'native_bundle.json').write_text(json.dumps(dict(version=1,tool_weights=str(compiled)))+'\n')
    shutil.copytree(out/'artifacts',dest/'artifacts',copy_function=shutil.copy2)
    ap=dest/'artifacts/manifest.json';am=json.loads(ap.read_text())
    am['original_export_checkpoint']=am['checkpoint'];am['checkpoint']=str(model)
    ap.write_text(json.dumps(am,indent=2)+'\n')
    immutable_copy(out/'evaluate',dest/'evaluate')
    manifest['source_experiment']=str(out);manifest['runtime_model']=str(model);manifest['prepared']=str(compiled)
    (dest/'experiment.json').write_text(json.dumps(manifest,indent=2)+'\n')
    source=dest/'source';source.mkdir()
    shutil.copy2(CORPUS,source/CORPUS.name)
    shutil.copy2(ROOT/'examples/wire/dictionary50.tsv',source/'dictionary50.tsv')
    reports=dest/'reports';reports.mkdir()
    for label in ['retrieval-control','dictionary-frozen','encyclopedia-frozen','encyclopedia-trained','dictionary-trained','ask-solar-system','ask-cat']:
        if (out/label/'report.json').exists():shutil.copy2(out/label/'report.json',reports/f'{label}.json')
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in model.glob('*.npy')}
    assert all(hashes[p.name]==hashlib.sha256(p.read_bytes()).hexdigest() for p in step.glob('*.npy'))
    # Loading this resolves only the stable compiled directory, not the old worktree.
    ts=TL.Toolset.load(model);assert len(ts.get('dictionary').lay.entries)==150
    report=dict(version=1,model=str(model),artifacts=str(dest/'artifacts'),vocabulary=ts.V,
                lookup_keys=150,learned_model_files_unchanged=True,model_files_sha256=hashes,
                graph_sha256=hashlib.sha256((dest/'artifacts/dictionary.npy').read_bytes()).hexdigest())
    (dest/'snapshot.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'Saved model: {model}',flush=True)
    return report


def policy_cases(manifest):
    cases=[]
    rows=articles()
    for row in rows:
        heldout=row['id'] in manifest['family_splits']['test']
        control=row['id'] in manifest['family_splits']['train'][:3]
        if heldout or control:
            for pattern in ARTICLE_PROMPTS[:2]:
                cases.append(dict(word=key(row['title']),question=pattern.format(title=row['title']),heldout=heldout,
                                  family=row['id'],kind='encyclopedia',alias=False))
            if heldout:
                title=row['aliases'][0]
                cases.append(dict(word=key(title),question=ARTICLE_PROMPTS[0].format(title=title),heldout=True,
                                  family=row['id'],kind='encyclopedia',alias=True))
    return cases


def evaluate(step,out,label):
    out=Path(out).resolve();manifest=json.loads((out/'experiment.json').read_text())
    report=P.evaluate(step,out,label,definitions=combined(articles()),cases=policy_cases(manifest),
                      max_generated=manifest['max_generated'])
    report['primary_title_calls']=sum(r['call_exact'] for r in report['results'] if r['heldout'] and not r['alias'])
    report['primary_title_total']=sum(r['heldout'] and not r['alias'] for r in report['results'])
    report['alias_calls']=sum(r['call_exact'] for r in report['results'] if r['heldout'] and r['alias'])
    report['alias_total']=sum(r['heldout'] and r['alias'] for r in report['results'])
    (out/label/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def regression(step,out,label):
    return P.evaluate(step,out,label,definitions=combined(articles()))


def render_reply(tok,generated):
    """Render actual GPU output; never substitute a requested or expected key."""
    define,eq,done,none=[tok.token_to_id(s) for s in ['<|define|>','<|dict_eq|>','<|dict_done|>','<|dict_none|>']]
    if define not in generated:
        return dict(title=None,text=tok.decode(generated,skip_special_tokens=True).strip(),complete=False)
    start=generated.index(define)+1
    if eq not in generated[start:]:
        return dict(title=None,text=tok.decode(generated,skip_special_tokens=False).strip(),complete=False)
    boundary=generated.index(eq,start)
    start=max(i for i,t in enumerate(generated[:boundary]) if t==define)+1
    chosen=tok.decode(generated[start:boundary],skip_special_tokens=False).strip()
    title=chosen.removeprefix('encyclopedia ')
    tail=generated[boundary+1:]
    closer=next((i for i,t in enumerate(tail) if t in (done,none)),None)
    if closer is not None and tail[closer]==none:
        return dict(title=title,selected_key=chosen,text='Entry not found.',complete=True)
    complete=closer is not None
    body=tail[:closer] if complete else tail
    return dict(title=title,selected_key=chosen,text=tok.decode(body,skip_special_tokens=True).strip(),complete=complete)


def ask(step,out,label,question):
    """One free-running question; the host renders only returned token IDs."""
    step=Path(step).resolve();out=Path(out).resolve()
    manifest=json.loads((out/'experiment.json').read_text())
    tok=P.checkpoint_tokenizer(step);tm=template(tok)
    prefix=[0,tm['user'],*tok.encode(' '+question,add_special_tokens=False).ids,tm['end'],tm['assistant']]
    if len(prefix)+manifest['max_generated']>manifest['native_capacity']:
        raise ValueError('question exceeds this compiled circuit context capacity')
    folder=out/label;folder.mkdir()
    np.save(folder/'prefixes.npy',np.asarray([prefix],np.int64));np.save(folder/'lengths.npy',np.asarray([len(prefix)],np.int64))
    cmd=[str(out/'evaluate'),str(step),str(out/'artifacts'),str(folder/'prefixes.npy'),str(folder/'lengths.npy'),
         str(folder/'result.npy'),str(tm['end']),str(manifest['max_generated'])]
    with (folder/'stdout.log').open('w') as stdout,(folder/'stderr.log').open('w') as stderr:
        r=subprocess.run(cmd,cwd=folder,env={**os.environ,'TERN_DEVICE':'gpu','TERN_GPU_LOG':'1',
                         'TERN_GC_MAX_MB':'2048','TERN_GC_GROWTH':'2'},stdout=stdout,stderr=stderr,timeout=180)
    assert r.returncode==0,(folder/'stderr.log').read_text()[-4000:]
    record=np.load(folder/'result.npy')[0];record=record[record[:,0]>=0]
    generated=record[len(prefix)-1:,1].tolist()
    report=dict(question=question,model_step=str(step),generated=generated,
                decoded_raw=tok.decode(generated,skip_special_tokens=False),
                forced_tokens=int(record[:,2].sum()),**render_reply(tok,generated))
    (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    if report['title']:print(report['title'],flush=True)
    print(report['text'],flush=True)
    if not report['complete']:print('(The model did not complete a lookup.)',flush=True)
    return report


def retrieval_control(step,out,label):
    """Supplied-key full-model execution control, separate from policy scores."""
    step=Path(step).resolve();out=Path(out).resolve()
    manifest=json.loads((out/'experiment.json').read_text());tok=P.checkpoint_tokenizer(step)
    enc=lambda s:tok.encode(s,add_special_tokens=False).ids;tm=template(tok)
    text=combined(articles());ts=TL.Toolset.load(step);lay=ts.get('dictionary').lay
    cases=[dict(word=key(r['title']),kind='article') for r in articles()]
    cases += [dict(word=key(r['aliases'][0]),kind='alias') for r in articles()[:10]]
    cases += [dict(word=w,kind='unknown') for w in ['encyclopedia missing title','encyclopedia','encyclopedia solar','encyclopedia black holes extra']]
    prefixes=[[0,tm['user'],*enc(' Read this encyclopedia entry.'),tm['end'],tm['assistant'],*lay.call(enc(' '+c['word']))] for c in cases]
    folder=out/label;folder.mkdir()
    data=np.zeros((len(cases),max(map(len,prefixes))),np.int64)
    for i,prefix in enumerate(prefixes):data[i,:len(prefix)]=prefix
    np.save(folder/'prefixes.npy',data);np.save(folder/'lengths.npy',np.asarray(list(map(len,prefixes)),np.int64))
    cmd=[str(out/'evaluate'),str(step),str(out/'artifacts'),str(folder/'prefixes.npy'),str(folder/'lengths.npy'),
         str(folder/'result.npy'),str(tm['end']),str(manifest['max_generated'])]
    (folder/'command.json').write_text(json.dumps(cmd,indent=2))
    with (folder/'stdout.log').open('w') as stdout,(folder/'stderr.log').open('w') as stderr:
        r=subprocess.run(cmd,cwd=folder,env={**os.environ,'TERN_DEVICE':'gpu','TERN_GPU_LOG':'1',
                                            'TERN_GC_MAX_MB':'2048','TERN_GC_GROWTH':'2'},stdout=stdout,stderr=stderr,timeout=1200)
    assert r.returncode==0,(folder/'stderr.log').read_text()[-4000:]
    results=[]
    for c,prefix,record in zip(cases,prefixes,np.load(folder/'result.npy')):
        record=record[record[:,0]>=0];generated=record[len(prefix)-1:,1].tolist()
        expected=[*enc(' '+text[c['word']]),lay.DONE] if c['word'] in text else [lay.NONE]
        assert generated[:len(expected)]==expected,c
        forced=record[len(prefix)-1:len(prefix)-1+len(expected)]
        assert (forced[:,2]==1).all() and forced[:,3].tolist()==expected
        spec=ts.get('dictionary').spec()
        for input_token,_,force,target in record:
            want=spec.feed(int(input_token))
            assert bool(force)==(want is not None)
            if want is not None: assert int(target)==want
        results.append({**c,'exact':True,'forced_tokens':len(expected)})
    report=dict(supplied_calls=True,model_selected_calls=False,all_content_exact=True,
                all_response_tokens_forced=True,native_force_parity=True,
                articles=50,aliases=10,unknown=4,model_cfg=np.load(G.run_file(str(step),'cfg.npy')).tolist(),results=results)
    (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','evaluate','regression','retrieval-control','ask','publish'])
    p.add_argument('--step',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--label',default='evaluation')
    p.add_argument('--question')
    p.add_argument('--snapshot',type=Path)
    a=p.parse_args()
    if a.action=='prepare':prepare(a.step,a.out)
    elif a.action=='evaluate':evaluate(a.step,a.out,a.label)
    elif a.action=='regression':regression(a.step,a.out,a.label)
    elif a.action=='retrieval-control':retrieval_control(a.step,a.out,a.label)
    elif a.action=='ask':
        if not a.question:p.error('ask requires --question')
        ask(a.step,a.out,a.label,a.question)
    else:
        if not a.snapshot:p.error('publish requires --snapshot')
        publish(a.step,a.out,a.snapshot)
