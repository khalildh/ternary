"""Offline tokenization, native training/evaluation subprocesses, and scoring."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from tokenizers import Tokenizer

from grow import core as G
from tern.compiler import build
from ternary.paths import ROOT
from tfs import data as D, tools as TL, native as N
from tfs.merge import merge
from tfs.sft import template
from tfs.native_dataset import Writer
from .measure import read_entries

TEST = ('apple','attention','binary','catalog','ephemeral','forest','integer','queue','ternary','trie')
VALID = ('activation','algorithm','channel','context','reference')
TRAIN_PROMPTS = ('Define {w}.','What does {w} mean?','Look up {w} in the dictionary.',
                 'Using the dictionary, define {w}.','Give the dictionary definition of {w}.',
                 'Please look up {w}.','Find the meaning of {w}.','Dictionary lookup: {w}.')
EVAL_PROMPTS = ('Define {w}.', 'What does {w} mean?')


def checkpoint_tokenizer(step):
    p = G.run_file(str(step),'tokenizer.json')
    return Tokenizer.from_file(str(p))


def validation_window(ids,mask,minimum=513):
    """Repeat whole validation documents; never truncate or mix split contents."""
    if not ids or len(ids)!=len(mask):
        raise ValueError('nonempty validation tokens and matching mask required')
    copies=max(1,(minimum+len(ids)-1)//len(ids))
    return ids*copies,mask*copies,copies


def prepare(base, out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    text = read_entries()
    tok = checkpoint_tokenizer(base)
    encode = lambda s:tok.encode(s,add_special_tokens=False).ids
    entries = [(encode(' '+w),encode(' '+d)) for w,d in text.items()]
    step = out/'prepared/step_00000'
    merge(str(base),str(step),tools=('dictionary',),configs={'dictionary':dict(entries=entries)})
    ts = TL.Toolset.load(step)
    lay = ts.get('dictionary').lay
    tok = checkpoint_tokenizer(step)
    encode = lambda s:tok.encode(s,add_special_tokens=False).ids
    tm = template(tok)
    train_words = sorted(set(text)-set(TEST)-set(VALID))
    assert len(train_words)==35
    data = out/'dataset'; data.mkdir()
    stats = {}
    for split,words,patterns in [('train',train_words,TRAIN_PROMPTS),('valid',VALID,EVAL_PROMPTS)]:
        docs,mask,records = [],[],[]
        for word in words:
            for pattern in patterns:
                question = pattern.format(w=word)
                w = Writer(ts)
                w.put([0,tm['user'],*encode(' '+question),tm['end'],tm['assistant']])
                w.put(lay.call(encode(' '+word)),True)
                w.put([tm['end']],True)
                # Real exported circuit must certify every force/silence position.
                decoder = ts.get('dictionary').net.decoder()
                spec = ts.get('dictionary').spec()
                for token in w.ids:
                    want = spec.feed(token)
                    code,fire,nf = decoder.step(token)
                    got = decoder.net.decode_code(code) if fire else None
                    assert got==want
                if split=='train':
                    decoded = tok.decode(w.ids,skip_special_tokens=False)
                    import re
                    assert not any(re.search(r'\b'+key+r'\b',decoded) for key in TEST)
                records.append(dict(word=word,question=question,tokens=len(w.ids),trained=sum(w.mask)))
                docs.extend(w.ids+[0]); mask.extend(w.mask+[0])
        # Native validation reads complete B*T windows plus the next target.
        # Repeat only validation documents to provide at least 513 tokens for
        # the bounded 2x128 pilot; no training or test keys are added.
        copies=1
        if split=='valid': docs,mask,copies=validation_window(docs,mask)
        D.write_tokens(data/f'{split}.bin',docs,vocabulary=ts.V)
        np.asarray(mask,np.uint8).tofile(data/f'{split}.mask.bin')
        stats[split]=records
    shutil.copy2(step/'tokenizer.json',data/'tokenizer.json')
    D.write_meta(data,dict(kind='dictionary-policy',train_words=train_words,valid_words=VALID,test_words=TEST,
                           forced_definitions_trained=False,valid_repeated_for_window_length=True,valid_repeat_factor=copies))
    D.validate_dataset(data,ts.V,padding=ts.padding,provenance=dict(kind='dictionary-policy',seed=7))
    artifacts=out/'artifacts'
    N.export_toolset(step,artifacts,capacity=128)
    build((ROOT/'examples/hybrid_int_train.tern').read_text(),out/'train',str(ROOT/'examples/hybrid_int_train.tern'))
    build((ROOT/'examples/dictionary_policy_run.tern').read_text(),out/'evaluate',str(ROOT/'examples/dictionary_policy_run.tern'))
    manifest=dict(base=str(Path(base).resolve()),prepared=str(step),model_cfg=np.load(step/'cfg.npy').tolist(),
                  train_words=train_words,valid_words=VALID,test_words=TEST,training_documents=len(stats['train']),
                  valid_documents=len(stats['valid']),training_tokens=sum(r['tokens']+1 for r in stats['train']),
                  valid_repeat_factor=copies,
                  forced_definition_targets=0,heldout_key_strings_absent_from_training=True,
                  source_files_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
                     ('examples/wire/dictionary_tool_net.tern','examples/dictionary_policy_run.tern','tfs/dictionary.py',
                      'scripts/research_dictionary/policy.py')},
                  stats=stats,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    (out/'experiment.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def evaluate(step, out, label, words=None, artifacts=None, definitions=None,cases=None,max_generated=40):
    step=Path(step).resolve()
    out=Path(out).resolve()
    manifest=json.loads((out/'experiment.json').read_text())
    tok=checkpoint_tokenizer(step)
    encode=lambda s:tok.encode(s,add_special_tokens=False).ids
    tm=template(tok)
    text=definitions or read_entries()
    ts=TL.Toolset.load(step); lay=ts.get('dictionary').lay
    if definitions is not None:
        from tfs.dictionary import Layout
        lay=Layout(lay.lo,[(encode(' '+w),encode(' '+d)) for w,d in text.items()])
    if cases is None:
        if words is None: words=[*TEST,*manifest['train_words'][:3]]
        cases=[dict(word=w,question=pattern.format(w=w),heldout=w in TEST) for w in words for pattern in EVAL_PROMPTS]
    prefixes=[[0,tm['user'],*encode(' '+c['question']),tm['end'],tm['assistant']] for c in cases]
    folder=out/label; folder.mkdir(exist_ok=True)
    mat=np.zeros((len(cases),max(map(len,prefixes))),np.int64)
    for i,prefix in enumerate(prefixes): mat[i,:len(prefix)]=prefix
    np.save(folder/'prefixes.npy',mat); np.save(folder/'lengths.npy',np.array(list(map(len,prefixes)),np.int64))
    command=[str(out/'evaluate'),str(step),str(artifacts or out/'artifacts'),str(folder/'prefixes.npy'),
             str(folder/'lengths.npy'),str(folder/'result.npy'),str(tm['end']),str(max_generated)]
    (folder/'command.json').write_text(json.dumps(command,indent=2))
    with (folder/'stdout.log').open('w') as stdout,(folder/'stderr.log').open('w') as stderr:
        p=subprocess.run(command,cwd=folder,env={**os.environ,'TERN_DEVICE':'gpu','TERN_GPU_LOG':'1',
                         'TERN_GC_MAX_MB':'2048','TERN_GC_GROWTH':'2'},
                         stdout=stdout,stderr=stderr,timeout=1200)
    assert p.returncode==0,(folder/'stderr.log').read_text()[-4000:]
    rows=np.load(folder/'result.npy')
    reports=[]
    for case,prefix,record in zip(cases,prefixes,rows):
        record=record[record[:,0]>=0]
        generated=record[len(prefix)-1:,1].tolist()
        call=lay.call(encode(' '+case['word']))
        expected=[*call,*encode(' '+text[case['word']]),lay.DONE,tm['end']]
        from tfs.dictionary import Spec
        spec=Spec(lay)
        for input_token,_,force,target in record:
            want=spec.feed(int(input_token))
            assert bool(force)==(want is not None)
            if want is not None: assert int(target)==want
        exact_call=generated[:len(call)]==call
        forced_answer=[*encode(' '+text[case['word']]),lay.DONE]
        if exact_call: assert not record[len(prefix)-1:len(prefix)-1+len(call),2].any()
        reports.append({**case,'call_exact':exact_call,'call_tokens_model_selected':exact_call,
                        'definition_exact':exact_call and generated[len(call):len(call)+len(forced_answer)]==forced_answer,
                        'episode_exact':generated==expected,
                        'generated':generated,'decoded':tok.decode(generated,skip_special_tokens=False),
                        'forced_tokens':int(record[:,2].sum())})
    report=dict(model_step=str(step),heldout_calls=sum(r['call_exact'] for r in reports if r['heldout']),
                heldout_total=sum(r['heldout'] for r in reports),train_calls=sum(r['call_exact'] for r in reports if not r['heldout']),
                train_total=sum(not r['heldout'] for r in reports),exact_episodes=sum(r['episode_exact'] for r in reports),
                heldout_exact_definitions=sum(r['definition_exact'] for r in reports if r['heldout']),
                heldout_exact_episodes=sum(r['episode_exact'] for r in reports if r['heldout']),
                total=len(reports),native_force_parity=True,model_cfg=np.load(G.run_file(str(step),'cfg.npy')).tolist(),
                dictionary_artifacts_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                             for p in Path(artifacts or out/'artifacts').glob('*.npy')},results=reports)
    (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2),flush=True)
    return report


def counterfactual(step,out,word='ephemeral'):
    """Same model, same question, changed compiled definition only."""
    out=Path(out).resolve();step=Path(step).resolve()
    text=read_entries()
    if word not in text: raise ValueError('counterfactual key must be in dictionary')
    text[word]='a definition changed only in the compiled dictionary'
    tok=checkpoint_tokenizer(step)
    enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    old=TL.Toolset.load(step)
    ts=TL.Toolset.plan(old.v0,['dictionary'],configs={'dictionary':dict(entries=[(enc(' '+w),enc(' '+d)) for w,d in text.items()])},
                       group_size=G.load_cfg(str(step)).V//G.load_cfg(str(step)).NG)
    assert ts.V==old.V and ts.get('dictionary').lo==old.get('dictionary').lo
    folder=out/f'changed-dictionary-{word}';folder.mkdir()
    ts.export(folder,log=lambda *_:None)
    artifacts=out/f'changed-artifacts-{word}'
    N.export_toolset(folder,artifacts,capacity=128)
    report=evaluate(step,out,f'counterfactual-{word}',words=[word],artifacts=artifacts,definitions=text)
    report['counterfactual_key']=word
    report['control_selection']='predeclared key' if word=='ephemeral' else 'posthoc execution control; does not change heldout score'
    (out/f'counterfactual-{word}'/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','evaluate','counterfactual'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--step',type=Path,required=True)
    p.add_argument('--label',default='evaluation')
    p.add_argument('--counter-word',default='ephemeral')
    a=p.parse_args()
    if a.action=='prepare': prepare(a.step,a.out)
    elif a.action=='evaluate': evaluate(a.step,a.out,a.label)
    else: counterfactual(a.step,a.out,a.counter_word)
