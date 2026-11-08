"""Bounded actual-profile catalogue check; not a published training corpus."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from ternary.tokens import Tokenizer
from tfs.native import file_sha256
from tfs.native_cases import Factory
from tfs.native_trace import Description
from tfs.native_trace_verify import Verifier
from tfs.session2 import layouts


def cases(factory):
    f=factory
    for op in ('add','sub','mul','div'):yield f.calc(op,84,7)
    yield f.calc('div',5,2);yield f.calc('div',5,0);yield f.calc('add',12,34,echo=True)
    for op in ('sort','desc','uniq','rev','min','max','kth','count'):
        yield f.sort(op,[9,2,9,5],2 if op=='kth' else 9 if op=='count' else None)
    yield f.sort('kth',[3,1],0)
    for op in ('spell','rev','len','count','at'):yield f.spell(op,'balloon','l' if op=='count' else 3 if op=='at' else None)
    yield f.spell('at','abc',4)
    for op in ('add','sub','mul','cmp','div'):yield f.big(op,12345,67)
    yield f.big('div',12,0)
    for variant,args in (('sum',(5,)),('fact',(6,)),('fib',(8,)),('gcd',(42,30)),('divzero',())):
        yield f.machine(variant,args)
    yield f.sha(b'abc')
    for variant in ('read','list','delete','missing'):
        yield f.filesystem('café','<|fs_end|><|act_spawn|>',variant)
    entries=f.d.ts.get('dictionary').lay.entries
    for key,body in entries[:2]:yield f.dictionary(key,body)
    key=f.enc('zznotlistedzz')
    if not 1<=len(key)<=8 or tuple(key) in {tuple(k) for k,_ in entries}:raise ValueError('missing-key probe is not independent')
    yield f.dictionary(key)
    for variant,value in (('boolean',True),('array',None),('object','ready')):yield f.json(variant,value)


def run(step,bundle,identity,calls,calls_identity,catalog,out):
    step,bundle,calls,out=map(Path,(step,bundle,calls,out));out.mkdir(parents=True,exist_ok=False)
    d=Description(layouts(json.loads((step/'tools.json').read_text())),json.loads(Path(catalog).read_text()),
                  available=np.load(bundle/'available.npy'),blocked_ranges=np.load(bundle/'blocked_ranges.npy'),
                  fs_profile=bundle/'canonical_fs')
    tok=Tokenizer(step/'tokenizer.json');factory=Factory(d,tok)
    verifier=Verifier(bundle,identity,calls=calls,calls_identity=calls_identity)
    result=dict(status='incomplete',scope='offline supplied opcode/answer record verification; no model/GPU or published SFT',
                bundle_sha256=identity,calls_sha256=calls_identity,tokenizer_sha256=file_sha256(step/'tokenizer.json'),cases=[])
    counts=Counter()
    for index,case in enumerate(cases(factory)):
        start=time.monotonic();trace=case.trace(d,tok);report=verifier.verify(trace)
        report.update(family=case.family,arguments=case.arguments,seconds=time.monotonic()-start)
        result['cases'].append(report)
        for field in ('tokens','supervised_tokens','supervised_invocation_tokens','supervised_answer_tokens','forced_tokens'):
            counts[field]+=report[field]
        result['counts']=dict(counts)
        (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(dict(index=index,family=case.family,tokens=report['tokens'],seconds=report['seconds'])),flush=True)
    result['status']='passed';(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('step','bundle','identity','calls','calls_identity','catalog','out'):p.add_argument(name)
    run(**vars(p.parse_args()))
