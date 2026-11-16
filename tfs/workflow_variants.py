"""Dependent native workflow plans with independently computed stage results.

Every plan has five requested operations; retention cases use a complete prefix
and its own final answer. No copy companion supplies a counted operation.
"""
import hashlib
import json
import math
import numpy as np
from .native_cases import Call,Case

FAMILIES=('numeric_varied','list_chain','spelling_varied','filesystem_varied',
          'json_varied','big_text_filesystem','dictionary_varied','sha_retention')


def choose(rng,values):return values[int(rng.integers(len(values)))]
def word(rng,n):return ''.join(chr(97+int(x)) for x in rng.integers(0,26,n))


def scalar(f,kind,value,rng):
    op=choose(rng,('add','sub','mul','div') if kind=='calc' else ('add','sub','mul'))
    if op=='sub':b=int(rng.integers(0,min(value,9)+1));result=value-b
    elif op=='div':
        divisors=[x for x in range(2,min(value,9)+1) if value%x==0]
        b=choose(rng,divisors) if divisors else 1;result=value//b
    elif op=='mul':b=int(rng.integers(2,5));result=value*b
    else:b=int(rng.integers(1,10));result=value+b
    case=getattr(f,kind)(op,value,b)
    verbs={'add':f'add {b} to the preceding integer result','sub':f'subtract {b} from the preceding integer result',
           'mul':f'multiply the preceding integer result by {b}','div':f'divide the preceding integer result by {b} exactly'}
    case.question=f'Use the {"calculator" if kind=="calc" else "big-integer tool"} to {verbs[op]}'
    return case,result


def list_step(f,items,rng,aggregate=False):
    op=choose(rng,('min','max','kth','count') if aggregate else ('sort','desc','rev','uniq'))
    arg=(int(rng.integers(1,len(items)+1)) if op=='kth' else choose(rng,items) if op=='count' else None)
    if op=='sort':value=sorted(items)
    elif op=='desc':value=sorted(items,reverse=True)
    elif op=='rev':value=items[::-1]
    elif op=='uniq':value=sorted(set(items))
    elif op=='min':value=min(items)
    elif op=='max':value=max(items)
    elif op=='kth':value=sorted(items,reverse=True)[arg-1]
    else:value=items.count(arg)
    return f.sort(op,items,arg),value


def fs_step(f,op,path='',text='',slot=0,entries=(),overwrite=False):
    l=f.d.tools[0].lay
    if op=='write':
        tokens=[l.WRITE,*f.enc(path),l.TEXT,*f.enc(text),l.END]
        expected=[l.ok(slot) if overwrite else l.new(slot)];answer=f'The file {path!r} contains {text!r}.'
    elif op=='read':
        tokens=[l.READ,*f.enc(path),l.END];expected=[l.DATA,*f.byte(text),l.DONE]
        answer=f'The stored text is {text!r}.'
    elif op=='delete':
        tokens=[l.DELETE,*f.enc(path),l.END];expected=[l.dele(slot)];answer=f'The file {path!r} was deleted.'
    elif op=='list':
        tokens=[l.LIST,l.END];expected=[]
        for i,key in entries:expected.extend([l.item(i),*f.byte(key)])
        expected.append(l.DONE);answer='The file list is '+repr([key for _,key in entries])+'.'
    else:raise ValueError('unsupported filesystem recipe operation')
    return Case('fs.'+op,'',answer,[Call('fs',tokens,'tokens',expected)],
                dict(op=op,path=path,text=text,slot=slot,entries=list(entries),overwrite=overwrite))


def recipe(f,family,rng,call_count=5):
    if family not in FAMILIES or call_count not in (2,3,4,5):raise ValueError('implemented family and2–5 calls required')
    steps=[];entities=()
    if family=='numeric_varied':
        variant=choose(rng,('sum','fact','gcd','fib'))
        n=int(rng.integers(2,5 if variant=='fact' else 9));args=[n]
        if variant=='gcd':args.append(int(rng.integers(2,25)));value=math.gcd(*args)
        elif variant=='sum':value=n*(n+1)//2
        elif variant=='fact':value=math.factorial(n)
        else:
            a,b=0,1
            for _ in range(n):a,b=b,a+b
            value=a
        steps=[f.machine(variant,args)]
        steps[0].question=({'sum':f'Use the VM to sum integers 1 through {n}',
                            'fact':f'Use the VM to compute the factorial of {n}',
                            'fib':f'Use the VM to compute Fibonacci number {n}, with F0=0 and F1=1',
                            'gcd':f'Use the VM to compute the greatest common divisor of {n} and {args[-1]}'}[variant])
        stage,value=scalar(f,'calc',value,rng);steps.append(stage)
        stage,value=scalar(f,'big',value,rng);steps.append(stage)
        previous=value;other=int(rng.integers(1,30));stage,value=list_step(f,[value,other,value],rng,True)
        if stage.arguments['op']=='count' and stage.arguments['arg']==previous:
            stage.question=stage.question.replace(f'occurrences of {previous}', 'occurrences of the preceding integer result')
        stage.question=stage.question.replace(str(stage.arguments['items']),f'the list consisting of the preceding result, {other}, and the preceding result again')
        steps.append(stage);stage,value=scalar(f,'calc',value,rng);steps.append(stage)
    elif family=='list_chain':
        items=list(map(int,rng.integers(0,20,int(rng.integers(4,9)))))
        stage,items=list_step(f,items,rng);steps.append(stage)
        stage,items=list_step(f,items,rng);stage.question=stage.question.replace(str(stage.arguments['items']),'the returned list');steps.append(stage)
        stage,value=list_step(f,items,rng,True);stage.question=stage.question.replace(str(stage.arguments['items']),'the returned list');steps.append(stage)
        stage,value=scalar(f,'calc',value,rng);steps.append(stage)
        stage,value=scalar(f,'big',value,rng);steps.append(stage)
    elif family=='spelling_varied':
        value=word(rng,int(rng.integers(2,min(12,f.d.ts.get('spell').lay.M)+1)))
        op=choose(rng,('spell','rev'));steps=[f.spell(op,value)];value=value[::-1] if op=='rev' else value
        op=choose(rng,('spell','rev','at'));arg=int(rng.integers(1,len(value)+1)) if op=='at' else None
        stage=f.spell(op,value,arg);stage.question=stage.question.replace('"'+value+'"','the returned text');steps.append(stage)
        value=value[::-1] if op=='rev' else value[arg-1] if op=='at' else value
        op=choose(rng,('len','count'));arg=choose(rng,list(value)) if op=='count' else None
        stage=f.spell(op,value,arg);stage.question=stage.question.replace('"'+value+'"','the returned text');steps.append(stage)
        value=len(value) if op=='len' else value.count(arg)
        stage,value=scalar(f,'calc',value,rng);steps.append(stage)
        stage,value=scalar(f,'big',value,rng);steps.append(stage)
    elif family=='sha_retention':
        value=rng.integers(0,256,int(rng.integers(1,33)),dtype=np.uint8).tobytes()
        for i in range(5):
            stage=f.sha(value)
            if i:stage.question='Hash the preceding digest as 32 raw bytes with SHA-256, not its hexadecimal text'
            steps.append(stage);value=hashlib.sha256(value).digest()
    else:
        path=word(rng,8);text=word(rng,int(rng.integers(3,12)))
        if family=='filesystem_varied':
            path2=path+'x'
            steps=[fs_step(f,'write',path,text),fs_step(f,'list',entries=[(0,path)]),fs_step(f,'read',path,text),
                   fs_step(f,'write',path2,text,slot=1),fs_step(f,'list',entries=[(0,path),(1,path2)])]
            clauses=[f'Write {text!r} to session file {path!r}',
                     'list session files','read the path returned by the listing',
                     'write the exact text just read to a new path formed by appending x to that listed path',
                     'list session files again to confirm both paths']
        else:
            if family=='json_varied':
                variant=choose(rng,('boolean','array','object'))
                value=bool(rng.integers(2)) if variant=='boolean' else [choose(rng,[True,False,None]) for _ in range(int(rng.integers(1,5)))] if variant=='array' else text
                first=f.json(variant,value);text=json.dumps({value:True} if variant=='object' else value,separators=(',',':'))
                noun='compact JSON text'
            elif family=='big_text_filesystem':
                op=choose(rng,('div','cmp'));a=int(rng.integers(0,30));b=int(rng.integers(1,30))
                first=f.big(op,a,b);text=first.calls[0].expected
                noun='exact result text (quotient followed by r and remainder for division; lt, gt, or same for comparison)'
            elif family=='dictionary_varied':
                entries=getattr(f,'workflow_dictionary',f.d.ts.get('dictionary').lay.entries)
                entries=[(key,body) for key,body in entries if 1<=len(f.tokenizer.decode(body).encode())<=64]
                if not entries:raise ValueError('no split dictionary entity within bounded file payload')
                key,body=choose(rng,entries);first=f.dictionary(list(key),list(body));text=f.tokenizer.decode(body)
                entities=first.entity_ids;noun='exact returned definition'
            else:raise ValueError('unimplemented workflow family')
            steps=[first,fs_step(f,'write',path,text),fs_step(f,'read',path,text),fs_step(f,'delete',path),fs_step(f,'list')]
            clauses=[first.question,f'write the {noun} to session file {path!r}',
                     'read that file','delete the file just read','list session files to confirm the deletion']
        for stage,clause in zip(steps,clauses):stage.question=clause
    if len(steps)!=5 or any(len(s.calls)!=1 or s.calls[0].kind=='echo' for s in steps):raise AssertionError('five effectful single-call stages required')
    arguments=dict(plan=[dict(family=s.family,arguments=s.arguments) for s in steps])
    question=f'Use exactly {call_count} tool calls: '+ '; then '.join(s.question.rstrip('.') for s in steps[:call_count])+'.'
    return Case(f'native{call_count}.'+family,question,steps[call_count-1].answer,
                [s.calls[0] for s in steps[:call_count]],arguments,entities)
