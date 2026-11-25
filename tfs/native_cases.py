"""Offline bounded tasks with independently computed final-answer checks.

All opcodes use the pinned layouts. Production computation remains compiled
Tern; these Python definitions generate and check data, never serve requests.
"""
from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np

from ternary.tokens import build_prompt
from . import bignum,vm
from .native_trace import Trace


class OrdinaryEncoder:
    """Single-worker borrowed tokenizer; avoid duplicating the large BPE heap."""
    def __init__(self,tokenizer):self.tokenizer=tokenizer.tok

    def encode(self,text,add_special_tokens=False):
        previous=self.tokenizer.encode_special_tokens
        try:
            # In tokenizers this flag asks the model to encode the spelling of
            # special tokens as ordinary pieces instead of matching their IDs.
            self.tokenizer.encode_special_tokens=True
            return self.tokenizer.encode(text,add_special_tokens=add_special_tokens)
        finally:self.tokenizer.encode_special_tokens=previous


@dataclass
class Call:
    kind: str
    tokens: list
    check: str
    expected: object


@dataclass
class Case:
    family: str
    question: str
    answer: str
    calls: list
    arguments: dict
    entity_ids: tuple=()

    def trace(self,description,tokenizer,*,max_tokens=1536):
        trace=Trace(description,max_tokens=max_tokens)
        prefix,_,_=build_prompt(tokenizer,[dict(role='user',content=self.question)])
        if not prefix or prefix[0]!=0:raise ValueError('native corpus requires the shared BOS chat renderer')
        trace.feed(0,channel='prompt')
        trace.put(prefix[1:],role=2,outer=0,channel='prompt')
        for call in self.calls:
            start=len(trace.ids)
            trace.put(call.tokens,trained=True)
            actual=[row['token'] for row in trace.rows[start:] if row['role']==1]
            lay=description.ts.get(call.kind).lay
            if call.check=='tokens':
                if actual!=call.expected:raise ValueError(call.kind+' independent response differs')
            elif call.check=='big':
                answer=bignum.answer_of(lay,actual)
                text=None if answer is None else lay.text(answer)
                if text!=call.expected:raise ValueError('big independently computed answer differs')
            elif call.check=='sha':
                at=actual.index(lay.ANS)
                answer=bytes(lay.byte(token) for token in actual[at+1:at+33])
                if answer.hex()!=call.expected:raise ValueError('SHA hashlib digest differs')
            else:raise ValueError('unknown independent call check')
        ordinary=getattr(tokenizer,'native_ordinary',None)
        if ordinary is None:raise ValueError('grounded answer encoder must have added-token recognition disabled')
        answer=ordinary.encode(self.answer,add_special_tokens=False).ids
        if any(token>=description.ts.v0 or token==0 for token in answer):
            raise ValueError('assistant literal answer contains an unbound control token')
        end=tokenizer.tok.token_to_id('<|end|>')
        if end is None:raise ValueError('native corpus requires chat-v1 role tokens')
        trace.put([*answer,end],trained=True,channel='answer')
        trace.finish()
        return trace


class Factory:
    def __init__(self,description,tokenizer):
        self.d,self.tokenizer=description,tokenizer
        self.ordinary=OrdinaryEncoder(tokenizer)
        tokenizer.native_ordinary=self.ordinary
        self.byte_ids=np.load(description.fs_profile/'codec/byte_token_ids.npy')

    def enc(self,text):
        ids=self.ordinary.encode(text,add_special_tokens=False).ids
        if any(token>=self.d.ts.v0 or token==0 for token in ids):
            raise ValueError('literal text must use ordinary base pieces')
        return ids

    def byte(self,text):return [int(self.byte_ids[value]) for value in text.encode()]

    def calc(self,op,a,b,*,echo=False):
        if not 0<=a<10**8 or not 0<=b<10**8:raise ValueError('calculator task exceeds frozen operand bounds')
        lay=self.d.ts.get('calc').lay
        value={'add':lambda:a+b,'sub':lambda:a-b,'mul':lambda:a*b,
               'div':lambda:a//b if b and a%b==0 else None}[op]()
        expected=[lay.ERR] if value is None else ([lay.minus] if value<0 else [])+lay.number(abs(value))+[lay.DONE]
        calls=[Call('calc',lay.call(a,op,b),'tokens',expected)]
        if echo:
            e=self.d.ts.get('echo').lay
            calls.append(Call('echo',[e.RES],'tokens',[e.NONE] if value is None else expected[:-1]+[e.END]))
        symbol={'add':'+','sub':'-','mul':'*','div':'/'}[op]
        return Case('calc.'+op+('->echo' if echo else ''),
                    f'What is {a} {symbol} {b} as an exact integer result?'+(' Copy the computed result once.' if echo else ''),
                    f'The result is {value}.' if value is not None else 'The calculator reports an error: division requires a nonzero divisor and an exact integer result.',
                    calls,dict(op=op,a=a,b=b,echo=echo))

    def sort(self,op,items,arg=None):
        lay=self.d.ts.get('sort').lay
        if op=='sort':answer=sorted(items)
        elif op=='desc':answer=sorted(items,reverse=True)
        elif op=='uniq':answer=sorted(set(items))
        elif op=='rev':answer=items[::-1]
        elif op=='min':answer=[min(items)]
        elif op=='max':answer=[max(items)]
        elif op=='count':answer=[items.count(arg)]
        else:answer=[sorted(items,reverse=True)[arg-1]] if 1<=arg<=len(items) else None
        expected=lay.answer(answer) if answer is not None else [lay.ERR]
        intent={'sort':'Sort ascending','desc':'Sort descending','uniq':'List distinct values in ascending order from',
                'rev':'Reverse','min':'Find the minimum of','max':'Find the maximum of',
                'kth':f'Find the {arg}-th largest value, counting repeats, in','count':f'Count occurrences of {arg} in'}[op]
        question=f'{intent} {items}.'
        return Case('sort.'+op,question,f'The result is {answer}.' if answer is not None else 'The list tool reports an error: the requested rank is outside the list.',
                    [Call('sort',lay.call(op,items,arg),'tokens',expected)],dict(op=op,items=items,arg=arg))

    def spell(self,op,word,arg=None):
        lay=self.d.ts.get('spell').lay
        value={'spell':word,'rev':word[::-1],'len':str(len(word)),
               'count':str(word.count(arg)) if isinstance(arg,str) else None,
               'at':word[arg-1] if isinstance(arg,int) and 1<=arg<=len(word) else None}[op]
        if value is None:expected=[lay.ERR]
        else:expected=[lay.digits[int(c)] if c.isdigit() else lay.letters[ord(c)-97] for c in value]+[lay.DONE]
        argument=lay.own_letters[ord(arg)-97] if op=='count' else arg
        question={'spell':f'Spell the letters of "{word}" in order.', 'rev':f'Write "{word}" backwards.',
                  'len':f'How many letters are in "{word}"?', 'count':f'How many times does {arg!r} occur in "{word}"?',
                  'at':f'What is letter {arg}, counting from one, in "{word}"?'}[op]
        return Case('spell.'+op,question,
                    f'The result is {value}.' if value is not None else 'The spelling tool reports an error: the requested position is outside the word.',
                    [Call('spell',lay.call(op,lay.word(word),argument),'tokens',expected)],dict(op=op,word=word,arg=arg))

    def big(self,op,a,b):
        digits_a,digits_b=len(str(a)),len(str(b))
        limit_a,limit_b=(6,6) if op=='mul' else (12,6) if op=='div' else (12,12)
        if min(a,b)<0 or digits_a>limit_a or digits_b>limit_b:
            raise ValueError('big-integer task exceeds frozen candidate operand bounds')
        lay=self.d.ts.get('big').lay
        if op=='add':value=str(a+b)
        elif op=='sub':value=str(a-b)
        elif op=='mul':value=str(a*b)
        elif op=='cmp':value='lt' if a<b else 'gt' if a>b else 'same'
        else:value=f'{a//b}r{a%b}' if b else None
        return Case('big.'+op,f'Compute exact big-integer {op} for {a} and {b}.',
                    f'The result is {value}.' if value is not None else 'The big-integer tool reports an error: division by zero.',
                    [Call('big',lay.call(a,op,b),'big',value)],dict(op=op,a=a,b=b))

    def machine(self,variant,args):
        lay=self.d.ts.get('vm').lay
        if variant=='divzero':program=[('set','a',args[0] if args else 1),('div','a',0)];value=None
        else:
            program=vm.PROGRAMS[variant](*args)
            n=args[0]
            if variant=='sum':value=n*(n+1)//2
            elif variant=='fact':value=math.factorial(n)
            elif variant=='gcd':value=math.gcd(*args)
            else:
                a,b=0,1
                for _ in range(n):a,b=b,a+b
                value=a
        code=lay.encode(program);expected=vm.execute(lay,code,max_steps=200)
        if len(expected)>900:raise ValueError('VM positive trace exceeds candidate budget')
        if value is None:
            if expected!=[lay.ERR] and expected[-1]!=lay.ERR:raise ValueError('VM error interpreter mismatch')
        else:
            at=expected.index(lay.HALT)
            if expected[at+1:]!=lay.number(value)+[lay.DONE]:raise ValueError('VM independent numeric answer differs')
        return Case('vm.'+variant,f'Compute {variant} with arguments {list(args)} using a traced integer program.',
                    f'The result is {value}.' if value is not None else 'The native VM reports an error: division by zero.',
                    [Call('vm',[lay.RUN,*code,lay.GO],'tokens',expected)],dict(variant=variant,args=list(args)))

    def sha(self,payload):
        if not 0<=len(payload)<=55:raise ValueError('candidate SHA message must fit one padding block')
        lay=self.d.ts.get('sha').lay;digest=hashlib.sha256(payload).hexdigest()
        return Case('sha.sha256',f'Compute SHA-256 on the exact bytes given by hexadecimal {payload.hex()!r}.',
                    f'The SHA-256 digest is {digest}.',[Call('sha',lay.call(payload),'sha',digest)],dict(payload_hex=payload.hex()))

    def filesystem(self,key,text,variant='read'):
        lay=self.d.tools[0].lay;keybytes=self.byte(key);body=self.byte(text)
        if not 1<=len(key.encode())<=32 or len(text.encode())>128:raise ValueError('FS curriculum field bound exceeded')
        write=Call('fs',[lay.WRITE,*self.enc(key),lay.TEXT,*self.enc(text),lay.END],'tokens',[lay.new(0)])
        read=Call('fs',[lay.READ,*keybytes,lay.END],'tokens',[lay.DATA,*body,lay.DONE])
        if variant=='read':calls=[write,read];answer=f'The stored text is: {text}'
        elif variant=='list':
            calls=[write,Call('fs',[lay.LIST,lay.END],'tokens',[lay.item(0),*keybytes,lay.DONE])]
            answer=f'The file list contains: {key}'
        elif variant in ('delete','delete_list','delete_only'):
            calls=[write,Call('fs',[lay.DELETE,*keybytes,lay.END],'tokens',[lay.dele(0)])]
            if variant=='delete':calls.append(Call('fs',[lay.READ,*keybytes,lay.END],'tokens',[lay.NONE]))
            if variant=='delete_list':calls.append(Call('fs',[lay.LIST,lay.END],'tokens',[lay.DONE]))
            answer={'delete':'The file was deleted; reading it returns no file.',
                    'delete_list':'The file was deleted; the file list is empty.',
                    'delete_only':'The file was deleted successfully.'}[variant]
        elif variant=='missing':
            calls=[Call('fs',[lay.READ,*keybytes,lay.END],'tokens',[lay.NONE])]
            answer='The file does not exist in this session.'
        else:raise ValueError('unknown FS curriculum variant')
        return Case('fs.'+variant,f'In the session filesystem, {variant} the file {key!r}'+
                    (f' after writing the exact text {text!r}.' if variant!='missing' else '.'),
                    answer,calls,dict(key=key,text=text,variant=variant))

    def chained_calc(self,op1,op2,a,b,c):
        first=self.calc(op1,a,b)
        value={'add':a+b,'sub':a-b,'mul':a*b,'div':a//b if b and a%b==0 else None}[op1]
        if value is None or value<0:raise ValueError('chained calculator requires a nonnegative first result')
        second=self.calc(op2,value,c)
        result=Case('calc.'+op1+'->calc.'+op2,
                    f'First calculate {op1}({a}, {b}); then calculate {op2} of that result and {c}.',
                    second.answer,[*first.calls,*second.calls],dict(op1=op1,op2=op2,a=a,b=b,c=c))
        return result

    def dictionary(self,key,body=None):
        lay=self.d.ts.get('dictionary').lay
        keytext=self.tokenizer.decode(key)
        if body is None:expected=[lay.NONE];answer='The dictionary has no entry for that exact token key.';entities=()
        else:
            expected=[*body,lay.DONE];answer='According to the dictionary: '+self.tokenizer.decode(body)
            entities=(hashlib.sha256(np.asarray(body,dtype='<u4').tobytes()).hexdigest(),)
        return Case('dictionary.lookup',f'Look up {keytext!r} in the session dictionary.',answer,
                    [Call('dictionary',lay.call(key),'tokens',expected)],dict(key=key),entities)

    def json(self,variant,value):
        lay=self.d.ts.get('json').lay
        if variant=='boolean':middle=[lay.TRUE if value else lay.FALSE];rendered='true' if value else 'false'
        elif variant=='array':
            values=[True,False,None] if value is None else value
            middle=[lay.AO[1]]
            for i,item in enumerate(values):
                if i:middle.append(lay.COMMA)
                middle.append(lay.TRUE if item is True else lay.FALSE if item is False else lay.NULL)
            middle.append(lay.AC[1]);rendered=json.dumps(values,separators=(',',':'))
        elif variant=='object':
            middle=[lay.OO[1],lay.KEY,*self.enc(value),lay.Q,lay.COLON,lay.TRUE,lay.OC[1]]
            rendered=json.dumps({value:True},separators=(',',':'))
        else:raise ValueError('unsupported native JSON curriculum variant')
        return Case('json.'+variant,f'Use the native JSON region to represent {rendered}.',f'The JSON value is {rendered}.',
                    [Call('json',[lay.BEGIN,*middle,lay.END],'tokens',[])],dict(variant=variant,value=value))
