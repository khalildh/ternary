"""Joint curriculum: compiled actors plus a mid-forward exact addition skill.

Each training row is one actor's logical conversation. Forced prompt/result
copies and numeric skill results are excluded from loss. Child actor programs,
question arguments, publication, and stopping are learned. Every logical row is
paired across inline/token skill delivery using the same checkpoint.
"""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from ternary.paths import ROOT
from . import region
from .mid_skill_data import codebooks

BOS,ASK,GO,PUBLISH,RET,RESULT,DONE,ERROR,QUOTE,QEND,PAD,UNKNOWN=range(12)
BOOK_A,BOOK_B,BOOK_RAW,PLUS,EQ,DELEGATE,NEST,SIBLINGS,CHAIN,THEN,DEEP=range(12,23)
NUM,LABEL,V,WIDTH,SEQ,CUT=23,54,85,128,40,1
BOOKS=codebooks()


def leaf(a,b,book):
    return [BOS,BOOK_A+book,NUM+a,PLUS,NUM+b,EQ]


def prompt(case):
    kind,a,b,book,*rest=case
    if kind=='leaf':return leaf(a,b,book)
    if kind in ('delegate','nested','deep'):
        return [BOS,{'delegate':DELEGATE,'nested':NEST,'deep':DEEP}[kind],BOOK_A+book,NUM+a,PLUS,NUM+b,QEND]
    if kind=='siblings':
        c,d=rest
        return [BOS,SIBLINGS,BOOK_A+book,NUM+a,PLUS,NUM+b,THEN,NUM+c,PLUS,NUM+d,QEND]
    if kind=='chain':
        return [BOS,CHAIN,BOOK_A+book,NUM+a,PLUS,NUM+b,THEN,NUM+rest[0],QEND]
    raise ValueError(kind)


def encoded(value,book):
    return NUM+value if book==2 else LABEL+int(BOOKS[book,value])


def teacher(case,mode,depth=0,inline_stage='publish'):
    """(logical tokens, target mask, children, published IDs, skill-shift sites)."""
    kind,a,b,book,*rest=case
    tokens=prompt(case);mask=[0]*len(tokens);children=[];sites={}
    def put(xs,learned=True):
        tokens.extend(xs);mask.extend([int(learned)]*len(xs))
    def call(sub):
        put([ASK,*prompt(sub),GO])
        if depth==2:
            put([ERROR,DONE],False)
            return [UNKNOWN]
        child=teacher(sub,mode,depth+1,inline_stage)
        children.append(child)
        answer=child[3]
        put([RESULT,*answer,DONE],False)
        return answer
    if kind=='leaf':
        if mode=='inline':sites[5 if inline_stage=='eq' else 6]=a+b
        else:put([NUM+a+b],False)
        answer=[encoded(a+b,book)]
    elif kind in ('delegate','nested','deep'):
        sub={'delegate':'leaf','nested':'delegate','deep':'nested'}[kind]
        answer=call((sub,a,b,book))
    elif kind=='siblings':
        answer=call(('leaf',a,b,book))+call(('leaf',rest[0],rest[1],book))
    elif kind=='chain':
        first=call(('leaf',a,b,2))
        answer=first if first==[UNKNOWN] else call(('leaf',first[0]-NUM,rest[0],book))
    put([PUBLISH,*answer,RET])
    return tokens,mask,children,answer,sites


def cases():
    from .mid_skill_data import cases as arithmetic_cases
    ar_train,ar_test,ar_ood=arithmetic_cases()
    train=[('leaf',a,b,book) for a,b,book in ar_train]
    train += [('leaf',a,b,2) for a,b,book in ar_train if book==0]
    # Equal-operand requests remain in train and provide every sum's codebook.
    # Actor tasks retain the same arithmetic pair split as the prior toy.
    for kind in ('delegate','nested','deep'):
        train += [(kind,a,b,book) for a,b,book in ar_train]
    rng=np.random.default_rng(5221)
    for _ in range(400):
        a,b,book=ar_train[int(rng.integers(len(ar_train)))]
        c,d,_=ar_train[int(rng.integers(len(ar_train)))]
        train.append(('siblings',a,b,book,c,d))
    # Chains: second child depends on the first child's *published* number.
    # Split full (a,b,c,book) tuples before rendering either delivery mode.
    allowed={(a,b) for a,b,_ in ar_train}
    chains=[('chain',a,b,book,c) for a in range(8) for b in range(8)
            for c in range(8) for book in (0,1) if (a,b) in allowed and (a+b,c) in allowed]
    order=rng.permutation(len(chains));test_chains=[chains[i] for i in order[:64]]
    train += [chains[i] for i in order[64:]]
    tests={kind:[(kind,a,b,book) for a,b,book in ar_test] for kind in ('leaf','delegate','nested','deep')}
    tests['chain']=test_chains
    tests['siblings']=[('siblings',a,b,book,ar_test[(i+19)%len(ar_test)][0],
                        ar_test[(i+19)%len(ar_test)][1]) for i,(a,b,book) in enumerate(ar_test)]
    # A bounded fixed subset, selected without model evaluation, of prior OOD
    # operand cases, wrapped in a real nested actor invocation.
    tests['ood_nested']=[('nested',*ar_ood[i]) for i in [8*j+j%2 for j in range(len(ar_ood)//8)]]
    return train,tests


def build(directory,inline_stage='publish'):
    if inline_stage not in ('eq','publish'):raise ValueError('inline stage')
    d=Path(directory);d.mkdir(parents=True,exist_ok=True)
    region.export(d/'actors',V)
    (d/'skill').mkdir(exist_ok=True)
    subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/actor_mid_add_net.tern'),str(d/'skill')],
                   cwd=ROOT,check=True,capture_output=True,timeout=120)
    projection=np.random.default_rng(137).choice([-1,1],(31,WIDTH)).astype(np.int32)*65536
    np.save(d/'projection.npy',projection)
    skill=region.NumericCircuit(d/'skill',V)
    train,tests=cases()
    # Match rows by their inline logical form, including failure responses at
    # depth2. A frozen teacher regenerates both modes for the same actor context.
    paired={}
    def collect(case,depth=0):
        left=teacher(case,'inline',depth,inline_stage);right=teacher(case,'token',depth,inline_stage)
        key=tuple(left[0])
        paired[key]=(left,right)
        kind,a,b,book,*rest=case
        if depth==2 or kind=='leaf':return
        if kind in ('delegate','nested','deep'):
            collect(({'delegate':'leaf','nested':'delegate','deep':'nested'}[kind],a,b,book),depth+1)
        elif kind=='siblings':
            collect(('leaf',a,b,book),depth+1);collect(('leaf',rest[0],rest[1],book),depth+1)
        elif kind=='chain':
            collect(('leaf',a,b,2),depth+1);collect(('leaf',a+b,rest[0],book),depth+1)
    for c in train:collect(c)
    tok=[];targets=[];shifts=[];kinds=[]
    for pair in paired.values():
        for tokens,mask,_,_,sites in pair:
            assert len(tokens)<=SEQ+1,(len(tokens),tokens)
            text=tokens+[PAD]*(SEQ+1-len(tokens))
            m=mask+[0]*(SEQ+1-len(mask))
            tok.append(text[:-1]);targets.append([text[i+1] if m[i+1] else -1 for i in range(SEQ)])
            delta=np.zeros((SEQ,WIDTH),np.int32)
            for at,value in sites.items():
                tail=([PAD]*7+tokens[:at+1])[-7:]
                result=skill(live=1,token_mode=int(inline_stage=='eq'),**{f't{i}':t for i,t in enumerate(tail)})
                assert int(result['valid'])==1 and int(result['sum'])==value
                delta[at]=np.array([int(result[f'y{i}']) for i in range(31)],np.int64)@projection
            shifts.append(delta);kinds.append(len(tokens))
    np.save(d/'train.tokens.npy',np.array(tok,np.int64))
    np.save(d/'train.targets.npy',np.array(targets,np.int64))
    np.save(d/'train.shifts.npy',np.array(shifts,np.int32))
    leaf_pairs=np.array([i for i,pair in enumerate(paired.values()) if pair[0][0][1] in (BOOK_A,BOOK_B,BOOK_RAW)],np.int64)
    np.save(d/'leaf.pairs.npy',leaf_pairs)
    warm_rows=np.stack([2*leaf_pairs,2*leaf_pairs+1],axis=1).reshape(-1)
    for name,values in [('tokens',tok),('targets',targets),('shifts',shifts)]:
        np.save(d/f'warm.{name}.npy',np.asarray(values)[warm_rows,:10])
    manifest=dict(vocabulary=V,width=WIDTH,seq=SEQ,inline_stage=inline_stage,seed=5221,train_tasks=len(train),
                  unique_logical_pairs=len(paired),rows=len(tok),max_tokens=max(kinds),
                  unpadded_tokens=sum(kinds),supervised_targets=int(np.count_nonzero(np.array(targets)>=0)),
                  leaf_pairs=len(leaf_pairs),warm_seq=10,test_tasks=tests,books=BOOKS.tolist(),train_cases=train)
    (d/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest
