"""Verified variable-length graph fuzzer -> bounded multi-skill actor protocol."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from ternary.paths import ROOT
from . import graphs as G, actor_mid_data as D, region

OPS={('calc','add'):15,('calc','sub'):85,('calc','mul'):86,('sort','min'):87,('sort','max'):88,('fs','write'):89,('fs','read'):90,('fs','delete'):91,('vm','sum'):92,('vm','fib'):93}
V=94
TRAIN_LENGTHS=(1,2,3,4,6,8)
TEST_LENGTHS=(2,4,5,7,8,12,16)
BUCKETS=(16,32,64,128)


def scalar(value):return G.value_of(value)[0]


def record(graph,book):
    first=graph.nodes[0];args=first.args[0] if first.skill=='sort' else first.args
    return dict(start=args[0],book=book,length=len(graph.nodes),
        steps=[dict(skill=n.skill,op=n.op,token=OPS[n.skill,n.op],
            right=0 if n.skill=='vm' else (n.args[0] if n.skill=='sort' else n.args)[1],value=scalar(n.value),
            fs_before=sorted(getattr(n,'fs_before',{}).items())) for n in graph.nodes],
        graph=[dict(skill=n.skill,op=n.op,args=n.args,value=n.value) for n in graph.nodes],
        shape=G.sha(G.shape(graph.nodes)),shape_split=G.split_of(graph.nodes))


def leaf(a,op,b,book):return [D.BOS,D.BOOK_A+book,D.NUM+a,op,D.NUM+b,D.EQ]


def prompt(r):
    out=[D.BOS,D.CHAIN,D.BOOK_A+r['book'],D.NUM+r['start']]
    for i,s in enumerate(r['steps']):
        if i:out.append(D.THEN)
        out.extend([s['token'],D.NUM+s['right']])
    return out+[D.QEND]


def leaf_doc(a,op,b,book,value,mode,files=()):
    tokens=leaf(a,op,b,book);mask=[0]*6;sites={}
    if mode=='token':tokens.append(D.NUM+value);mask.append(0)
    else:sites[6]=(value,files)
    tokens.extend([D.PUBLISH,D.encoded(value,book),D.RET]);mask.extend([1]*3)
    return tokens,mask,sites


def requests(r):
    value=r['start'];out=[]
    for i,s in enumerate(r['steps']):
        book=r['book'] if i==r['length']-1 else 2
        out.append(leaf(value,s['token'],s['right'],book));value=s['value']
    return out


def root_doc(r,mode,flat=False):
    tokens=prompt(r);mask=[0]*len(tokens)
    value=r['start']
    for i,s in enumerate(r['steps']):
        book=r['book'] if i==r['length']-1 else 2
        child=leaf(value,s['token'],s['right'],book)
        tokens.extend([D.ASK,*child,D.GO]);mask.extend([1]*8)
        if flat:
            ct,cm,_=leaf_doc(value,s['token'],s['right'],book,s['value'],mode)
            tokens.extend(ct);mask.extend(cm)
        tokens.extend([D.RESULT,D.encoded(s['value'],book),D.DONE]);mask.extend([0]*3)
        value=s['value']
    tokens.extend([D.PUBLISH,D.encoded(value,r['book']),D.RET]);mask.extend([1]*3)
    return tokens,mask,{}


def sample_graphs(per_length=512,test_count=64,seed=62018):
    rng=np.random.default_rng(seed);seen=set();train=[];tests={}
    def group(length,count,split):
        rows=[];attempts=0
        while len(rows)<count:
            attempts+=1
            if attempts>count*20000:raise RuntimeError('insufficient graph coverage')
            graph=G.bounded_actor_chain(rng,length)
            if length>1 and len({n.skill for n in graph.nodes})<2:continue
            if length>1 and split in ('train','heldout') and G.split_of(graph.nodes)!=split:continue
            r=record(graph,int(rng.integers(2)))
            values=[r['start']]+[s['value'] for s in r['steps']]
            if sum(a!=b for a,b in zip(values,values[1:]))<max(1,length//3):continue
            key=json.dumps([r['start'],r['book'],[(s['token'],s['right']) for s in r['steps']]])
            if key in seen:continue
            seen.add(key);rows.append(r)
        return rows
    for length in TRAIN_LENGTHS:train.extend(group(length,min(per_length,256) if length==1 else per_length,'train'))
    for length in TEST_LENGTHS:
        tests[str(length)]=group(length,test_count,'heldout' if length in TRAIN_LENGTHS else 'length')
    return train,tests


def state_features(files):
    files=dict(files)
    return {**{f'fs_data{i}':files.get(i,0) for i in range(4)},
            **{f'fs_present{i}':int(i in files) for i in range(4)}}


def verify_bundle(net):
    """Exhaust bounded inputs, state updates and permission gates on CPU."""
    checked=0
    for (family,op),token in OPS.items():
        fixtures=[{}] if family!='fs' else [{0:0,1:7,2:19,3:30},{1:3,3:9}]
        for files in fixtures:
            rows=[]
            for a in range(31):
                for b in range(31):
                    state={'_fs':files.copy()}
                    args=[[a,b]] if family=='sort' else ([a] if family=='vm' else [a,b])
                    v=G.oracle(G.Node(family,op,args),state)
                    v=scalar(v) if v is not None else None
                    valid=v is not None and 0<=v<=30 and (family!='vm' or b==0)
                    rows.append((a,b,v if valid else 0,valid,state['_fs'] if valid else files))
            for mode in ('inline','token'):
                for live in (0,1):
                    for start in range(0,len(rows),64):
                        chunk=rows[start:start+64]
                        aa=np.array([r[0] for r in chunk]);bb=np.array([r[1] for r in chunk])
                        expected=np.array([r[2] if live else 0 for r in chunk]);ok=np.array([r[3] and live for r in chunk])
                        ts=[np.zeros(len(chunk),np.int64),np.full(len(chunk),D.BOOK_RAW),aa+D.NUM,
                            np.full(len(chunk),token),bb+D.NUM,np.full(len(chunk),D.EQ)]
                        tail=[np.full(len(chunk),D.PAD),*ts] if mode=='token' else [*ts,np.full(len(chunk),D.PUBLISH)]
                        result=net(live=live,token_mode=int(mode=='token'),**state_features(files.items()),
                            **{f't{i}':t for i,t in enumerate(tail)})
                        assert np.array_equal(result['valid'],ok),(family,op,mode,live)
                        assert np.array_equal(result['sum'],expected)
                        assert np.array_equal(result['token'],np.where(ok,expected+D.NUM,0))
                        for value in range(31):assert np.array_equal(result[f'y{value}'],ok&(expected==value))
                        for i in range(4):
                            after=[r[4] if live else files for r in chunk]
                            assert np.array_equal(result[f'next_fs_data{i}'],[f.get(i,0) for f in after])
                            assert np.array_equal(result[f'next_fs_present{i}'],[int(i in f) for f in after])
                        checked+=len(chunk)
    return checked


def build(directory,per_length=512,test_count=64,seed=62018):
    out=Path(directory);out.mkdir(parents=True,exist_ok=False)
    region.export(out/'actors',V);(out/'skill').mkdir()
    subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/actor_multi_skill_net.tern'),
        str(out/'skill')],check=True,capture_output=True,cwd=ROOT)
    net=region.NumericCircuit(out/'skill',V);net.fast=True;checked=verify_bundle(net)
    projection=np.random.default_rng(137).choice([-1,1],(31,D.WIDTH)).astype(np.int32)*65536
    np.save(out/'projection.npy',projection)
    train,tests=sample_graphs(per_length,test_count,seed)
    pairs=[];leaves={}
    for r in train:
        pairs.append([root_doc(r,mode) for mode in ('inline','token')])
        value=r['start']
        for i,s in enumerate(r['steps']):
            book=r['book'] if i==r['length']-1 else 2
            files=tuple((int(k),int(v)) for k,v in s['fs_before']) if s['skill']=='fs' else ()
            if s['op']=='read':files=((value,s['value']),)
            leaves[value,s['token'],s['right'],book,s['value'],files]=s['value'];value=s['value']
    # Interface anchors cover all 31 result codes for every operation/book.
    for value in range(31):
        for token,b in ((15,0),(85,0),(86,1),(87,30),(88,0)):
            for book in range(3):leaves[value,token,b,book,value,()]=value
    for value in range(31):
        for slot in range(4):
            for book in range(3):
                leaves[value,89,slot,book,slot,()]=slot
                leaves[slot,90,0,book,value,((slot,value),)]=value
                leaves[slot,91,0,book,0,((slot,value),)]=0
    for (a,op,b,book,value,files),_ in sorted(leaves.items()):
        pairs.append([leaf_doc(a,op,b,book,value,mode,files) for mode in ('inline','token')])
    buckets={n:[] for n in BUCKETS}
    for pair in pairs:
        size=next(n for n in BUCKETS if max(len(doc[0])-1 for doc in pair)<=n)
        buckets[size].append(pair)
    counts={}
    for size,group in buckets.items():
        tokens=[];targets=[]
        shifts=np.zeros((2*len(group),size,D.WIDTH),np.int32)
        for pair in group:
            for ts,mask,sites in pair:
                row=len(tokens);pad=size+1-len(ts)
                text=ts+[D.PAD]*pad;keep=mask+[0]*pad
                tokens.append(text[:-1]);targets.append([t if m else -1 for t,m in zip(text[1:],keep[1:])])
                for at,(value,files) in sites.items():
                    tail=([D.PAD]*7+ts[:at+1])[-7:]
                    result=net(live=1,token_mode=0,**state_features(files),**{f't{i}':t for i,t in enumerate(tail)})
                    assert int(result['valid'])==1 and int(result['sum'])==value
                    shifts[row,at]=projection[value]
        prefix=out/f'b{size}'
        np.save(str(prefix)+'.tokens.npy',np.asarray(tokens,np.int64))
        np.save(str(prefix)+'.targets.npy',np.asarray(targets,np.int64))
        np.save(str(prefix)+'.shifts.npy',shifts)
        counts[str(size)]=dict(pairs=len(group),rows=len(tokens),supervised=int(np.count_nonzero(np.asarray(targets)>=0)))
    cfg=[V,D.WIDTH,4,4,8,4,8,128];np.save(out/'cfg.npy',np.asarray(cfg,np.int64))
    coverage=Counter(f"{s['skill']}:{s['op']}" for r in train for s in r['steps'])
    metadata=dict(vocabulary=V,inline_stage='publish',fast_skill=True,seed=seed,config=cfg,
        train_lengths=list(TRAIN_LENGTHS),test_lengths=list(TEST_LENGTHS),training_graphs=len(train),
        leaf_interfaces=len(leaves),buckets=counts,operation_coverage=dict(coverage),
        exhaustive_circuit_checks=checked,test_tasks=tests)
    (out/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (out/'train.graphs.json').write_text(json.dumps(train)+'\n')
    print(json.dumps({k:v for k,v in metadata.items() if k!='test_tasks'},indent=2),flush=True)
    return metadata


def prepare_training(data,directory,seed=0):
    """Integer initialization and native trainer; no pretrained checkpoint."""
    from tern import intref_hybrid as H
    from tern.compiler import build as compile_native
    from triadic.looped_ffn import integer_init
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    init=directory/f'init-s{seed}';init.mkdir(exist_ok=False)
    cfg=H.Cfg(*np.load(Path(data)/'cfg.npy').tolist())
    for name,value in integer_init(cfg,seed).items():np.save(init/(name+'.npy'),value)
    source=ROOT/'examples/shared_actor_train.tern';binary=directory/'train'
    compile_native(source.read_text(),str(binary),str(source))
    return init,binary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out');p.add_argument('--per-length',type=int,default=512)
    p.add_argument('--test-count',type=int,default=64);a=p.parse_args();build(a.out,a.per_length,a.test_count)
