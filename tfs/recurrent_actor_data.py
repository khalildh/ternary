"""Verified tool programs with linked reference nodes before each instruction."""
import numpy as np
from . import joint_actor_block as J,actor_mid_data as D
from . import recurrent_actor_model as M


def encode(case,seed,references=1):
    if references<1 or case['length']*references+1>J.NAMES:
        raise ValueError('reference program exceeds 32-node memory')
    order=np.random.default_rng(seed).permutation(J.NAMES)
    memory=np.zeros((J.NAMES,J.DIM),np.int64)
    memory[np.arange(J.NAMES),J.KEY+np.arange(J.NAMES)]=J.UNIT
    memory[:,J.OP+D.UNKNOWN]=J.UNIT;memory[:,J.ARG]=J.UNIT
    memory[np.arange(J.NAMES),np.arange(J.NAMES)]=J.UNIT
    starts=[];paths=[]
    for i,step in enumerate(case['steps']):
        path=order[i*references:(i+1)*references];starts.append(int(path[0]));paths.append(path.tolist())
        for j,node in enumerate(path):
            memory[node,:J.NAMES]=0
            successor=path[j+1] if j+1<references else order[(i+1)*references]
            memory[node,successor]=J.UNIT
        leaf=path[-1];memory[leaf,J.OP:J.ARG]=0;memory[leaf,J.ARG:J.VALUE]=0
        memory[leaf,J.OP+step['token']]=J.UNIT;memory[leaf,J.ARG+step['right']]=J.UNIT
    terminal=int(order[case['length']*references]);starts.append(terminal)
    memory[terminal,J.OP:J.ARG]=0;memory[terminal,J.OP+D.RET]=J.UNIT
    return memory,np.array(starts),paths


def batch(rng,cases,size=4,references=1):
    memory=[];starts=[];books=[];modes=[];values=np.zeros((2,size),np.int64)
    targets=np.full((2,size,M.T),-1,np.int64)
    for b in range(size):
        child=bool(rng.integers(4)==0);modes.append(int(child));book=int(rng.integers(3 if child else 2));books.append(book)
        if child:
            memory.append(np.zeros((J.NAMES,J.DIM),np.int64));starts.append(0)
            values[:,b]=int(rng.integers(31));answer=J.frame(values[0,b],D.RET,0,book,True)
            targets[0,b,J.NAMES+1:J.NAMES+4]=answer
            continue
        case=cases[int(rng.integers(len(cases)))];depth=min(references,(J.NAMES-1)//case['length'])
        mem,addresses,_=encode(case,int(rng.integers(1<<30)),depth)
        i=int(rng.integers(case['length']+1));memory.append(mem);starts.append(addresses[i])
        for r in range(2):
            j=i+r
            if j>case['length']:continue
            value=case['start'] if j==0 else case['steps'][j-1]['value'];values[r,b]=value
            if j==case['length']:answer=J.frame(value,D.RET,0,book)
            else:
                step=case['steps'][j];answer=J.frame(value,step['token'],step['right'],book)
                targets[r,b,J.NAMES]=J.NODE+addresses[j+1]
            targets[r,b,J.NAMES+1:J.NAMES+1+len(answer)]=answer
    return np.array(memory),J.node_state(starts),values,np.array(books),np.array(modes),targets
