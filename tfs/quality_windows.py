"""Deterministic whole-document window planning and independent exposure arithmetic."""
from collections import Counter
from dataclasses import dataclass
import random

N=8192
SEED=20261109


@dataclass(frozen=True,slots=True)
class Doc:
    offset:int
    n:int
    digest:str


def exact_subset(candidates, docs, amount):
    """First deterministic exact sum, only one occurrence of each candidate."""
    if not amount:
        return []
    reachable=1
    cap=(1<<(amount+1))-1
    previous={}
    for i in candidates:
        width=docs[i].n
        if width>amount:
            continue
        new=(reachable<<width)&cap&~reachable
        while new:
            bit=new&-new
            n=bit.bit_length()-1
            previous[n]=(n-width,i)
            new^=bit
        reachable|=(reachable<<width)&cap
        if reachable>>amount&1:
            out=[]
            while amount:
                amount,i=previous[amount]
                out.append(i)
            return out[::-1]
    return None


def pack(docs, *, n=N, seed=SEED):
    """Partition original whole docs into N+1 cells; repeats only fill a true gap.

    The exact fill first searches unseen docs, then a deterministic fallback
    pool of previously available TRAIN docs. This never cuts or pads a document.
    """
    width=n+1
    if not docs or any(not 2<=d.n<width for d in docs):
        raise ValueError("cannot pack whole-document bounds")
    pool=list(range(len(docs)))
    rng=random.Random(seed)
    rng.shuffle(pool)
    used=set()
    fills=[]
    small=sorted(pool,key=lambda i:docs[i].n)[:512]
    while len(used)<len(docs):
        pending=[i for i in pool if i not in used]
        head=pending[0]
        row=[head]
        used.add(head)
        left=width-docs[head].n
        # Keep flexible space for the exact-tail search.
        reserve=min(1024,width//4)
        for i in pending[1:]:
            d=docs[i]
            if left-d.n<reserve:
                continue
            row.append(i)
            used.add(i)
            left-=d.n
            if left==reserve:
                break
        candidates=[i for i in pending if i not in used]
        tail=exact_subset(candidates,docs,left)
        if tail is None:
            # A repeated original TRAIN document may fill the last bin, but is
            # separately counted and may not recur twice within the same window.
            in_row=set(row)
            tail=exact_subset((i for i in small if i not in in_row),docs,left)
        if tail is None:
            raise ValueError(f"no exact whole-document fill of {left} cells")
        used.update(tail)
        row.extend(tail)
        if sum(docs[i].n for i in row)!=width or len(set(row))!=len(row):
            raise ValueError("invalid packed source window")
        fills.append(row)
    return fills


def parks(seed):
    value=seed+1
    if not 0<value<2147483647:
        raise ValueError("invalid continuation RNG seed")
    while True:
        value=48271*value%2147483647
        yield value


def replay(weights, starts, *, seed=SEED, steps=2048, mixed=4, mixed_sources=()):
    """Match routed sources= scheduler's two Park–Miller draws per B1 step.

    Weights are exact Q16 integer cells as supplied to trainer options.
    """
    if len(weights)!=len(starts) or min(weights)<=0 or not all(starts):
        raise ValueError("invalid source weights or starts")
    total=sum(weights)
    rng=parks(seed)
    for step in range(1,steps+1):
        pick=next(rng)%total
        for i,mass in enumerate(weights):
            if pick<mass:
                break
            pick-=mass
        j=next(rng)%len(starts[i])
        diffusion=bool(step%mixed==0 and i in mixed_sources)
        yield step,i,j,starts[i][j],diffusion


def repeated_docs(windows):
    counts=Counter(i for w in windows for i in w)
    return {i:n-1 for i,n in counts.items() if n>1}
