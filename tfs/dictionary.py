"""Offline dictionary spec/export glue; execution is dictionary_tool_net.tern."""
from pathlib import Path
import subprocess
import sys

import numpy as np
from ternary.paths import ROOT
from . import circuit as CI

S = 4
NAMES = ('<|define|>', '<|dict_eq|>', '<|dict_done|>', '<|dict_none|>')


class Layout:
    def __init__(self, lo, entries):
        self.lo = lo
        self.DEFINE, self.EQ, self.DONE, self.NONE = range(lo, lo+S)
        self.entries = [(list(k), list(v)) for k,v in entries]
        keys = [tuple(k) for k,_ in self.entries]
        if not keys or len(keys) != len(set(keys)) or any(not 1 <= len(k) <= 8 or not v for k,v in self.entries):
            raise ValueError('dictionary requires unique 1..8 token keys and nonempty definitions')
        if any(t < 1 or t >= lo for k,v in self.entries for t in k+v):
            raise ValueError('dictionary entries must contain ordinary non-BOS tokens')

    def tokens(self): return list(NAMES)
    def reserved(self): return [self.DONE, self.NONE]
    def call(self, key): return [self.DEFINE, *key, self.EQ]


class Spec:
    def __init__(self, lay):
        self.lay, self.key, self.queue = lay, None, []
        self.entries = {tuple(k):v for k,v in lay.entries}

    def feed(self, token):
        l = self.lay
        if self.queue:
            if token != self.queue[0]: raise ValueError('dictionary forced token mismatch')
            self.queue.pop(0)
        elif token == l.DEFINE:
            self.key = []
        elif token == l.EQ:
            answer = self.entries.get(tuple(self.key)) if self.key is not None else None
            self.queue = [*answer, l.DONE] if answer is not None else [l.NONE]
            self.key = None
        elif token in (l.DONE,l.NONE):
            self.key = None
        elif self.key is not None:
            self.key.append(token)
        return self.queue[0] if self.queue else None


def features(lay):
    def table(names, V):
        ids = np.arange(V)
        F = np.zeros((V,len(names)),np.int64)
        for i,n in enumerate(names):
            if n.startswith('code'): F[:,i] = 2*((ids >> int(n[4:]))&1)-1
            elif n == 'MARK': F[list(range(lay.lo,lay.lo+S)),i] = 1
            elif n == 'CALL': F[lay.DEFINE,i] = 1
            elif n == 'EQ': F[lay.EQ,i] = 1
        return F
    return table


class DictionaryTool:
    kind, priority, dirname = 'dictionary', 5, 'dictionary'
    @staticmethod
    def size(**_): return S
    def __init__(self, lo, V, entries=(), **_):
        self.lo,self.V,self.S = lo,V,S
        self.lay = Layout(lo, entries)
        self.net = None
    def config(self): return dict(entries=self.lay.entries)
    def tokens(self): return self.lay.tokens()
    def reserved(self): return self.lay.reserved()
    def spec(self): return Spec(self.lay)
    def load(self,d):
        self.net = CI.Circuit(d,features(self.lay),self.V)
        return self.net
    def export(self,d):
        d = Path(d); d.mkdir(parents=True,exist_ok=True)
        source = d/'compiler-input.tsv'
        source.write_text(''.join(','.join(map(str,k))+'\t'+','.join(map(str,v))+'\n' for k,v in self.lay.entries))
        r = subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/dictionary_tool_net.tern'),
                            str(self.lo),str(self.V),str(source),str(d)],cwd=ROOT,capture_output=True,text=True,timeout=1800)   # (163 s at V 179,334 under the interpreter)
        source.unlink()
        if r.returncode: raise RuntimeError(r.stdout+r.stderr)
        return r.stdout
