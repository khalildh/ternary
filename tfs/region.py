"""CPU-only isolated self-calls: compiled control + one flat integer-model cache.

The clock has no actor stack and creates exactly one decoder. It carries the
exported circuit's numeric registers, appends sampled/copied IDs, and evaluates
the mask. Registers are transient: replay reconstructs them from the token log.
This is serial, bounded depth (2), and deliberately does not reclaim cache rows.
"""
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np

from tern import intref_hybrid_decode as HD
from ternary.paths import ROOT
from . import circuit as CI
from . import front as FR
from . import region_data as D

REGS = ('depth', 'owner', 'serial', 'quote', 'request', 'qstart', 'pub', 'pstart',
        'mode', 'cursor', 'limit', 'parent0', 'parent1', 'halt')


def export(directory, vocabulary=D.V):
    directory = Path(directory)
    for name, args in [('controller', [str(vocabulary)]), ('mask', [])]:
        out = directory / name
        out.mkdir(parents=True, exist_ok=True)
        source = 'region_net.tern' if name == 'controller' else 'region_mask.tern'
        subprocess.run([sys.executable, '-m', 'tern', str(ROOT / 'examples/wire' / source),
                        *args, str(out)], cwd=ROOT, check=True, capture_output=True, timeout=120)
    # The front is evaluated on the same isolated view, with delimiter flags
    # admitted only for circuit-forced result boundaries (not quoted payload).
    decl = dict(K=1, J=8, groups=[dict(tool='region', opens=[D.RESULT], closes=[D.DONE],
                                      breaks=[D.ERROR], quotes=True)],
                dst=[dict(kind='region', openers=[D.ASK], closers=[D.GO], lo=D.ASK, S=1)],
                bind=None, ctx={}, digits=[], user=D.PAD, end=D.PAD)
    FR.export(directory / 'front', decl, vocabulary)
    return directory


class NumericCircuit:
    """Evaluate a head-free exported ReGLU net on scalar/batched numeric inputs."""
    def __init__(self, directory, vocab):
        self.net = CI.Circuit(directory, lambda names, v: np.zeros((v, len(names)), np.int64), vocab)
        if self.net.heads:
            raise ValueError('numeric circuit must be head-free')
        self.inputs = dict(zip(self.net.fnames, self.net.fw))

    def __call__(self, **features):
        if getattr(self,'fast',False):
            from .reglu_cpu import evaluate
            return dict(zip(self.net.names,evaluate(*self.program(tuple(features)),*features.values())))
        arrays = np.broadcast_arrays(*[np.asarray(v, np.int64) for v in features.values()])
        shape = arrays[0].shape
        vals = self.net.inputs(np.zeros(arrays[0].size, np.int64))
        for name, values in zip(features, arrays):
            vals[self.inputs[name]] = values.reshape(-1)
        for depth in range(1, self.net.depth + 1):
            self.net.ops(depth, vals)
        return {n: vals[w].reshape(shape) for n, w in self.net.names.items()}

    def program(self,features):
        """Generic scalar ReGLU program; no tool semantics in the evaluator."""
        if not hasattr(self,'programs'):self.programs={}
        if features not in self.programs:
            net=self.net
            def sparse(side):
                rows,idx,coeff=side;order=np.argsort(rows,kind='stable')
                ptr=np.r_[0,np.cumsum(np.bincount(rows,minlength=len(net.op_w)))]
                return ptr,idx[order],coeff[order]
            self.programs[features]=[net.inputs(np.zeros(1,np.int64))[:,0],
                np.array([self.inputs[n] for n in features]),net.op_w,*sparse(net.op_l),
                *sparse(net.op_g),np.array(list(net.names.values()))]
        return self.programs[features]


class Nets:
    def __init__(self, directory, vocabulary=D.V):
        import json
        directory = Path(directory)
        self.control = NumericCircuit(directory / 'controller', vocabulary)
        self.permission = NumericCircuit(directory / 'mask', 2)
        decl = json.loads((directory / 'front/front.json').read_text())
        self.front = CI.Circuit(directory / 'front', FR.features(decl), vocabulary)

    def tick(self, state, token, at):
        return {k: int(v) for k, v in self.control(token=token, at=at, **state).items()}

    def keep(self, query_owner, key_owner, query_at, key_at):
        return self.permission(query_owner=query_owner, key_owner=key_owner,
                               query_at=query_at, key_at=key_at)['keep'].astype(bool)


class Clock:
    def __init__(self, cfg, params, nets, capacity=512, registry=True):
        self.nets = nets
        self.state = dict.fromkeys(REGS, 0)
        self.tokens, self.owners, self.positions, self.records = [], [], [], []
        self.registry_tokens, self.registry_events = [], []
        self.registry = registry
        self.base = HD.Decoder(cfg, params, tmax=capacity)
        self.base.attention_view = self.view
        self.base.attention_observer = self.observe
        self.logits = None
        self.forbidden_nonzero = 0
        self.layer_checks = 0

    def view(self, start, count):
        q = np.arange(start, start + count)[:, None]
        k = np.arange(start + count)[None, :]
        owners = np.asarray(self.owners)
        keep = self.nets.keep(owners[q], owners[k], q, k)
        return np.asarray(self.positions[start:start + count]), keep

    def observe(self, layer, probabilities, mask):
        self.layer_checks += 1
        self.forbidden_nonzero += int(np.count_nonzero(np.where(mask, 0, probabilities)))

    def readout(self):
        out = self.nets.tick(self.state, 0, len(self.tokens))
        if not out['forced']:
            return None
        if out['copy']:
            address = out['source']
            if not 0 <= address < len(self.tokens):
                raise ValueError('circuit copy address outside written memory')
            return self.tokens[address]
        return out['literal']

    def append(self, token):
        token = int(token)
        if self.state['halt']:
            raise ValueError('clock halted')
        if not 0 <= token < self.base.cfg.V:
            raise ValueError('token outside vocabulary')
        forced = self.readout()
        if forced is not None and token != forced:
            raise ValueError('token disagrees with compiled readout')
        at = len(self.tokens)
        owner = self.state['owner']
        # Generic cache addressing: local position is the visible row count.
        visible = self.nets.keep(owner, np.asarray(self.owners, np.int64), at,
                                 np.arange(at))
        self.positions.append(int(visible.sum()))
        self.tokens.append(token)
        self.owners.append(owner)
        # Never reuse source K/V: even a forced copy runs all layers afresh.
        self.logits = self.base.step([token])[0]
        old = self.state.copy()
        out = self.nets.tick(old, token, at)
        self.state = {k: out[k] for k in REGS}
        self.records.append(dict(at=at, token=token, owner=owner, local=self.positions[-1],
                                 forced=forced is not None, state=self.state.copy(),
                                 logit_sha256=hashlib.sha256(self.logits.tobytes()).hexdigest()))
        self.registry_tokens.append(out['registry_token'])
        if self.registry and out['registry_eval']:
            vis = self.nets.keep(owner, np.asarray(self.owners), at, np.arange(at + 1))
            fo = self.nets.front.forward(np.asarray(self.registry_tokens)[vis])
            values = {n: int(fo['vals'][w, -1]) for n, w in self.nets.front.names.items()}
            if out['registry_close']:
                self.registry_events.append(dict(at=at, owner=owner,
                    indices=[j for j in range(8) if values[f'ridx{j}']], quoted=values['qres'],
                    closed=values['closed']))
        return self.logits

    def feed(self, tokens):
        for token in tokens:
            self.append(token)
        return self.logits

    def drain(self):
        """Generic forced-output clock; no token-specific dispatch."""
        while self.readout() is not None:
            self.append(self.readout())

    def run(self, prompt, limit=400):
        self.feed(prompt)
        for _ in range(max(0, limit - len(self.tokens))):
            if self.state['halt']:
                return self.tokens
            forced = self.readout()
            self.append(int(np.argmax(self.logits)) if forced is None else forced)
        return self.tokens

    def public_answer(self, owner=0):
        ids = [t for t, r in zip(self.tokens, self.owners) if r == owner]
        try:
            begin = len(ids) - 1 - ids[::-1].index(D.PUBLISH)
            end = ids.index(D.RET, begin)
        except ValueError:
            return []
        return ids[begin + 1:end]
