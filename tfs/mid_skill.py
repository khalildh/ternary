"""A frozen compiled addition skill executed inside the integer forward pass.

Both delivery modes use the same trained backbone and same skill weights. The
inline mode adds a fixed result encoding after block2, before blocks3/4. The
token baseline forces one numeric result token and asks the model to encode it.
Only the final codebook label and END are learned answers; neither is forced.
"""
import time
from pathlib import Path

import numpy as np

from tern import intref_hybrid as H
from tern import intref_hybrid_decode as HD
from .region import NumericCircuit
from . import mid_skill_data as D


class Skill:
    def __init__(self, data):
        self.net = NumericCircuit(Path(data)/'skill', D.V)
        self.projection = np.load(Path(data)/'projection.npy').astype(np.int64)
        self.permission = NumericCircuit(Path(data)/'permission', 2)

    def __call__(self, visible):
        return D.read_skill(self.net, visible)

    def encode(self, result):
        y = np.array([result[f'y{j}'] for j in range(31)], np.int64)
        return y @ self.projection


class Runner:
    def __init__(self, cfg, params, skill, mode='inline', *, trace=False,
                 override=None, cut=D.CUT, capacity=128):
        if mode not in ('inline', 'token', 'off', 'zero'):
            raise ValueError('delivery mode')
        self.mode, self.skill, self.override, self.cut = mode, skill, override, cut
        self.base = HD.Decoder(cfg, params, tmax=capacity)
        self.base.block_transform = self.transform
        self.base.block_observer = self.observe if trace else None
        self.tokens, self.owners, self.local = [], [], []
        self.events, self.blocks = [], []
        self.skill_calls = 0
        self.trace = trace
        self.active_owner = 0
        self.isolated = False
        self.logits = None
        self.last_skill = None

    def isolate(self):
        self.isolated = True
        self.base.attention_view = self.view

    def view(self, p, count):
        q=np.arange(p,p+count)[:,None]; k=np.arange(p+count)[None,:]
        owner=np.asarray(self.owners)
        # Reuse the prior compiled-region permission net. These tests supply
        # labels explicitly; this runner does not implement actor scheduling.
        mask=self.skill.permission(query_owner=owner[q],key_owner=owner[k],query_at=q,key_at=k)['keep']
        return np.asarray(self.local[p:p+count]), mask.astype(bool)

    def visible(self, at):
        if not self.isolated:
            return self.tokens[:at+1]
        _,mask=self.view(at,1)
        return np.asarray(self.tokens[:at+1])[mask[0]].tolist()

    def transform(self, layer, residual, positions):
        if self.mode not in ('inline','zero') or layer != self.cut:
            return residual
        out=residual.copy()
        # Single-row decoding only: each fresh token is evaluated once. No
        # answers are precomputed by the inference caller.
        at=self.base.pos
        if residual.shape[0] != 1:
            raise ValueError('mid-skill runner expects incremental one-row decoding')
        result=self.skill(self.visible(at))
        self.skill_calls += 1
        if result['valid']:
            delta=self.skill.encode(result)
            if self.override is not None:
                delta=self.skill.projection[self.override]
            if self.mode=='zero':
                delta=np.zeros_like(delta)
            out=H.clampc(out+delta, H.I32MAX)
            self.events.append(dict(at=at, after_block=layer+1, result=result['sum'],
                                    injected_result=result['sum'] if self.override is None else self.override,
                                    before=residual.copy() if self.trace else None,
                                    after=out.copy() if self.trace else None))
        return out

    def observe(self, layer, residual):
        self.blocks.append((self.base.pos, layer, residual.copy()))

    def feed(self, token, owner=0):
        self.tokens.append(int(token)); self.owners.append(owner)
        self.local.append(sum(o==owner for o in self.owners)-1)
        self.logits=self.base.step([token])[0]
        if self.mode == 'token':
            # The current token-mediated architecture evaluates its sidecar on
            # each token too; only result delivery waits until after the pass.
            self.last_skill=self.skill(self.visible(len(self.tokens)-1))
            self.skill_calls += 1
        return self.logits

    def answer(self, prompt):
        for token in prompt:
            self.feed(token)
        if self.mode=='token':
            result=self.last_skill
            if not result['valid']:
                raise ValueError('token baseline received invalid skill request')
            token = result['token'] if self.override is None else D.NUM+self.override
            self.feed(token)
        label=int(np.argmax(self.logits))
        self.feed(label)
        end=int(np.argmax(self.logits))
        return label,end


def run(cfg, params, skill, prompt, mode, **kwargs):
    runner=Runner(cfg,params,skill,mode,**kwargs)
    started=time.perf_counter()
    answer=runner.answer(prompt)
    elapsed=time.perf_counter()-started
    return answer,elapsed,runner
