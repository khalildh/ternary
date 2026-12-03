import copy
import numpy as np
import pytest
from tern import intref_hybrid as H
from triadic.looped_ffn import LoopedTrainer, integer_init
from triadic.step_loops import (StepTrainer, GraphTrainer, integer_matmuls,
                               canonical, graph_batch, structured_batch, state_hash)


@pytest.mark.parametrize('k', [1, 2, 4])
def test_ffn_final_matches_previous_experiment(k):
    cfg = H.Cfg(16, 32, 1, 2, 8, 4, 2, 17, CQ=45)
    a = LoopedTrainer(cfg, integer_init(cfg, 3), iterations=k, seed=3, steps=10)
    b = StepTrainer(cfg, integer_init(cfg, 3), iterations=k, attention=False, trace=False, seed=3, steps=10)
    rng = np.random.default_rng(3)
    with integer_matmuls():
        for _ in range(2):
            x,y,z,_,_=graph_batch(rng, batch=2, iterations=k)
            a.t += 1
            f = a.forward(x, y[-1], x_in=z)
            g = a.backward(f,x,a.t);a.update(g,a.t)
            b.train_trace(x,y,z)
            np.testing.assert_array_equal(f['logits'], b.last['f']['logits'])
            for n in g: np.testing.assert_array_equal(g[n], b.last['G'][n])
            assert state_hash(a) == state_hash(b)


def test_integer_matmul_matches_exact_blas_and_rejects_floats():
    rng=np.random.default_rng(5)
    a=rng.integers(-10000,10000,(17,32),dtype=np.int64)
    b=rng.integers(-10000,10000,(32,9),dtype=np.int64)
    expected=H.mm(a,b); old=H.mm
    with integer_matmuls() as calls:
        np.testing.assert_array_equal(H.mm(a,b),expected)
        np.testing.assert_array_equal(H.R._mm(a,b),expected)
        with pytest.raises(TypeError): H.mm(a.astype(float),b)
        assert calls['matmuls']==2
    assert H.mm is old


def test_strict_integer_training_matches_exact_blas_reference():
    a=GraphTrainer(2,iterations=4,batch=2,steps=10)
    b=GraphTrainer(2,iterations=4,batch=2,steps=10)
    rng=np.random.default_rng(93)
    for _ in range(3):
        x,y,z,_,_=structured_batch(rng,batch=2,iterations=4)
        a.train_trace(x,y,z)
        with integer_matmuls():b.train_trace(x,y,z)
        assert state_hash(a)==state_hash(b)


class ScaledStack(H.Trainer):
    def _ffn_forward(self,L,l,x):
        full=super()._ffn_forward(L,l,x)
        return H.clampc(x+H.rshr((full-x)*32768,16),H.I32MAX)
    def _ffn_backward(self,G,L,l,dx,se,ctr,tr,sl,t,S):
        scaled=H.rshr(dx*32768,16)
        p=super()._ffn_backward(G,L,l,scaled,se,ctr,tr,sl,t,S)
        return H.satc(dx+p-scaled)


def test_shared_attention_stack_matches_untied_forward_and_gradient_sum():
    cfg=H.Cfg(16,32,1,2,8,4,2,17,CQ=45)
    par=integer_init(cfg,4)
    tied=StepTrainer(cfg,par,iterations=4,attention=True,trace=False,seed=4,steps=10)
    deep=copy.copy(cfg);deep.NL=4
    untied_par={}
    for n in par:
        if n.startswith('0.'):
            for i in range(4):untied_par[f'{i}.'+n[2:]]=par[n].copy()
        else:untied_par[n]=par[n].copy()
    ref=ScaledStack(deep,untied_par,seed=4,steps=10)
    x,y,z,_,_=graph_batch(np.random.default_rng(4),batch=2,iterations=4)
    with integer_matmuls():
        a=ref.forward(x,y[-1],x_in=z);ga=ref.backward(a,x,1)
        b=tied.forward_trace(x,y,z);gb=tied.backward(b,x,1)
    np.testing.assert_array_equal(a['logits'],b['logits'])
    folded={}
    for n,g in ga.items():folded[canonical(n)]=folded.get(canonical(n),0)+g
    for n,g in gb.items():np.testing.assert_array_equal(g,H.satc(folded[n]))


@pytest.mark.parametrize('attention',[False,True])
def test_trace_labels_affect_gradients_not_recurrent_forward(attention):
    tr=GraphTrainer(4,iterations=4,attention=attention,trace=True,batch=2,steps=10)
    x,y,z,_,_=structured_batch(np.random.default_rng(4),batch=2,iterations=4)
    changed=y.copy();keep=changed[:-1]>=0;changed[:-1][keep]=(changed[:-1][keep]+1)%16
    with integer_matmuls():
        a=tr.forward_trace(x,y,z);ga=tr.backward(a,x,1)
        b=tr.forward_trace(x,changed,z);gb=tr.backward(b,x,1)
    for ah,bh in zip(a['heads'],b['heads']):np.testing.assert_array_equal(ah['logits'],bh['logits'])
    assert any(not np.array_equal(ga[n],gb[n]) for n in ga)
    for head in a['heads']:
        np.testing.assert_array_equal(head['x'][~tr.query_mask[:,0]], tr.memory[~tr.query_mask[:,0]])


def test_structured_weights_fixed_and_only_one_update_per_batch():
    tr=GraphTrainer(2,iterations=4,batch=2,steps=10)
    before=tr.params()
    x,y,z,g,s=structured_batch(np.random.default_rng(8),batch=2,iterations=4)
    for b in range(2):
        at=int(s[b]);seen={at}
        for i in range(4):
            at=int(g[b,at]);assert at not in seen;seen.add(at)
            assert y[i].reshape(2,17)[b,-1]==at
    with integer_matmuls():tr.train_trace(x,y,z)
    assert tr.t==1
    after=tr.params()
    for n in tr.shared:
        np.testing.assert_array_equal(before[n],after[n])
    np.testing.assert_array_equal(before['0.qkv'][~tr.key_mask],after['0.qkv'][~tr.key_mask])
    assert np.any(before['0.qkv'][tr.key_mask]!=after['0.qkv'][tr.key_mask])
    assert all(np.asarray(v).dtype.kind in 'iuO' for v in tr.state().values())
