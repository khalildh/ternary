"""Unrolled STE recurrence, committed history, real trit updates and exact resume."""
from pathlib import Path

import numpy as np
import pytest

from tern import intref_hybrid as H
from tern import intref_hybrid_decode as HD
from tern import intref_latent as LT
from tern import intref_latent_bwd as LB
from tests.test_hybrid_latent_native import grouped_step,TOKENS


@pytest.fixture
def model(tmp_path):
    step=grouped_step(tmp_path)
    cfg,par=HD.load_params(str(step))
    return cfg,par


def test_unroll_reproduces_nonuniform_committed_steering(model):
    cfg,par=model
    rng=np.random.default_rng(55)
    ledger=rng.integers(-32768,32769,(len(TOKENS),cfg.D),dtype=np.int64)
    lp=LT.make_trit_params(cfg,0,init='random',seed=7,row_scale=1<<26)
    d=HD.Decoder(cfg,par)
    for token,z in zip(TOKENS,ledger):
        d.steer={lp.layer:z}
        d.step([token])
    st=LT.new_state(cfg)
    st.z=ledger[-1].copy()
    d._latent_owner=st
    ref=LB.Unroll(cfg,par,lp)
    tape=ref.forward(TOKENS,[-1,5,9],ledger=ledger,z0=st.z)
    np.testing.assert_array_equal(tape.h[0],d.xlast[0])
    for k in range(1,3):
        LT.reason_step(d,lp,st)
        np.testing.assert_array_equal(tape.z[k],st.z)
        np.testing.assert_array_equal(tape.h[k],d.xlast[0])
    wrong=ref.forward(TOKENS,[-1,5,9],ledger=np.broadcast_to(ledger[-1],ledger.shape),z0=ledger[-1])
    assert not np.array_equal(wrong.h[0],tape.h[0]),'fixture must detect overwriting historical steering'
    gradient=ref.backward(tape)
    assert np.any(gradient['weight']) and np.any(gradient['initial_h'])


def test_zero_module_identity_path_accumulates_all_steps(model):
    cfg,par=model
    lp=LT.make_trit_params(cfg,0)
    u=LB.Unroll(cfg,par,lp)
    t1=u.forward(TOKENS,[-1,9]);g1=u.backward(t1)['weight']
    t2=u.forward(TOKENS,[-1,-1,9]);g2=u.backward(t2)['weight']
    for h in t2.h: np.testing.assert_array_equal(h,t2.h[0])
    assert g1.any() and g2.any()
    cosine=np.dot(g1.ravel(),g2.ravel())/(np.linalg.norm(g1)*np.linalg.norm(g2))
    assert cosine>0.98
    assert 1.8<np.linalg.norm(g2)/np.linalg.norm(g1)<2.2


def test_trit_updates_and_resume_are_real_and_exact(model):
    cfg,par=model
    lp=LT.make_trit_params(cfg,0)
    original={k:v.copy() for k,v in par.items()}
    whole=LB.TritTrainer(cfg,par,lp,seed=3)
    split=LB.TritTrainer(cfg,par,lp,seed=3)
    for _ in range(3):
        a=whole.step(TOKENS,[5,5,9]);b=split.step(TOKENS,[5,5,9])
        assert a['loss']==b['loss']
    saved=split.state()
    resumed=LB.TritTrainer(cfg,par,lp,seed=3)
    resumed.restore(saved)
    for _ in range(3):
        a=whole.step(TOKENS,[5,5,9]);b=resumed.step(TOKENS,[5,5,9])
        assert a['loss']==b['loss']
        for key,value in whole.state().items(): np.testing.assert_array_equal(value,resumed.state()[key])
    assert whole.lp.trained and whole.lp.training_steps==6 and whole.lp.effective_updates>0
    assert whole.lp.W8.any() and np.isin(whole.lp.W8,[-1,0,1]).all()
    np.testing.assert_array_equal(whole.lp.P,whole.lp.W8<<8)
    for key in original: np.testing.assert_array_equal(par[key],original[key])


def _smooth_loss(cfg,par,base,lp,targets,W,g):
    """Independent smooth shadow at the LAST residual layer (no rounding).

    There re-encoding is exactly h=unsteered_hidden+z. Norms and the ORIGINAL
    grouped CE remain nonlinear; differentiating all K steps checks both h
    feedback and accumulated-z paths. This tests the STE surrogate, not a
    numerical derivative of discrete integer rounding.
    """
    E=H.w8(par['E'])*par['E.e'][:,None]/2**32
    G=H.w8(par['grp'])*par['grp.e'][:,None]/2**32
    gf=par['gf']/65536
    def norm(x,gain): return x*gain/np.sqrt(np.dot(x,x)/cfg.D0+42950/2**32)
    def logsum(x):
        m=x.max();return m+np.log(np.exp(x-m).sum())
    z=np.zeros(cfg.D);h=base.copy();total=0.
    for phase,target in enumerate(targets):
        if phase:
            z=z+W@norm(h,g)
            h=base+z
        if target>=0:
            q=norm(h,gf)
            group=int(cfg.groups[target]);lg=E@q;gl=G@q
            total+=logsum(gl)-gl[group]+logsum(lg[cfg.groups==group])-lg[target]
    return total


def test_unrolled_gradient_against_smooth_shadow_finite_difference(model):
    cfg,par=model
    lp=LT.make_params(cfg,cfg.NL-1,init='random',seed=2,scale=0.03)
    targets=[-1,5,9]
    reference=LB.Unroll(cfg,par,lp)
    tape=reference.forward(TOKENS,targets)
    base=tape.h[0]/65536
    W=lp.W8*lp.e[:,None]/2**32;g=lp.g/65536
    epsilon=1e-4
    finite=np.zeros_like(W,dtype=float)
    for i in range(cfg.D):
        for j in range(cfg.D):
            plus=W.copy();minus=W.copy();plus[i,j]+=epsilon;minus[i,j]-=epsilon
            finite[i,j]=(_smooth_loss(cfg,par,base,lp,targets,plus,g)-
                         _smooth_loss(cfg,par,base,lp,targets,minus,g))/(2*epsilon)
    # Average the repository's stochastic int8 backward error quantizer.
    grads=[]
    for seed in range(8):
        reference=LB.Unroll(cfg,par,lp,seed=seed)
        tape=reference.forward(TOKENS,targets)
        grads.append(reference.backward(tape)['weight']/2**20)
    analytic=np.mean(grads,axis=0)
    cosine=np.dot(finite.ravel(),analytic.ravel())/(np.linalg.norm(finite)*np.linalg.norm(analytic))
    ratio=np.linalg.norm(analytic)/np.linalg.norm(finite)
    assert cosine>0.99,(cosine,ratio)
    assert 0.9<ratio<1.1,(cosine,ratio)


def test_initial_z_overrides_only_current_row_when_ledger_last_is_stale(model):
    cfg,par=model
    rng=np.random.default_rng(701)
    ledger=rng.integers(-32768,32769,(len(TOKENS),cfg.D),dtype=np.int64)
    initial=rng.integers(-65536,65537,cfg.D,dtype=np.int64)
    lp=LT.make_trit_params(cfg,0,init='random',seed=7,row_scale=1<<26)
    d=HD.Decoder(cfg,par)
    for i,token in enumerate(TOKENS):
        d.steer={lp.layer:initial if i==len(TOKENS)-1 else ledger[i]}
        d.step([token])
    ref=LB.Unroll(cfg,par,lp)
    tape=ref.forward(TOKENS,[-1,9],ledger=ledger,z0=initial)
    np.testing.assert_array_equal(tape.h[0],d.xlast[0])
    st=LT.new_state(cfg);st.z=initial.copy();d._latent_owner=st
    LT.reason_step(d,lp,st)
    np.testing.assert_array_equal(tape.h[1],d.xlast[0])
