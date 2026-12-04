import copy
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
from tern import intref_hybrid as H
from triadic.looped_ffn import integer_init
from triadic.step_loops import integer_matmuls, canonical
from tfs.shared_actor import tied_parameters
from tfs.shared_actor_training import prepare
from tfs import actor_mid_data as D


@pytest.fixture(scope='module')
def setup(tmp_path_factory):
    p=tmp_path_factory.mktemp('shared_actor_train')
    init=prepare(p)
    data=Path(os.environ.get('TERN_CLOCK_DATA',str(p/'data')))
    if not data.exists():D.build(data)
    return p,init,data


@pytest.mark.parametrize('shared',[False,True])
@pytest.mark.parametrize('steps',[1,2])
def test_native_gradients_and_optimizer_updates(setup,shared,steps):
    p,init,data=setup;out=p/f'{shared}-{steps}'
    subprocess.run([str(p/'train'),'shared-actor-train',str(data),str(init),str(out),str(steps),str(int(shared))],
        env={**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1','TERN_THREADS':'2'},check=True,timeout=120)
    cfg=H.Cfg(85,128,4,4,8,4,16,40);par=integer_init(cfg,0)
    trainer=H.Trainer(cfg,tied_parameters(par) if shared else par,steps=steps,warmup=1,lr=12884902)
    tok=np.load(out/'first.tokens.npy');tgt=np.load(out/'first.targets.npy')
    with integer_matmuls():
        tape=trainer.forward(tok,tgt,latent={1:np.load(out/'first.shifts.npy')})
        grads=trainer.backward(tape,tok,1)
        if shared:
            merged={}
            for name,g in grads.items():
                key=canonical(name);merged[key]=merged.get(key,0)+g
            grads={name:H.satc(g) for name,g in merged.items()}
            trainer.cfg=copy.copy(cfg);trainer.cfg.NL=1
        names=[name for name,_,_ in H.mat_names(trainer.cfg)]
        gains=H.gain_names(trainer.cfg)
        for prefix,keys in [('grad',names),('gain_grad',gains)]:
            for i,name in enumerate(keys):
                actual=np.load(out/f'{prefix}.{i}.npy')
                assert np.array_equal(actual.reshape(-1),grads[name].reshape(-1)),name
        trainer.update(grads,1)
        if steps==2:
            # A second backward/update catches aliasing or stale rule-state
            # bugs that a first-step-only comparison cannot expose.
            from tern.tensor import rand32
            tokens=np.load(data/'train.tokens.npy',mmap_mode='r')
            targets=np.load(data/'train.targets.npy',mmap_mode='r')
            shifts=np.load(data/'train.shifts.npy',mmap_mode='r')
            leaves=np.load(data/'leaf.pairs.npy');pairs=len(tokens)//2
            ids=[]
            for j,draw in enumerate(rand32([8],97,2).a):
                q=int(leaves[draw%len(leaves)]) if j<2 else int(draw%pairs)
                ids.extend([2*q,2*q+1])
            tok=tokens[ids].reshape(-1);tgt=targets[ids].reshape(-1)
            trainer.cfg=cfg
            if shared:
                for name in list(trainer.st):trainer.st[name]=trainer.st[canonical(name)]
            tape=trainer.forward(tok,tgt,latent={1:shifts[ids].reshape(-1,cfg.D)})
            grads=trainer.backward(tape,tok,2)
            if shared:
                merged={}
                for name,g in grads.items():
                    key=canonical(name);merged[key]=merged.get(key,0)+g
                grads={name:H.satc(g) for name,g in merged.items()}
                trainer.cfg=copy.copy(cfg);trainer.cfg.NL=1
            trainer.update(grads,2)
    saved=out/f'step_{steps:05d}'
    for name in names+gains:
        st=trainer.st[name]
        assert np.array_equal(np.load(saved/(name+'.npy')).reshape(-1),st.P.reshape(-1)),name
        assert np.array_equal(np.load(saved/(name+'.m.npy')),st.m),name
        if name in names:assert np.array_equal(np.load(saved/(name+'.e.npy')),st.e),name
        hi=np.load(saved/(name+'.r2hi.npy')).astype(object)
        lo=np.load(saved/(name+'.r2lo.npy')).astype(object)
        assert (hi*(1<<62)+lo).tolist()==st.norm.r2,name
        assert np.load(saved/(name+'.ct.npy')).tolist()==[st.norm.c,st.t],name
    if shared:
        for l in range(1,4):
            for name in names[1:]+gains[:-1]:
                suffix=name.split('.',1)[1]
                for extension in ('.npy','.m.npy','.ct.npy','.r2hi.npy','.r2lo.npy'):
                    assert np.array_equal(np.load(saved/(f'{l}.{suffix}'+extension)),
                                          np.load(saved/(name+extension)))
