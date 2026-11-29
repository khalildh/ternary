"""All four length buckets match independent integer backward and updates."""
import copy
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
from tern import intref_hybrid as H
from tern.tensor import rand32
from triadic.looped_ffn import integer_init
from triadic.step_loops import integer_matmuls, canonical
from tfs.shared_actor import tied_parameters


@pytest.fixture(scope='module')
def setup(tmp_path_factory):
    from tfs.actor_graph_curriculum import build,prepare_training
    p=tmp_path_factory.mktemp('actor_graph_training')
    data=Path(os.environ.get('TERN_MULTI_DATA','build/actor-graph-curriculum-v2'))
    if not (data/'manifest.json').exists():
        data=p/'data';build(data,per_length=8,test_count=4)
    init,binary=prepare_training(data,p/'native')
    return data,init,binary


@pytest.mark.parametrize('shared',[False,True])
def test_four_bucket_updates(tmp_path,shared,setup):
    data,init,binary=setup
    out=tmp_path/'trained'
    subprocess.run([str(binary),'shared-actor-train',str(data),str(init),str(out),'4',str(int(shared))],
        env={**os.environ,'TERN_DEVICE':'cpu','TERN_NO_GPU':'1','TERN_THREADS':'2'},check=True,timeout=120)
    full=H.Cfg(*np.load(data/'cfg.npy').tolist());par=integer_init(full,0)
    trainer=H.Trainer(full,tied_parameters(par) if shared else par,steps=4,warmup=1,lr=12884902)
    with integer_matmuls():
        for step,size in enumerate((16,32,64,128),1):
            cfg=copy.copy(full);cfg.T=size;cfg.N=cfg.B*size
            trainer.cfg=cfg
            if shared:
                for name in list(trainer.st):trainer.st[name]=trainer.st[canonical(name)]
            tokens=np.load(data/f'b{size}.tokens.npy',mmap_mode='r')
            targets=np.load(data/f'b{size}.targets.npy',mmap_mode='r')
            shifts=np.load(data/f'b{size}.shifts.npy',mmap_mode='r') if (data/f'b{size}.shifts.npy').exists() else None
            cfg.T=tokens.shape[1];cfg.N=cfg.B*cfg.T
            ids=[]
            for draw in rand32([4],97,step).a:
                q=int(draw%(len(tokens)//2));ids.extend([2*q,2*q+1])
            tok=tokens[ids].reshape(-1);tgt=targets[ids].reshape(-1)
            ledger=shifts[ids].reshape(-1,cfg.D) if shifts is not None else np.zeros((cfg.N,cfg.D),np.int32)
            tape=trainer.forward(tok,tgt,latent={1:ledger});grads=trainer.backward(tape,tok,step)
            if shared:
                merged={}
                for name,g in grads.items():
                    key=canonical(name);merged[key]=merged.get(key,0)+g
                grads={name:H.satc(g) for name,g in merged.items()}
                trainer.cfg=copy.copy(cfg);trainer.cfg.NL=1
            names=[name for name,_,_ in H.mat_names(trainer.cfg)];gains=H.gain_names(trainer.cfg)
            if step==1:
                assert np.array_equal(tok,np.load(out/'first.tokens.npy'))
                for prefix,keys in [('grad',names),('gain_grad',gains)]:
                    for i,name in enumerate(keys):
                        assert np.array_equal(np.load(out/f'{prefix}.{i}.npy').reshape(-1),grads[name].reshape(-1)),name
            trainer.update(grads,step)
    saved=out/'step_00004'
    for name in names+gains:
        st=trainer.st[name]
        assert np.array_equal(np.load(saved/(name+'.npy')).reshape(-1),st.P.reshape(-1)),name
        assert np.array_equal(np.load(saved/(name+'.m.npy')),st.m),name
        if name in names:assert np.array_equal(np.load(saved/(name+'.e.npy')),st.e),name
        hi=np.load(saved/(name+'.r2hi.npy')).astype(object);lo=np.load(saved/(name+'.r2lo.npy')).astype(object)
        assert (hi*(1<<62)+lo).tolist()==st.norm.r2,name
        assert np.load(saved/(name+'.ct.npy')).tolist()==[st.norm.c,st.t],name
