"""CPU reference proof for a native-writer delta, not a compiled model claim."""
from pathlib import Path
import hashlib,json
import numpy as np
from tern import intref_hybrid as H,intref_hybrid_decode as HD,intref_latent as L,intref_latent_bwd as B,intref_update as U

def validate(root, compiled=None):
    root=Path(root);f=json.loads((root/'fixture.json').read_text());source=Path(f['source']);out=Path(f['output'])
    def inv(path):return {str(p.relative_to(path)):{'size':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(path.rglob('*')) if p.is_file()}
    assert inv(source)==f['source_inventory']
    receipt=json.loads((out/'native_init.json').read_text());preimage='fresh-latent-delta-v1\n'
    for e in receipt['output_inventory']:
        p=out/e['path'];assert p.stat().st_size==e['size'] and hashlib.sha256(p.read_bytes()).hexdigest()==e['sha256']
        preimage+=f"{e['path']}:{e['size']}:{e['sha256']}\n"
    assert hashlib.sha256(preimage.encode()).hexdigest()==receipt['output_inventory_sha256']
    assert {e['path'] for e in receipt['output_inventory']}==set(inv(out))-{'native_init.json'}
    assert receipt['source_inventory_sha256']==f['source_inventory_sha256']
    clocks={e['path']:e['values'] for e in receipt['base_clock_inventory']}
    assert clocks['E.ct.npy']==[0,0] and clocks['E.tst.npy'][0]==19 and clocks['0.qkv.ct.npy'][1]==7
    assert np.load(out/'bucket.meta.npy').tolist()==[4,0,0,0,8589935,0,20261108,0,0,0]
    assert np.load(out/'latent/meta.npy').tolist()==[2,6,2,0,32,1,0,0,1,1]
    for n in ['lat.npy','trit.acc.npy']:assert not np.load(out/'latent'/n).any()
    assert np.all(np.load(out/'latent/lat.e.npy')==1<<24) and np.all(np.load(out/'latent/lat.g.npy')==1<<16)
    assert np.load(out/'latent/trit.meta.npy').tolist()==[0,0,0,0,0,0,5,0,0,0]
    assert np.load(out/'latent/train.meta.npy').tolist()==[2,0,0,0,0,0,1,1]
    # The fixture intentionally has a legacy flat parent cfg and a newer local
    # grouped cfg. Match Dec.load_cfg's local-first semantics explicitly;
    # HD.load_params's default reads the parent and would test another model.
    cfg,par=HD.load_params(str(source),cfg=H.Cfg.load(str(source)));lp=L.load(out,cfg)
    assert (cfg.D,cfg.NL,cfg.NG)==(32,8,10)
    tokens=np.array([0,5,69,12,12,40,3,7],np.int64)
    targets=np.full((2,8),-1,np.int64);targets[0,-1]=68;targets[1,-1]=9
    tr=B.Unroll(cfg,par,lp,seed=0)
    tape=tr.forward(tokens,targets)
    ordinary=H.Trainer(cfg.with_mask('causal',B=1,T=8),par,**H.ckpt_kw(cfg,8)).forward(tokens,targets[0])
    assert np.array_equal(tape.h[0],ordinary['x'][-1]) and np.array_equal(tape.h[1],tape.h[0])
    assert np.array_equal(tape.losses[0],ordinary['loss']) and not np.asarray(tape.z).any()
    tr.base.seed=20261108  # Independent HM backward seed; recurrence/U remain0.
    result=tr.backward(tape,step=1)
    state=U.TrainState(cfg.D,cfg.D,0,frac=5);weights=lp.W8.copy().astype(np.int8)
    U.apply_update(weights,state,result['weight'],65536,0)
    assert result['weight'].any() and state.t==1 and state.rms_q>0 and state.c>0
    assert state.acc.any() or state.flips>0
    if compiled is not None:
        compiled=Path(compiled)
        np.testing.assert_array_equal(np.load(compiled/'hidden.npy'),ordinary['x'])
        np.testing.assert_array_equal(np.load(compiled/'loss.npy'),np.asarray(tape.losses))
        np.testing.assert_array_equal(np.load(compiled/'gradient.npy'),result['weight'])
        updated=compiled/'updated/latent'
        np.testing.assert_array_equal(np.load(updated/'lat.npy'),weights.astype(np.int16)<<8)
        np.testing.assert_array_equal(np.load(updated/'trit.acc.npy'),state.acc)
        expected=[state.t,state.flips,state.rms_q,state.K,state.S,state.c,5,0,state.r2>>62,state.r2&((1<<62)-1)]
        np.testing.assert_array_equal(np.load(updated/'trit.meta.npy'),expected)
        np.testing.assert_array_equal(np.load(updated/'train.meta.npy'),[2,1,0,65536,0,0,1,1])
    assert inv(source)==f['source_inventory']
    evidence=dict(native_writer_inventory_verified=True,reference_cpu_forward_identity=True,reference_nonzero_dw=int(np.count_nonzero(result['weight'])),
                  base_backward_seed=20261108,latent_seed=0,reference_first_u_step=state.t,reference_first_u_flips=state.flips,reference_first_u_rms=state.rms_q,reference_first_u_nonzero_trits=int(np.count_nonzero(weights)),
                  source_bytes_unchanged=True,compiled_model_proof=compiled is not None,receipt_pin=hashlib.sha256((out/'native_init.json').read_bytes()).hexdigest(),output_inventory_sha256=receipt['output_inventory_sha256'])
    (root/'validation.json').write_text(json.dumps(evidence,indent=2)+'\n');print(json.dumps(evidence))
