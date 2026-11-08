"""CPU reference proof for a native-writer delta, not a compiled model claim."""
from pathlib import Path
import hashlib,json
import numpy as np
from tern import intref_hybrid as H,intref_hybrid_decode as HD,intref_latent as L,intref_latent_bwd as B

def validate(root):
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
    cfg,par=HD.load_params(str(source));lp=L.load(out,cfg)
    tokens=np.array([0,5,69,12,12,40,3,7],np.int64)
    targets=np.full((2,8),-1,np.int64);targets[0,-1]=68;targets[1,-1]=9
    tr=B.TritTrainer(cfg,par,lp,seed=0,gain_lr=0)
    tape=tr.forward(tokens,targets)
    ordinary=H.Trainer(cfg.with_mask('causal',B=1,T=8),par,**H.ckpt_kw(cfg,8)).forward(tokens,targets[0])
    assert np.array_equal(tape.h[0],ordinary['x'][-1]) and np.array_equal(tape.h[1],tape.h[0])
    assert np.array_equal(tape.losses[0],ordinary['loss']) and not np.asarray(tape.z).any()
    result=tr.step(tokens,targets)
    assert result['weight'].any() and tr.ts.t==1 and tr.ts.rms_q>0 and tr.ts.c>0
    assert tr.ts.acc.any() or tr.ts.flips>0
    assert inv(source)==f['source_inventory']
    evidence=dict(native_writer_inventory_verified=True,reference_cpu_forward_identity=True,reference_nonzero_dw=int(np.count_nonzero(result['weight'])),
                  reference_first_u_step=tr.ts.t,reference_first_u_flips=tr.ts.flips,reference_first_u_rms=tr.ts.rms_q,reference_first_u_nonzero_trits=int(np.count_nonzero(tr.lp.W8)),
                  source_bytes_unchanged=True,compiled_model_proof=False,receipt_pin=hashlib.sha256((out/'native_init.json').read_bytes()).hexdigest(),output_inventory_sha256=receipt['output_inventory_sha256'])
    (root/'validation.json').write_text(json.dumps(evidence,indent=2)+'\n');print(json.dumps(evidence))
