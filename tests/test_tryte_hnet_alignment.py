"""Independent normalized/shifted-alignment gradients and causal boundaries."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['embedding','enc','wq','wk','down','up','residual','dec','head']


def reference(weights, teacher_e, teacher_h, period, reference_probability=None):
    emb, enc, wq, wk, down, up, residual, dec, head = weights
    symbols, targets = [515,97,98,99], np.array([97,-1,99,100])
    def rms(x):
        return x / np.sqrt((x*x).mean(-1,keepdims=True)+1e-6)
    state = np.zeros(3)
    raw = []
    for symbol in symbols:
        state = np.tanh(emb[symbol] + enc @ state)
        raw.append(state)
    h = rms(np.array(raw))
    q,k = h @ wq.T,h @ wk.T
    prob = np.r_[1., .5*(1-(q[1:]*k[:-1]).sum(-1)/
                        ((np.linalg.norm(q[1:],axis=-1)+1e-6)*(np.linalg.norm(k[:-1],axis=-1)+1e-6)))]
    if period:
        prob = (np.arange(len(h)) % period == 0).astype(float)
    starts = np.flatnonzero(prob >= .5)
    owners = np.cumsum(prob >= .5)-1
    chunks = h[starts] @ down.T
    z = rms(chunks) @ up.T
    state = np.zeros(3)
    smooth = []
    for at,row in zip(starts,z):
        state = prob[at]*row+(1-prob[at])*state
        smooth.append(state)
    confidence = np.ones(len(h))
    if reference_probability is not None and not period:
        confidence += np.where(prob>=.5,1.,-1.)*(prob-reference_probability)
    decoded,state = [],np.zeros(3)
    for t in range(len(h)):
        state = np.tanh(smooth[owners[t]]*confidence[t]+residual@h[t]+dec@state)
        decoded.append(state)
    logits = rms(np.array(decoded)) @ head.T
    keep = targets >= 0
    x = logits[keep]; y = targets[keep]
    peak = x.max(-1)
    loss = (np.log(np.exp(x-peak[:,None]).sum(-1))+peak-x[np.arange(len(y)),y]).mean()
    if not period:
        F,G = len(starts)/len(h),prob.mean()
        loss += .03*4/3*(3*F*G+(1-F)*(1-G))
        pp = 1e-5+.99998*prob[1:]
        boundary = np.array([0,0,1])
        loss -= (boundary*np.log(pp)+(1-boundary)*np.log1p(-pp)).mean()
    matched = np.array([0,0,1,1])[starts]
    te,th = teacher_e[matched],teacher_h[matched]
    loss += .02*np.mean(np.mean((chunks-te)**2,-1)/(np.mean(te**2,-1)+1e-6))
    loss += .01*np.mean(np.mean((chunks-th)**2,-1)/(np.mean(th**2,-1)+1e-6))
    return loss,logits,prob


@pytest.mark.parametrize('compiled,period',[(False,0),(True,0),(True,2)])
def test_normalized_shifted_gradients(tmp_path,compiled,period):
    rng = np.random.default_rng(531)
    shapes=[(729,3)]+[(3,3)]*7+[(729,3)]
    weights=[rng.normal(0,.3,s).astype(np.float32) for s in shapes]
    te=rng.normal(0,.2,(3,3)).astype(np.float32)
    th=rng.normal(0,.4,(3,3)).astype(np.float32)
    for name,w in zip(NAMES,weights):np.save(tmp_path/(name+'.npy'),w)
    arrays={'source':np.array([257,259,259,259,258,97,98,99,100],np.int16),
            'labels':np.array([-1]*5+[97,-1,99,100],np.int16),
            'offsets':np.array([0,5,7,9],np.int64),
            'teacher_embedding':te,'teacher_hidden':th}
    for name,x in arrays.items():np.save(tmp_path/(name+'.npy'),x)
    source=ROOT/'examples/tryte_hnet_alignment_gradient.tern'
    if compiled:
        from tern.compiler import build
        executable=tmp_path/'gradient'
        build(source.read_text(),str(executable),path=str(source))
        command=[str(executable)]
    else:command=[sys.executable,'-m','tern',str(source)]
    result=subprocess.run([*command,str(tmp_path),str(tmp_path),str(period)],cwd=ROOT,
                          env={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu'},
                          capture_output=True,text=True,timeout=45)
    assert result.returncode==0,result.stdout+result.stderr
    np.testing.assert_array_equal(np.load(tmp_path/'teacher_index.npy'),[0,0,1,1])
    np.testing.assert_array_equal(np.load(tmp_path/'boundary.npy'),[1,0,0,1])
    double=[w.astype(float) for w in weights]
    _,logits,prob=reference(double,te.astype(float),th.astype(float),period)
    np.testing.assert_allclose(np.load(tmp_path/'logits.npy'),logits,atol=2e-6)
    np.testing.assert_allclose(np.load(tmp_path/'probability.npy'),prob,atol=2e-6)
    for m,w in enumerate(double):
        analytic=np.load(tmp_path/f'g{m}.npy')
        coords=[(0,0),(1,1),(2,2)] if w.shape[0]==3 else [(515,0),(97,1),(98,2)]
        for coord in coords:
            original=w[coord]
            w[coord]=original+1e-5
            plus=reference(double,te,th,period,prob)[0]
            w[coord]=original-1e-5
            minus=reference(double,te,th,period,prob)[0]
            w[coord]=original
            assert analytic[coord]==pytest.approx((plus-minus)/2e-5,rel=.005,abs=2e-5),(NAMES[m],coord)


def test_aligned_driver_exact_continuation_and_controls(tmp_path):
    from tern.compiler import build
    from tern.intref_hybrid import Cfg, mat_names, gain_names
    base,data=tmp_path/'base',tmp_path/'data'
    base.mkdir();data.mkdir()
    cfg=Cfg(729,8,1,1,4,4,1,8)
    np.save(base/'cfg.npy',cfg.vec())
    rng=np.random.default_rng(45)
    for name,rows,cols in mat_names(cfg):
        matrix=np.zeros((rows,cols),np.int16)
        if name=='E':matrix=rng.integers(-8192,8193,(rows,cols),dtype=np.int16)
        np.save(base/(name+'.npy'),matrix)
        np.save(base/(name+'.e.npy'),np.full(rows,16777216,np.int64))
    for name in gain_names(cfg):np.save(base/(name+'.npy'),np.full(8,65536,np.int64))
    source=np.array([257,259,259,259,258,97,98,99,100]*2,np.int16)
    labels=source.copy();labels[:5]=labels[9:14]=-1;labels[6]=-1
    arrays=dict(symbols=source,labels=labels,byte_flags=np.tile([0]*5+[1]*4,2).astype(np.int8),
                legacy_ids=np.array([0,100,101,0,102,103],np.int32),
                legacy_offsets=np.array([0,5,7,9,14,16,18],np.int64),
                documents=np.array([[0,3,0,9,4,3],[3,6,9,18,4,4]],np.int64))
    for name,x in arrays.items():np.save(data/(name+'.npy'),x)
    source_path=ROOT/'examples/tryte_hnet_aligned_adapt.tern'
    executable=tmp_path/'adapt'
    build(source_path.read_text(),str(executable),path=str(source_path))
    env={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu','TERN_TRYTE_VERIFY_RETRY':'1','TERN_TRYTE_REPLAY_PERIOD':'4'}
    def run(output,initial,steps,offset=0,mode='learned',replay='-',period=4):
        command=[executable,base,data,output,initial,str(steps),'16','.001','0',str(offset),mode,'4',replay]
        result=subprocess.run(list(map(str,command)),cwd=ROOT,env=env|{'TERN_TRYTE_REPLAY_PERIOD':str(period)},capture_output=True,text=True,timeout=45)
        assert result.returncode==0,result.stdout+result.stderr
    whole,first,resumed=(tmp_path/x for x in ['whole','first','resumed'])
    run(whole,'-',4,replay=data)
    run(first,'-',2,replay=data)
    run(resumed,first,2,2,replay=data)
    for name in NAMES:
        np.testing.assert_array_equal(np.load(whole/(name+'.npy')),np.load(resumed/(name+'.npy')))
    np.testing.assert_array_equal(np.load(resumed/'architecture.npy'),[2,1,0,1,4,4,1])
    full=np.load(whole/'documents.npy')
    split=np.vstack([np.load(first/'documents.npy'),np.load(resumed/'documents.npy')])
    np.testing.assert_array_equal(full[:,[i for i in range(19) if i!=7]],split[:,[i for i in range(19) if i!=7]])
    np.testing.assert_array_equal(full[:,17],[1,0,0,0])
    np.testing.assert_array_equal(full[:,4],[3,3,4,3])
    paired,pa,pb=(tmp_path/x for x in ['paired','paired-a','paired-b'])
    run(paired,'-',4,replay=data,period=2)
    run(pa,'-',2,replay=data,period=2)
    run(pb,pa,2,2,replay=data,period=2)
    for name in NAMES:np.testing.assert_array_equal(np.load(paired/(name+'.npy')),np.load(pb/(name+'.npy')))
    np.testing.assert_array_equal(np.load(paired/'documents.npy')[:,17],[1,0,1,0])
    np.testing.assert_array_equal(np.load(paired/'documents.npy')[:,4],[3,3,4,4])
    assert (paired/'replay_period.txt').read_text()=='2\n'
    evaluated=tmp_path/'evaluated'
    run(evaluated,whole,-2)
    np.testing.assert_array_equal(np.load(evaluated/'documents.npy')[:,4],[3,4])
    score_source=ROOT/'examples/tryte_hnet_aligned_score.tern'
    score_executable=tmp_path/'score'
    build(score_source.read_text(),str(score_executable),path=str(score_source))
    scored=tmp_path/'scored'
    result=subprocess.run(list(map(str,[score_executable,base,data,scored,whole,2,16,0,0])),
                          cwd=ROOT,env=env,capture_output=True,text=True,timeout=45)
    assert result.returncode==0,result.stdout+result.stderr
    np.testing.assert_allclose(np.load(scored/'documents.npy')[:,:7],
                               np.load(evaluated/'documents.npy')[:,:7],atol=1e-6)
    np.save(data/'legacy_mask.npy',np.array([0,1,1,0,1,1],np.int8))
    controls=np.zeros(cfg.V,np.int8);controls[0]=1;np.save(data/'controls.npy',controls)
    baseline_source=ROOT/'examples/tryte_hnet_baseline.tern';baseline_executable=tmp_path/'baseline'
    build(baseline_source.read_text(),str(baseline_executable),path=str(baseline_source))
    baseline_out=tmp_path/'baseline-offset'
    result=subprocess.run(list(map(str,[baseline_executable,base,data,baseline_out,1,16,0,1])),
                          cwd=ROOT,env=env,capture_output=True,text=True,timeout=45)
    assert result.returncode==0,result.stdout+result.stderr
    reference=np.load(baseline_out/'documents.npy')
    np.testing.assert_array_equal(reference[0,1:3],[3,6])
    assert reference[0,4]==4
    for mode in ['fixed','no-trunk']:
        trained=tmp_path/mode
        run(trained,'-',2,mode=mode)
        rows=np.load(trained/'documents.npy')
        assert np.isfinite(rows).all()
        np.testing.assert_array_equal(rows[:,4],[3,4])
        if mode=='fixed':np.testing.assert_array_equal(rows[:,8],[1,1])
        else:np.testing.assert_array_equal(rows[:,11:13],0)

    # A fully masked scheduled window advances continuation metadata without
    # changing any outer parameter or inventing a loss/update measurement.
    np.save(data/'labels.npy',np.full_like(labels,-1))
    skipped=tmp_path/'skipped'
    run(skipped,whole,1,4)
    for name in NAMES:
        np.testing.assert_array_equal(np.load(skipped/(name+'.npy')),np.load(whole/(name+'.npy')))
    skipped_rows=np.load(skipped/'documents.npy')
    np.testing.assert_array_equal(skipped_rows[:,4:16],0)
    assert skipped_rows[0,16]==4
    np.testing.assert_array_equal(np.load(skipped/'architecture.npy'),[2,1,0,1,4,5,1])
    np.save(data/'labels.npy',labels)

    # Cache equivalence must exercise nonzero attention/cube weights, not only
    # the identity training fixture. These are isolated temporary test assets.
    for name,rows,cols in mat_names(cfg):
        if name!='E':
            np.save(base/(name+'.npy'),rng.integers(-8192,8193,(rows,cols),dtype=np.int16))
            np.save(base/(name+'.e.npy'),np.full(rows,1048576,np.int64))
    cache_source=ROOT/'examples/tryte_hnet_cached_test.tern'
    cache_executable=tmp_path/'cache'
    build(cache_source.read_text(),str(cache_executable),path=str(cache_source))
    result=subprocess.run([str(cache_executable),str(base),str(tmp_path)],cwd=ROOT,env=env,
                          capture_output=True,text=True,timeout=45)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'PASS cached normalized' in result.stdout
    capacity_source=ROOT/'examples/tryte_cache_capacity_test.tern'
    capacity_executable=tmp_path/'capacity'
    build(capacity_source.read_text(),str(capacity_executable),path=str(capacity_source))
    result=subprocess.run([str(capacity_executable),str(base)],cwd=ROOT,env=env,
                          capture_output=True,text=True,timeout=45)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'PASS cache capacity16/2048' in result.stdout


@pytest.mark.parametrize('compiled',[False,True])
def test_workflow_frame_validation(compiled):
    command=[sys.executable,'-m','tern.test']
    if compiled:command.append('--compiled')
    command.append('examples/tryte_workflow_test.tern')
    result=subprocess.run(command,cwd=ROOT,env={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu'},
                          capture_output=True,text=True,timeout=45)
    assert result.returncode==0,result.stdout+result.stderr
    assert '1 passed' in result.stdout


@pytest.mark.parametrize('compiled',[False,True])
def test_independent_workflow_call_budgets(tmp_path,compiled):
    from test_skill_session_v2 import fixture
    from tfs.native import file_sha256
    from tfs.skill_calls import prepare
    from tern.compiler import build
    _,_,bundle=fixture(tmp_path)
    calls=tmp_path/'calls'
    prepare(bundle,file_sha256(bundle/'manifest.json'),calls,max_calls=1,actors=1)
    source=ROOT/'examples/tryte_calls_context_test.tern'
    if compiled:
        if os.environ.get('TERN_NO_GPU')=='1':
            pytest.skip('Native explicit skill kernels require Metal; interpreter covers CPU')
        executable=tmp_path/'contexts'
        build(source.read_text(),str(executable),path=str(source))
        command=[str(executable)]
    else:command=[sys.executable,'-m','tern',str(source)]
    result=subprocess.run([*command,str(calls)],cwd=ROOT,
                          env={**os.environ,'TERN_DEVICE':'cpu'},
                          capture_output=True,text=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'PASS fresh independent' in result.stdout
