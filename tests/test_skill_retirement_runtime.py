"""CPU kernel binding proof; native real-vocabulary retirement is still separate.

The reset circuit is evaluated independently and through the actual runtime's
prepare/apply kernels, including private child flags and device acknowledgement.
"""
import os
import subprocess
import sys

import numpy as np

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph, normalize


def test_runtime_applies_the_compiled_reset_and_captures_private_safe_witness(tmp_path):
    source = tmp_path / 'export.tern'
    source.write_text('import skill_retirement as R\n'
                      'R.export(R.build(3,[0,1,2],[(0,40),(1,50),(2,60)]),args()[0])\n')
    env = {**os.environ, 'TERN_PATH': str(ROOT/'examples/wire'), 'TERN_NO_GPU': '1'}
    proc = subprocess.run([sys.executable, '-m', 'tern', str(source), str(tmp_path)],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, proc.stdout+proc.stderr
    normalize(tmp_path, tmp_path/'reset.npy')
    np.save(tmp_path/'config.npy', np.array([1,3,3,100,11,25,12,105,9,18,4,3], np.int64))
    np.save(tmp_path/'starts.npy', np.array([[0,40],[1,50],[2,60]], np.int64))
    state = np.array([0,1,7,0,0], np.int64)
    event = np.array([-1,-1,-1,-1,0,0,0,1,7,0,0,0], np.int64)
    control = np.zeros(105, np.int64)
    control[:2], control[2+50], control[102:] = [1,100], 1, [1,1,1]
    rows = dict(state=state, event=event, control=control, routes=np.ones(3,np.int64),
                requested=np.array([1,0,0],np.int64), fronts=np.array([1,0,1],np.int64))
    for name, value in rows.items(): np.save(tmp_path/(name+'.npy'), value)
    source.write_text('''import skill_retirement_runtime as R
let p=args()[0]
let r=R.load(p,3,3,100,11,12)
let requested=load_tensor(p+"/requested.npy","int64",1)
let state=load_tensor(p+"/state.npy","int64",1)
let control=load_tensor(p+"/control.npy","int64",1)
let event=load_tensor(p+"/event.npy","int64",1)
let routes=load_tensor(p+"/routes.npy","int64",1)
let fronts=load_tensor(p+"/fronts.npy","int64",1)
let router=zeros("int64",[14])-7
let composition=zeros("int64",[15])-9
gpu_batch_begin()
launch(R.copy_to,1,fronts,r.front_active,3,0)
R.queue(r,requested,state,control,event,routes)
R.queue_router(r,router)
R.queue_composition(r,composition)
gpu_batch_end()
let child=R.new_context(r)
save_tensor(p+"/actual-input.npy",r.input)
save_tensor(p+"/actual-output.npy",r.reset.output)
save_tensor(p+"/actual-caps.npy",r.caps)
save_tensor(p+"/actual-safe.npy",r.safe_caps)
save_tensor(p+"/actual-state.npy",state)
save_tensor(p+"/actual-control.npy",control)
save_tensor(p+"/actual-event.npy",event)
save_tensor(p+"/actual-routes.npy",routes)
save_tensor(p+"/actual-fronts.npy",r.front_active)
save_tensor(p+"/actual-router.npy",router)
save_tensor(p+"/actual-composition.npy",composition)
save_tensor(p+"/child-caps.npy",child.caps)
save_tensor(p+"/child-safe.npy",child.safe_caps)
''')
    proc = subprocess.run([sys.executable, '-m', 'tern', str(source), str(tmp_path)],
                          cwd=ROOT, env={**env, 'TERN_PATH': str(ROOT/'examples'), 'TERN_DEVICE':'cpu'},
                          capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, proc.stdout+proc.stderr
    read = lambda name: np.load(tmp_path/(name+'.npy'))
    packed = np.r_[np.zeros(3,np.int64), rows['requested'], state, control[:2], event,
                   rows['routes'], rows['fronts'], control[2+np.array([40,50,60])]]
    expected = WireGraph(tmp_path).step(packed)
    np.testing.assert_array_equal(read('actual-input'), packed)
    np.testing.assert_array_equal(read('actual-output'), expected)
    for name, lo, hi in [('caps',0,3),('state',3,8),('event',10,22),('routes',22,25),
                         ('fronts',25,28),('safe',31,34)]:
        np.testing.assert_array_equal(read('actual-'+name), expected[lo:hi])
    updated = control.copy()
    updated[:2], updated[102:], updated[2+np.array([40,50,60])] = expected[8:10], expected[22:25], expected[28:31]
    np.testing.assert_array_equal(read('actual-control'), updated)
    np.testing.assert_array_equal(read('actual-router'), np.r_[np.full(11,-7),expected[:3]])
    np.testing.assert_array_equal(read('actual-composition'), np.r_[np.full(12,-9),expected[:3]])
    assert read('actual-safe').tolist() == [1,0,0]
    assert not np.any(read('child-caps')) and not np.any(read('child-safe'))
