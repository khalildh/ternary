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
    from scripts.research_actors.verify_common_retirement import Control
    np.testing.assert_array_equal(Control(tmp_path/'reset.npy').step(packed),expected)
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


def test_opt_in_session_preserves_zero_retire_and_freezes_partial_utf8_fs(tmp_path):
    # This uses the labelled one-head FS plumbing sink, not actual FS semantics,
    # Metal, a real model or learned actions. It exercises the shared Q wrapper.
    from test_skill_session_v2 import fixture
    from tfs.native import file_sha256
    from tfs.skill_calls import prepare as prepare_calls
    from tfs.skill_retirement import prepare, verify_extension
    fs, calc, bundle = fixture(tmp_path)
    calls, extension = tmp_path/'calls', tmp_path/'retirement'
    identity = file_sha256(bundle/'manifest.json')
    prepare_calls(bundle,identity,calls,max_calls=4,actors=1)
    call_identity = file_sha256(calls/'manifest.json')
    prepare(bundle,identity,calls,call_identity,extension)
    verify_extension(extension,file_sha256(extension/'manifest.json'),identity,call_identity)
    c, f = calc.lay, fs.lay
    baseline = np.array([[0,0],[f.WRITE,0],[0xc3,0]],np.int64)
    np.save(tmp_path/'baseline.npy',baseline)
    np.save(tmp_path/'continuation.npy',np.array([[token,role] for token,role in
        [(c.CALC,0),(c.own[1],0),(c.ADD,0),(c.own[2],0),(c.EQ,0),(c.own[3],1),(c.DONE,1)]],np.int64))
    source=tmp_path/'session.tern'
    source.write_text('''import skill_session_v2 as Q
import skill_calls as C
import skill_fs_bytes as B
import skill_retirement_runtime as Ret
fn step(s: Q.Session,c: C.Calls,t: int,r: int) {
    let token=tensor([t],"int64")
    let role=tensor([r],"int64")
    let outer=tensor([1],"int64")
    let actor=tensor([0],"int64")
    let epoch=tensor([1],"int64")
    gpu_batch_begin()
    Q.queue_preview(s,token,role,outer)
    C.queue_admit(c,s.router.output,role,outer,actor,epoch)
    Q.queue_prepare(s,c.grants,c.tickets)
    gpu_batch_end()
    Q.execute(s)
    gpu_batch_begin()
    C.queue_complete(c,s.event,s.resolved_operation,s.route_input)
    gpu_batch_end()
}
fn save_fs(s: Q.Session,p: str) {
    save_tensor(p+".cache.npy",s.fs.fs.cache)
    save_tensor(p+".utf.npy",s.fs.utf_input[0..4])
    save_tensor(p+".field.npy",s.fs.field_bytes)
    save_tensor(p+".state.npy",s.fs.front.input[0..3])
    save_tensor(p+".copy.npy",s.fs.front.input[9..10])
    save_tensor(p+".clock.npy",s.fs.fs.clock[0..1])
    save_tensor(p+".stable.npy",s.fs.stable)
}
let p=args()[0]
let old=Q.load(p+"/session2")
let fresh=Q.new_context(old)
let s=Q.with_retirement(fresh,p+"/retirement")
let oldc=C.load(p+"/calls")
let freshc=C.load(p+"/calls")
gpu_batch_begin()
C.queue_initialize(oldc,tensor([0],"int64"),tensor([1],"int64"))
C.queue_initialize(freshc,tensor([0],"int64"),tensor([1],"int64"))
gpu_batch_end()
let c=C.with_retirement(freshc,p+"/retirement")
let baseline=load_tensor(p+"/baseline.npy","int64",2)
for row in 0..len(baseline) {
    step(old,oldc,baseline[row][0],baseline[row][1])
    step(s,c,baseline[row][0],baseline[row][1])
    assert(old.control == s.control & old.event == s.event,"zero-retire control differs")
    assert(oldc.ledger.output == c.ledger.output,"zero-retire logical ledger differs")
    assert(old.fs.fs.cache == s.fs.fs.cache & old.fs.utf_input == s.fs.utf_input,"zero-retire private FS differs")
}
save_fs(s,p+"/before")
save_fs(old,p+"/other-before")
# Controller cancellation precedes Q owner/event retirement. It is a supplied
# graph command here, not a host policy or a successful backend completion.
let cancel=tensor([4,0,1,0,0,4,1,1,1,4],"int64")
gpu_batch_begin()
launch(C.copy_prefix,1,c.ledger.output,c.ledger_input,c.state_size)
launch(Ret.copy_to,1,cancel,c.ledger_input,10,c.state_size)
B.queue_graph(c.ledger,c.ledger_input)
launch(C.copy_prefix,1,c.ledger.output,c.input,c.state_size)
Q.queue_retire(s,tensor([1,0],"int64"))
gpu_batch_end()
let continuation=load_tensor(p+"/continuation.npy","int64",2)
for row in 0..len(continuation) { step(s,c,continuation[row][0],continuation[row][1]) }
step(s,c,512,0)
save_tensor(p+"/denied-admission.npy",c.admission)
step(s,c,0,0)
gpu_batch_begin()
Q.queue_common_span(s,tensor([169],"int64"),tensor([4,0,1],"int64"),
    tensor([1,0],"int64"),tensor([2,-1],"int64"),tensor([1],"int64"))
gpu_batch_end()
Q.execute_common_span(s,tensor([169],"int64"))
save_fs(s,p+"/after")
save_fs(old,p+"/other-after")
save_tensor(p+"/ledger.npy",c.ledger.output)
save_tensor(p+"/control.npy",s.control)
save_tensor(p+"/owner.npy",s.route_input)
let ret=match s.retirement { Some(r)=>r,None=>panic("missing retirement") }
save_tensor(p+"/safe.npy",ret.safe_caps)
save_tensor(p+"/retired.npy",ret.caps)
''')
    proc=subprocess.run([sys.executable,'-m','tern',str(source),str(tmp_path)],cwd=ROOT,
                        env={**os.environ,'TERN_PATH':str(ROOT/'examples'),'TERN_NO_GPU':'1','TERN_DEVICE':'cpu'},
                        capture_output=True,text=True,timeout=30)
    assert proc.returncode==0,proc.stdout+proc.stderr
    for name in ('cache','utf','field','state','copy','clock','stable'):
        np.testing.assert_array_equal(np.load(tmp_path/f'before.{name}.npy'),np.load(tmp_path/f'after.{name}.npy'))
        np.testing.assert_array_equal(np.load(tmp_path/f'other-before.{name}.npy'),np.load(tmp_path/f'other-after.{name}.npy'))
    assert np.load(tmp_path/'before.utf.npy')[0]==1  # genuinely incomplete UTF8
    assert np.load(tmp_path/'denied-admission.npy').tolist()==[0,3,1,4]
    ledger=np.load(tmp_path/'ledger.npy')
    assert ledger[1:3].tolist()==[3,4] and ledger[8]==4 and ledger[14]==2 and ledger[20]==3
    assert np.load(tmp_path/'control.npy')[2+f.WRITE]==1
    assert np.load(tmp_path/'control.npy')[2+c.CALC]==0
    assert np.load(tmp_path/'retired.npy').tolist()==[1,0]
    assert np.load(tmp_path/'safe.npy').tolist()==[1,0]
    assert np.load(tmp_path/'owner.npy')[0]==-1


def test_independent_native_reference_respects_device_feature_input_map(tmp_path):
    from scripts.research_actors.verify_common_retirement import Control
    from tfs.native import write_artifact
    artifact=tmp_path/'reference.npy'
    write_artifact(artifact,wires=8,constants=[(0,1)],inputs=[3,2],outputs=[7,6],
                   operations=[(1,6,[(2,1),(4,-1)],[(0,1)]),(2,7,[(6,1)],[(5,1)])],
                   feature_wires=[4,5],features=[[3,1],[8,-1],[1,1]],token_input=1,capacity=1)
    ref=Control(artifact)
    assert ref.step(np.array([999,2],np.int64)).tolist()==[1,1]
    assert ref.step(np.array([999,1],np.int64)).tolist()==[0,-7]
    assert ref.step(np.array([999,0],np.int64)).tolist()==[-3,-3]
