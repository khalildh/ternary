"""CPU exact-artifact and source-backed audit of silent idle ordinary prose."""
import argparse
import itertools
import json
import os
from pathlib import Path
import numpy as np
from ternary.paths import ROOT
from tfs.native import file_sha256
from tfs.native_verify import Circuit


def audit(package,step,out):
    assert os.environ.get('TERN_NO_GPU')=='1'
    package,step,out=map(Path,(package,step,out));assert not out.exists()
    m=json.loads((package/'session/manifest.json').read_text());b=json.loads((package/'binding_v2/manifest.json').read_text())
    cm=json.loads((package/'calls/manifest.json').read_text());meta=json.loads((step/'tools.json').read_text())
    assert file_sha256(step/'tools.json')==m['source_tools_sha256']
    assert file_sha256(package/'session/manifest.json')==b['session2_manifest_sha256']==cm['session2_manifest_sha256']
    def graph(folder,name,manifest):return Circuit(package/folder/name,expected_sha256=manifest['artifacts'][name],max_work_bytes=128*1024**2)
    router=graph('session','router/route.npy',m);adapter=graph('binding_v2','adapter.npy',b)
    special={t['id'] for t in json.loads((step/'tokenizer.json').read_text())['added_tokens'] if t.get('special')}
    ordinary=np.array([i for i in range(meta['v0']) if i not in special and i!=0],np.int64)
    # Router direct token use is BOS==0; adapter direct comparison is confined to
    # replay, which is false here. All other token-dependent branches use these
    # immutable feature rows. Source hashes below pin this equivalence argument.
    features=np.concatenate([router.ftable[ordinary],adapter.ftable[ordinary]],axis=1)
    unique,indices=np.unique(features,axis=0,return_index=True);representatives=ordinary[indices]
    n=len(m['available']);nc=len(m['components']);rows=[]
    for token,grant,history,source in itertools.product(representatives,(0,1),(0,1024),(0,1)):
        x=np.zeros(len(router.input_w),np.int64);x[:8]=[-1,0,-1,-1,-1,token,0,1]
        x[8:8+n]=grant;x[8+n:8+2*n]=1;x[8+2*n:8+3*n]=history;x[8+3*n:]=source;rows.append(x)
    routed=router.evaluate(np.array(rows));assert not routed[:,:n].any()
    assert np.all(routed[:,2*n:2*n+2]==-1)
    assert not routed[:,2*n+4:].any(),'frontend/clock/output/abort must be silent'
    assert np.all(routed[:,2*n+2:2*n+4]==1),'actor enable and transient control refresh remain observable'
    bx=[]
    for token,latest,calls,actor,prior_actor in itertools.product(representatives,(0,1),(0,1),(0,7),(-1,7)):
        bx.append([0,-1,-1,token,0,1,-1,0,0,0,0,-1,0,actor,12,prior_actor,11,latest,calls])
    bx=np.array(bx,np.int64);by=adapter.evaluate(bx)
    assert not by[:,[0,9,16,17,18]].any(),'binder phase/execute/reject/observer/BOS must be silent'
    np.testing.assert_array_equal(by[:,1:3],bx[:,1:3]);np.testing.assert_array_equal(by[:,3:5],bx[:,15:17])
    np.testing.assert_array_equal(by[:,19:21],bx[:,17:19]);assert np.all(by[:,10:14]==-1)
    commit=graph('session','commit.npy',m)
    ci=np.array([[-1,0,-1,-1,-1,1,-1,-1,-1,-1,-1,0,0,-1,0,-1,-1,-1,1,0,-1]],np.int64)
    co=commit.evaluate(ci)[0];np.testing.assert_array_equal(co[:5],ci[0,:5]);assert co[-1]==1
    # Verify ledger state preservation with real initialized and live/terminal
    # records, including unresolved operations belonging to another capability.
    binding=graph('calls','binding.npy',cm);ledger=graph('calls','ledger.npy',cm)
    size=3+6*cm['max_calls'];at=size+2*n
    state=np.zeros(size,np.int64);state[:3]=[1,4,5]
    for j,status in enumerate((1,2,3,4)):state[3+6*j:9+6*j]=[j+1,0,12,j+1,-1,status]
    ledger_checks=[]
    for phase in (1,2,3):
        x=np.zeros(len(binding.input_w),np.int64);x[:size]=state
        x[size+n:at]=-1;x[at:at+5]=[0,1,0,12,phase]
        x[at+5:at+17]=co[5:17];x[at+17]=7;x[at+18]=-1
        y=binding.evaluate(x[None,:])[0]
        assert y[size]==-1 and y[-1]==-1
        z=ledger.evaluate(y[None,:size+10])[0]
        np.testing.assert_array_equal(z[:size],state);assert z[size]==0 and z[size+2]==0
        ledger_checks.append(dict(phase=phase,event=int(y[size]),charged=int(z[size+2])))
    # BOS is deliberately NOT part of the omission rule.
    bos=rows[-1].copy();bos[5]=0;bos[8+2*n:8+3*n]=1024
    bos_result=router.evaluate(bos[None,:])[0];assert np.any(bos_result[3*n+4:3*n+4+nc])
    sources=['scripts/stage1_audit_idle_prose.py','examples/wire/skill_route.tern','examples/wire/skill_route_commit.tern',
        'examples/wire/skill_bind_adapter.tern','examples/wire/skill_call_binding.tern','examples/wire/actor_calls.tern',
        'examples/skill_session_v2.tern','examples/skill_bind_session.tern','examples/skill_runtime.tern','examples/skill_calls.tern','examples/skill_fs_frontend.tern','examples/skill_fs_bytes.tern']
    result=dict(status='passed',TERN_NO_GPU='1',backend='CPU exact serialized artifact evaluator plus pinned source argument',
        ordinary_legacy_ids=len(ordinary),token_feature_classes=len(unique),representatives=representatives.tolist(),
        router_conditions=len(rows),adapter_conditions=len(bx),ledger_checks=ledger_checks,
        gate='persistent route_input owner=-1, binder phase=0, no pending native or binder forcing; ordinary non-special non-BOS token',
        conclusion='No frontend/component/binder execution or observation clocks, semantic histories, ownership/force state, validity bits, or Calls state advance.',
        scratch_caveat='Feeding idle prose does refresh current_owner, events, deny/source-route buffers and Calls transient grant outputs. Omission is semantic-state equivalence, not bitwise equality of all buffers. Actor-enable output would also be1; no actor parser equivalence is claimed.',
        future_route_argument='source_routes are consumed only by an owned role1 force event; the next admitted owner event recomputes its composition routes before any such event. Prior terminal event/grants are not reused for ledger admission.',
        scope='Current unretired Session2/binding_v2/Calls package and ordinary idle prose. No arbitrary actor/provider parser or active-tool argument omission. Graph-local deny masks are static; no all-capability dynamic-deny equivalence claim.',
        manifests={str(package/p):file_sha256(package/p) for p in ['session/manifest.json','binding_v2/manifest.json','calls/manifest.json']},
        artifact_sha256={name:g.identity for name,g in [('router',router),('adapter',adapter),('commit',commit),('call_binding',binding),('ledger',ledger)]},
        source_sha256={p:file_sha256(ROOT/p) for p in sources})
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('package');p.add_argument('step');p.add_argument('out');a=p.parse_args()
    print(json.dumps(audit(a.package,a.step,a.out),indent=2))
