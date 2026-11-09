import copy
import json
import os
from pathlib import Path
import numpy as np
import pytest
from tfs import native_abi2 as A, native_capability as NC
from tfs.native import write_artifact


def package(tmp_path):
    step=tmp_path/'step';pkg=tmp_path/'package';out=tmp_path/'projection'
    step.mkdir();pkg.mkdir();out.mkdir()
    bundle=pkg/'native_session';calls=pkg/'native_calls'
    (bundle/'components').mkdir(parents=True);calls.mkdir()
    np.save(step/'weight.npy',np.array([1],np.int64))
    (pkg/'tokenizer.json').write_text('{}')
    artifacts={}
    for name in ('calc','sort'):
        p=bundle/'components'/f'{name}.npy'
        write_artifact(p,wires=22,inputs=[0,1],outputs=list(range(2,22)),features=np.zeros((256,0),np.int64))
        artifacts['components/'+p.name]=NC.file_hash(p)
    (bundle/'composition.npy').write_bytes(b'composition')
    artifacts['composition.npy']=NC.file_hash(bundle/'composition.npy')
    components=['unused']*10;caps=[0]*10
    for n,(i,c) in A.EXPECTED.items():components[i]=n;caps[i]=c
    m=dict(version=2,vocabulary=256,code_bits=18,artifacts=artifacts,components=components,component_caps=caps,core_widths=[20]*10)
    (bundle/'manifest.json').write_text(json.dumps(m))
    (calls/'manifest.json').write_text(json.dumps(dict(session2_manifest_sha256=NC.file_hash(bundle/'manifest.json'),artifacts={})))
    runtime=dict(version=2,required='skill-session-v2',bundle_dir='native_session',call_profile_dir='native_calls',
        bundle_manifest_sha256=NC.file_hash(bundle/'manifest.json'),call_manifest_sha256=NC.file_hash(calls/'manifest.json'),tokenizer_sha256=NC.file_hash(pkg/'tokenizer.json'))
    schema=dict(V=256,v0=200,native_runtime=runtime)
    for p in (step,pkg):(p/'tools.json').write_text(json.dumps(schema))
    projections={}
    for name in A.EXPECTED:
        p=out/(name+'_result.npy');p.write_bytes(b'projection')
        projections[name]=dict(file=p.name,sha256=NC.file_hash(p),width=1,format='safe-base-result-v1',specials=[0])
    (out/'projections.json').write_text(json.dumps(projections))
    binary=tmp_path/'binary';binary.write_bytes(b'executable')
    return step,pkg,out,binary


def test_versioned_deployment_and_changed_inactive_tensor(tmp_path):
    step,pkg,out,binary=package(tmp_path)
    d=A.build_descriptor(step,pkg,out,binary=binary)
    dep=A.Deployment(d,step,pkg,out,binary)
    try:
        dep.check()
        frozen=dep.operand('package',d['abi']['circuit_files']['calc']).read_bytes()
        p=step/'weight.npy';old=p.stat();np.save(p,np.array([2],np.int64))
        os.utime(p,ns=(old.st_atime_ns,old.st_mtime_ns))
        with pytest.raises(ValueError,match='changed'):dep.check()
        assert dep.operand('package',d['abi']['circuit_files']['calc']).read_bytes()==frozen
    finally:dep.close()


def test_pinned_permission_and_graph_replacement(tmp_path):
    step,pkg,out,binary=package(tmp_path);d=A.build_descriptor(step,pkg,out,binary=binary)
    dep=A.Deployment(d,step,pkg,out,binary)
    try:
        p=pkg/d['abi']['circuit_files']['sort'];p.write_bytes(b'other')
        with pytest.raises(ValueError,match='changed'):dep.check()
        with pytest.raises(ValueError,match='hash differs'):A.build_descriptor(step,pkg,out,binary=binary)
    finally:dep.close()
    for field,value in [('permission_input',0),('permission','always-on'),('component_bindings',{'calc':[9,5]})]:
        bad=copy.deepcopy(d);bad['abi'][field]=value
        bad['abi_sha256']=NC.digest(bad['abi']);bad['identity_sha256']=NC.digest(dict(pins=bad['pins'],abi=bad['abi']))
        bad['descriptor_id']=NC.digest({k:v for k,v in bad.items() if k!='descriptor_id'})
        with pytest.raises(ValueError):NC.verify_descriptor(bad)


def test_version_downgrade_rejected(tmp_path):
    step,pkg,out,binary=package(tmp_path);d=A.build_descriptor(step,pkg,out,binary=binary)
    d['version']=1;d['descriptor_id']=NC.digest({k:v for k,v in d.items() if k!='descriptor_id'})
    with pytest.raises(ValueError,match='version 2'):NC.verify_descriptor(d)


def test_numeric_service_authentication_precedes_permission():
    import struct
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from tfs.native_numeric_service import SignedNumericService, PROFILE
    from tfs.native_ttl import NativeRunner
    from tfs import signed_bytes as F
    local,peer,foreign=[Ed25519PrivateKey.generate() for _ in range(3)]
    runner=NativeRunner.__new__(NativeRunner);runner.deployment=object();calls=[]
    def run(skill,tokens,limit,**kwargs):
        calls.append((skill,tokens,kwargs));return dict(cut=False,data_tokens=[34,28,37])
    runner.run=run
    service=SignedNumericService(runner,local,peer.public_key(),run_nonce=[32,42,53,64])
    body=struct.pack('<8I',2,32,42,53,64,5,1,123)
    def frame(data=body,key=peer):
        return F.encode(data,profile=PROFILE,sender_private_key=key,recipient_public_key=local.public_key())
    with pytest.raises(ValueError):service.handle(frame(key=foreign))
    corrupt=bytearray(frame());corrupt[-1]^=1
    with pytest.raises(ValueError):service.handle(bytes(corrupt))
    with pytest.raises(ValueError):service.handle(frame(body+b'\0'))
    with pytest.raises(ValueError,match='nonce'):service.handle(frame(struct.pack('<8I',2,99,42,53,64,5,1,123)))
    assert not calls
    reply=service.handle(frame())
    assert calls==[('sort',[123],{'admitted':True})]
    assert F.decode(reply,profile=PROFILE,sender_public_key=local.public_key(),recipient_public_key=peer.public_key())==body[:20]+struct.pack('<3I',34,28,37)
    with pytest.raises(ValueError,match='replay'):service.handle(frame())
    assert len(calls)==1


def test_numeric_provider_requires_opt_in_and_exact_schema():
    import socket
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from tfs.signed_stream import PreboundSignedStream
    from tfs.native_numeric_service import PROFILE
    from tfs.actor_signed_provider import SignedProviderBoundary
    from tfs.actor_external import signed_result_profile
    a,b=socket.socketpair();key=Ed25519PrivateKey.generate();peer=Ed25519PrivateKey.generate()
    try:
        driver=PreboundSignedStream(a,profile=PROFILE,local_private_key=key,peer_public_key=peer.public_key(),
            target_descriptor=22,peer_descriptor=2,send_service_id=0,recv_service_id=1,max_body_bytes=64,tick_nanoseconds=1000000,relative_tick=lambda:1)
        args=dict(expected_binding_sha256=NC.digest(driver.binding),result_profile_sha256=signed_result_profile()['sha256'],receipt_key=key)
        with pytest.raises(ValueError,match='tuple'):SignedProviderBoundary(driver,**args)
        SignedProviderBoundary(driver,**args,numeric_v1=True)
    finally:a.close();b.close()
