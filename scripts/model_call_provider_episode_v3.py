"""Version 3 numeric stream bridge: bounded calc/sort, unchanged receive cap.

The host transports compiled admitted frames; it never supplies fallback CALLs.
"""
import argparse,fcntl,json,multiprocessing as mp,os,socket,subprocess,time,traceback,select
from pathlib import Path
import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding,PrivateFormat,PublicFormat,NoEncryption
from tfs import native_abi2 as ABI,native_capability as NC,signed_bytes as F
from tfs.native_ttl import NativeRunner
from tfs.native_numeric_service import SignedNumericService,PROFILE
from tfs.signed_stream import PreboundSignedStream
from tfs.actor_signed_provider import SignedProviderBoundary
from tfs.actor_external import INTENT as I,RESULT as R,manifest,signed_result_profile
from tfs.external_io_bridge import MechanicalRequest,PHYSICAL_RECEIPT_FIELDS
from scripts.native_abi2_provider_proof import read_exact
ROOT=Path(__file__).resolve().parents[1]

def serve(stream,ready,args,secret,peer_secret,descriptor,actor):
    peer_out=args.out/f'peer{actor}';peer_out.mkdir()
    runner=None;frames=[];stream.settimeout(150)
    local=Ed25519PrivateKey.from_private_bytes(secret);peer=Ed25519PrivateKey.from_private_bytes(peer_secret).public_key()
    try:
        runner=NativeRunner(args.service_binary,args.step,args.service,descriptor,abi2_package=args.package,gpu_lock=args.lock,timeout=90)
        service=SignedNumericService(runner,local,peer,run_nonce=np.load(args.out/'case/nonce.npy').tolist(),max_requests=8)
        ready.send({'ready':True})
        while True:
            try:header=read_exact(stream,F.HEADER.size)
            except EOFError:break
            n=F.inspect_header(header,profile=PROFILE,sender_public_key=peer,recipient_public_key=local.public_key(),max_body_bytes=256)
            frame=header+read_exact(stream,n+F.SIGNATURE_BYTES);response=service.handle(frame)
            frames.append(dict(request_hex=frame.hex(),reply_hex=response.hex()));stream.sendall(response)
    except BaseException:
        (peer_out/'service_error.txt').write_text(traceback.format_exc());raise
    finally:
        if runner:
            (peer_out/'service_executions.json').write_text(json.dumps(runner.executions,indent=2)+'\n');runner.close()
        (peer_out/'authenticated_frames.json').write_text(json.dumps(dict(profile=PROFILE.__dict__,peer_public_key=peer.public_bytes(Encoding.Raw,PublicFormat.Raw).hex(),service_public_key=local.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw).hex(),descriptor_id=descriptor['descriptor_id'],frames=frames),indent=2)+'\n')
        stream.close()

def main():
    parser=argparse.ArgumentParser()
    for name in ('step','package','service','profile','out','lock','model-binary','service-binary'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--mode',choices=('open_loop','teacher'),required=True);a=parser.parse_args()
    deployment=json.loads((a.profile/'deployment_v3.json').read_text())
    assert deployment==dict(version=3,request_body_limit=256,reply_body_limit=64,transport_byte_budget=512,service_capabilities=[1,5],advertised_tools=['calc','sort'],sort_arguments=['a','b','c','d','e'],sort_min_items=2,sort_max_items=5,contiguous_optional=True,max_reply_tokens=11,scope='combined signed local service; no separated-discovery claim')
    deployment_pin=NC.file_hash(a.profile/'deployment_v3.json')
    case=a.out/'case';descriptor=ABI.build_descriptor(a.step,a.package,a.service,binary=a.service_binary)
    (a.out/'descriptor.json').write_text(json.dumps(descriptor,indent=2)+'\n')
    pins={str(p.relative_to(a.profile)):NC.file_hash(p) for p in a.profile.rglob('*.npy')}
    fixture_pins={p.name:NC.file_hash(p) for p in case.iterdir() if p.is_file()}
    (a.out/'pins.json').write_text(json.dumps(dict(profile=pins,fixtures=fixture_pins),indent=2)+'\n')
    secrets=[Ed25519PrivateKey.generate().private_bytes(Encoding.Raw,PrivateFormat.Raw,NoEncryption()) for _ in range(2)]
    locals=[];workers=[];ctx=mp.get_context('spawn')
    for actor in range(2):
        local,remote=socket.socketpair();local.settimeout(150);remote.settimeout(150)
        ready,child_ready=ctx.Pipe();worker=ctx.Process(target=serve,args=(remote,child_ready,a,secrets[1],secrets[0],descriptor,actor))
        worker.start();remote.close();locals.append(local);workers.append(worker)
        assert ready.poll(60) and ready.recv()['ready']
    key=Ed25519PrivateKey.from_private_bytes(secrets[0]);peer=Ed25519PrivateKey.from_private_bytes(secrets[1]).public_key()
    tick=[2];boundaries=[]
    # Explicit deployment: both permitted actor handles reach this same signed calc service.
    for actor in range(2):
        driver=PreboundSignedStream(locals[actor],profile=PROFILE,local_private_key=key,peer_public_key=peer,target_descriptor=11*(actor+1),peer_descriptor=actor+1,
            send_service_id=0,recv_service_id=1,max_body_bytes=deployment['request_body_limit'],tick_nanoseconds=10**9,relative_tick=lambda:tick[0])
        boundaries.append(SignedProviderBoundary(driver,expected_binding_sha256=NC.digest(driver.binding),result_profile_sha256=signed_result_profile()['sha256'],receipt_key=key,numeric_v1=True))
    proc=None;locked=False;leases=[];requests=[];lease=a.lock.open('a+b')
    try:
        fcntl.flock(lease,fcntl.LOCK_EX);locked=True;start=time.monotonic_ns()
        cmd=[str(a.model_binary),str(a.step),str(a.step),str(a.profile),str(a.package/'native_session'),a.mode,str(case/'prompt.npy'),str(case),str(a.out/'model')]
        with (a.out/'model.stderr.log').open('w') as err,(a.out/'model.stdout.log').open('w') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,env=os.environ,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,bufsize=0)
            deadline=time.monotonic()+150
            while time.monotonic()<deadline:
                if not select.select([proc.stdout],[],[],.2)[0]:
                    if proc.poll() is not None:raise RuntimeError('model exited without completion')
                    continue
                line=proc.stdout.readline().decode();log.write(line);log.flush()
                if not line:raise RuntimeError('model stream closed without completion')
                if line.strip()=='MODEL_RUN_COMPLETE':break
                if not line.startswith('ADMITTED '):continue
                phase=int(line.split()[1]);pre=case/str(phase)
                assert phase==len(requests) and phase<16
                leases.append(dict(owner='fullmodel',start_ns=start,end_ns=time.monotonic_ns()))
                fcntl.flock(lease,fcntl.LOCK_UN);locked=False
                fields={k:int(np.load(str(pre)+'.admitted.npy')[v]) for k,v in I.items()}
                payload=np.load(str(pre)+'.exported.npy').tobytes()
                tp=Path(str(pre)+'.tick.npy');tick[0]=int(np.load(tp)[0]) if tp.exists() else 2+3*phase
                assert fields['reply_byte_limit']==deployment['reply_body_limit'] and fields['transport_byte_budget']==deployment['transport_byte_budget']
                args={k:fields[k] for k in ('target_descriptor','peer_descriptor','source_owner','actor_id','actor_epoch','reply_byte_limit','transport_byte_budget','deadline_tick','service_id','wire_protocol_id','wire_protocol_version','payload_codec_id')}
                request=MechanicalRequest(**args,payload=payload,dispatch_tick=tick[0],receipt_identity=tuple(fields[k] for k in PHYSICAL_RECEIPT_FIELDS))
                result=boundaries[fields['actor_id']].callbacks()[fields['service_id']](request)
                assert result.transport_status==1 and result.flags==0
                raw=np.zeros(24,np.int64)
                for k in manifest()['correlation']:raw[R[k]]=fields[k]
                for k,v in dict(version=1,valid=1,transport_status=result.transport_status,payload_space=1,payload_byte_offset=64*fields['actor_id'],payload_byte_length=len(result.payload),received_tick=tick[0]+1,evidence_ref=result.evidence_ref,io_descriptor=result.io_descriptor,flags=result.flags).items():raw[R[k]]=v
                np.save(str(pre)+'.result.npy',raw);np.save(str(pre)+'.quarantine.npy',np.frombuffer(result.payload,dtype=np.int8))
                requests.append(dict(phase=phase,intent=fields,request_bytes_hex=payload.hex(),result=raw.tolist(),reply_bytes_hex=result.payload.hex()))
                fcntl.flock(lease,fcntl.LOCK_EX);locked=True;start=time.monotonic_ns()
                proc.stdin.write(f'result {phase}\n'.encode());proc.stdin.flush()
            else:raise TimeoutError('episode exceeded bounded duration')
            assert proc.wait(timeout=20)==0
        leases.append(dict(owner='fullmodel',start_ns=start,end_ns=time.monotonic_ns()))
        for stream in locals:stream.shutdown(socket.SHUT_WR)
        for worker in workers:worker.join(30);assert worker.exitcode==0
        executions=[];peer_frames=[]
        for actor in range(2):
            executions.extend(json.loads((a.out/f'peer{actor}/service_executions.json').read_text()))
            peer_frames.append(json.loads((a.out/f'peer{actor}/authenticated_frames.json').read_text()))
        save_frames=dict(profile=peer_frames[0]['profile'],peer_public_key=peer_frames[0]['peer_public_key'],service_public_key=peer_frames[0]['service_public_key'],descriptor_id=descriptor['descriptor_id'],transport='one independent signed stream per actor',frames=[dict(actor=actor,**frame) for actor,peer_data in enumerate(peer_frames) for frame in peer_data['frames']])
        (a.out/'service_executions.json').write_text(json.dumps(executions,indent=2)+'\n')
        (a.out/'authenticated_frames.json').write_text(json.dumps(save_frames,indent=2)+'\n')
        assert not any(e['start_ns']<l['end_ns'] and l['start_ns']<e['end_ns'] for e in executions for l in leases)
        assert NC.file_hash(a.profile/'deployment_v3.json')==deployment_pin
        for name,pin in pins.items():assert NC.file_hash(a.profile/name)==pin
        for name,pin in fixture_pins.items():assert NC.file_hash(case/name)==pin
        (a.out/'requests.json').write_text(json.dumps(requests,indent=2)+'\n')
        summary=dict(completed=True,mode=a.mode,model_sha256=descriptor['pins']['checkpoint_sha256'],descriptor_id=descriptor['descriptor_id'],model_binary_sha256=NC.file_hash(a.model_binary),sampled_tokens=int(len(np.load(a.out/'model.sampled.npy'))) if a.mode=='open_loop' else 0,provider_calls=len(executions),physical_requests=len(requests),gpu_leases=leases,supplied_call_tokens=a.mode=='teacher',fallback=False,training_started=False,stream_binding_version=3,deployment_sha256=deployment_pin,request_body_limit=256,reply_body_limit=64)
        (a.out/'execution.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if k!='gpu_leases'}))
    finally:
        if proc is not None and proc.poll() is None:proc.terminate();proc.wait(timeout=10)
        for worker in workers:
            if worker.is_alive():worker.terminate();worker.join(10)
        if locked:fcntl.flock(lease,fcntl.LOCK_UN)
        lease.close()
        for stream in locals:stream.close()
if __name__=='__main__':main()
