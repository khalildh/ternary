"""Same-host authenticated ABI2/fullmodel proof with two supplied-token common CALLs.

The owner serializes Metal work at the Tern client's explicit post-batch yield.
The service process independently acquires the same lock for each native call.
No host arithmetic, JSON routing, ticket creation, or learned-routing claim.
"""
import argparse,fcntl,json,multiprocessing as mp,os,select,socket,struct,subprocess,time,traceback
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
ROOT=Path(__file__).resolve().parents[1]


def read_exact(stream,n):
    out=b''
    while len(out)<n:
        data=stream.recv(n-len(out))
        if not data:raise EOFError('signed peer closed')
        out+=data
    return out


def server(stream,ready,args,secret,peer_secret,descriptor):
    runner=None
    frames=[]
    stream.settimeout(120)  # multiprocessing preserves fd flags, not Python timeout state
    try:
        local=Ed25519PrivateKey.from_private_bytes(secret);peer=Ed25519PrivateKey.from_private_bytes(peer_secret).public_key()
        runner=NativeRunner(args.service_binary,args.step,args.service,descriptor,abi2_package=args.package,gpu_lock=args.lock,timeout=90)
        service=SignedNumericService(runner,local,peer,run_nonce=np.load(args.proof/'case/nonce.npy').tolist(),max_requests=2)
        ready.send(dict(ready=True,pid=os.getpid()))
        for _ in range(2):
            header=read_exact(stream,F.HEADER.size)
            n=F.inspect_header(header,profile=PROFILE,sender_public_key=peer,recipient_public_key=local.public_key(),max_body_bytes=256)
            frame=header+read_exact(stream,n+F.SIGNATURE_BYTES)
            response=service.handle(frame)
            frames.append(dict(request_hex=frame.hex(),reply_hex=response.hex()))
            stream.sendall(response)
        Path(args.proof/'service_executions.json').write_text(json.dumps(runner.executions,indent=2)+'\n')
    except BaseException:
        Path(args.proof/'service_error.txt').write_text(traceback.format_exc())
        try:ready.send(dict(ready=False,error=traceback.format_exc()))
        except (EOFError,BrokenPipeError):pass
        raise
    finally:
        if runner:
            Path(args.proof/'authenticated_frames.json').write_text(json.dumps(dict(profile=PROFILE.__dict__,
                peer_public_key=peer.public_bytes(Encoding.Raw,PublicFormat.Raw).hex(),
                service_public_key=local.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw).hex(),
                descriptor_id=descriptor['descriptor_id'],frames=frames),indent=2)+'\n')
            Path(args.proof/'service_executions.json').write_text(json.dumps(runner.executions,indent=2)+'\n')
            runner.close()
        stream.close()


def wait_line(proc,expected,log,timeout=120):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if select.select([proc.stdout],[],[],.2)[0]:
            line=proc.stdout.readline().decode()
            if not line:raise RuntimeError('model closed before '+expected)
            log.write(line);log.flush()
            if line.strip()==expected:return
        if proc.poll() is not None:raise RuntimeError('model exited before '+expected)
    raise TimeoutError(expected)


def main():
    p=argparse.ArgumentParser()
    for name in ('step','package','service','proof','lock','model-binary','service-binary'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.proof=a.proof.resolve();case=a.proof/'case';profile=a.proof/'provider'
    for name,pin in json.loads((a.proof/'provider_pins.json').read_text()).items():
        assert NC.file_hash(profile/name)==pin,'provider artifact changed'
    fixture_pins={p.name:NC.file_hash(p) for p in case.iterdir() if p.name in ('prompt.npy','nonce.npy','params.npy','call0.npy','call1.npy','continue.npy','expected.json')}
    (a.proof/'fixture_pins.json').write_text(json.dumps(fixture_pins,indent=2)+'\n')
    descriptor=ABI.build_descriptor(a.step,a.package,a.service,binary=a.service_binary)
    (a.proof/'descriptor.json').write_text(json.dumps(descriptor,indent=2)+'\n')
    secrets=[Ed25519PrivateKey.generate().private_bytes(Encoding.Raw,PrivateFormat.Raw,NoEncryption()) for _ in range(2)]
    local,remote=socket.socketpair();local.settimeout(120);remote.settimeout(120)
    ctx=mp.get_context('spawn');ready,child_ready=ctx.Pipe()
    worker=ctx.Process(target=server,args=(remote,child_ready,a,secrets[1],secrets[0],descriptor))
    worker.start();remote.close();assert ready.poll(60),'service bootstrap timed out';boot=ready.recv();assert boot['ready'],boot
    key=Ed25519PrivateKey.from_private_bytes(secrets[0]);peer=Ed25519PrivateKey.from_private_bytes(secrets[1]).public_key()
    tick=[2]
    driver=PreboundSignedStream(local,profile=PROFILE,local_private_key=key,peer_public_key=peer,target_descriptor=11,peer_descriptor=1,
        send_service_id=0,recv_service_id=1,max_body_bytes=64,tick_nanoseconds=10**9,relative_tick=lambda:tick[0])
    boundary=SignedProviderBoundary(driver,expected_binding_sha256=NC.digest(driver.binding),result_profile_sha256=signed_result_profile()['sha256'],receipt_key=key,numeric_v1=True)
    trace=[];leases=[];proc=None;lease=a.lock.open('a+b');locked=False
    try:
        fcntl.flock(lease,fcntl.LOCK_EX);locked=True;start=time.monotonic_ns()
        command=[str(a.model_binary),str(a.step),str(a.step),str(profile),str(a.package/'native_session'),'unused',str(case/'prompt.npy'),str(case),str(a.proof/'model')]
        with (a.proof/'model.stderr.log').open('w') as err,(a.proof/'model.stdout.log').open('w') as log:
            # Unbuffered line reading avoids select() missing prefetched records.
            proc=subprocess.Popen(command,cwd=ROOT,env=os.environ,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,bufsize=0)
            for phase in range(4):
                pre=case/str(phase)
                wait_line(proc,'ADMITTED '+str(phase),log)
                leases.append(dict(owner='fullmodel',start_ns=start,end_ns=time.monotonic_ns()))
                fcntl.flock(lease,fcntl.LOCK_UN);locked=False
                intent=np.load(str(pre)+'.admitted.npy');body=np.load(str(pre)+'.exported.npy').tobytes()
                fields={k:int(intent[v]) for k,v in I.items()};tick[0]=2+3*phase
                if phase%2==0:
                    words=list(struct.unpack('<'+'I'*(len(body)//4),body))
                    assert words[0]==fields['ticket'] and words[1:5]==np.load(case/'nonce.npy').tolist(), 'request scope differs'
                    assert words[6]==len(words)-7, 'request token count differs'
                    assert words[5]==fields['capability'],'numeric service differs from admitted logical capability'
                args={k:fields[k] for k in ('target_descriptor','peer_descriptor','source_owner','actor_id','actor_epoch','reply_byte_limit','transport_byte_budget','deadline_tick','service_id','wire_protocol_id','wire_protocol_version','payload_codec_id')}
                request=MechanicalRequest(**args,payload=body,dispatch_tick=tick[0],receipt_identity=tuple(fields[k] for k in PHYSICAL_RECEIPT_FIELDS))
                result=boundary.callbacks()[fields['service_id']](request)
                assert result.transport_status==1 and result.flags==0,('transport failed',result)
                raw=np.zeros(24,np.int64)
                for k in manifest()['correlation']:raw[R[k]]=fields[k]
                for k,v in dict(version=1,valid=1,transport_status=result.transport_status,payload_space=1,payload_byte_offset=0,
                    payload_byte_length=len(result.payload),received_tick=tick[0]+1,evidence_ref=result.evidence_ref,io_descriptor=result.io_descriptor,flags=result.flags).items():raw[R[k]]=v
                np.save(str(pre)+'.result.npy',raw);np.save(str(pre)+'.quarantine.npy',np.frombuffer(result.payload,dtype=np.int8))
                trace.append(dict(phase=phase,intent=fields,export_sha256=__import__('hashlib').sha256(body).hexdigest(),result=raw.tolist(),payload_sha256=__import__('hashlib').sha256(result.payload).hexdigest()))
                fcntl.flock(lease,fcntl.LOCK_EX);locked=True;start=time.monotonic_ns()
                proc.stdin.write(('result '+str(phase)+'\n').encode());proc.stdin.flush()
                wait_line(proc,'COMPLETION '+str(phase),log)
            wait_line(proc,'FULLMODEL_CALL_PROVIDER_COMPLETE supplied_calls=2 learned_routing=false',log)
            assert proc.wait(timeout=20)==0
        leases.append(dict(owner='fullmodel',start_ns=start,end_ns=time.monotonic_ns()))
        worker.join(30);assert worker.exitcode==0,'service did not finish'
        executions=json.loads((a.proof/'service_executions.json').read_text())
        for e in executions:
            assert not any(e['start_ns']<l['end_ns'] and l['start_ns']<e['end_ns'] for l in leases),'GPU lease overlap'
        from tokenizers import Tokenizer
        tokenizer=Tokenizer.from_file(str(a.package/'tokenizer.json'))
        outputs=[]
        for phase in (1,3):
            # Decode only after the entire workflow completes, for reporting.
            body=np.load(str(case/str(phase))+'.quarantine.npy').tobytes()
            ids=list(struct.unpack('<'+'I'*((len(body)-20)//4),body[20:]))
            outputs.append(tokenizer.decode(ids,skip_special_tokens=False))
        assert outputs==['372','10'],outputs
        positions=[np.load(str(case/str(i))+'.position.npy').tolist() for i in range(4)]
        assert positions[1][0]<positions[3][0] and all(p[1]==0 for p in positions)
        tickets=[trace[i]['intent']['ticket'] for i in (0,2)]
        assert len(set(tickets))==2 and tickets==[1,2],tickets
        ledgers=[np.load(str(case/str(i))+'.ledger.npy') for i in range(4)]
        assert [int(l[1]) for l in ledgers]==[1,1,2,2], 'extra local ticket'
        assert [int(ledgers[i][3+6*(i//2)+5]) for i in range(4)]==[1,2,1,2], 'ticket lifecycle'
        events=[np.load(p) for p in sorted(case.glob('call*.token*.event.npy'))]
        from tfs.skill_abi import EMPTY_EVENT
        assert events and all(np.array_equal(e,EMPTY_EVENT) for e in events), 'local native skill event'
        captured=[np.load(p) for p in case.glob('capture*.npy')]
        assert len(captured)==sum(len(r['tokens']) for r in json.loads((case/'expected.json').read_text()))
        traces=[np.load(p) for p in case.glob('call*.token*.trace.npy')]
        assert len(traces)==len(captured) and all(t[2]==0 and t[12]==0 and t[13]==1 and t[14]==0 and t[15]==1 for t in traces), 'tokens were not admitted as model source'
        final=np.load(a.proof/'model.calls.npy')
        assert int(final[1])==2 and all(int(final[3+6*j+5])==2 for j in range(2))
        for j in range(2):
            packet=np.load(case/f'call{j}.packet.npy')
            assert packet[0]==1 and packet[1]==0 and packet[9]==tickets[j]

        arena=np.load(a.proof/'model.arena.npy')
        actor=json.loads((a.step/'actor_v2.json').read_text())
        for j,(send,recv) in enumerate(((0,1),(2,3))):
            body=np.load(str(case/str(recv))+'.quarantine.npy').tobytes()
            ids=list(struct.unpack('<'+'I'*((len(body)-20)//4),body[20:]))
            expected=[actor['v0']+10,*ids,actor['v0']+9]
            begin,end=positions[send][0],positions[recv][0]
            assert arena[begin:end].tolist()==expected, 'protected reply did not enter decoder context'
            continued=np.load(case/f'call{j}.continued.npy')
            assert continued[6]==end+1 and continued[13]==1 and continued[14]==0
        for name,pin in fixture_pins.items():assert NC.file_hash(case/name)==pin
        from scripts.model_call_provider_audit import audit
        audit_result=audit(a.proof)
        summary=dict(passed=True,audit=audit_result,model_checkpoint=str(a.step),descriptor_id=descriptor['descriptor_id'],
            checkpoint_sha256=descriptor['pins']['checkpoint_sha256'],fullmodel_native_execution=True,
            actor_entry='Remote.consume + compiled CALL producer + Remote.poll_prepare',outputs=outputs,decoder_positions=positions,
            authenticated_peer_process=boot['pid'],boundary_binding=driver.binding,
            authenticated_frames_sha256=NC.file_hash(a.proof/'authenticated_frames.json'),same_host=True,cross_host_tested=False,
            supplied_model_tokens=True,common_calls=2,distinct_tickets=tickets,local_skill_dispatch=False,logical_closes=2,model_selected_routing=False,host_result_to_request_conversion=False,
            gpu_leases=leases,service_calls=len(executions),serialized=True,trace=trace,
            provider_pins_sha256=NC.file_hash(a.proof/'provider_pins.json'),model_executable_sha256=NC.file_hash(a.model_binary))
        (a.proof/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if k not in ('gpu_leases','trace')}))
    finally:
        if proc is not None and proc.poll() is None:proc.terminate();proc.wait(timeout=10)
        if worker.is_alive():worker.terminate();worker.join(10)
        if locked:fcntl.flock(lease,fcntl.LOCK_UN)
        lease.close();local.close()
if __name__=='__main__':main()
