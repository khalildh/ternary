"""Focused admission/projection audit of a completed supplied-action proof."""
import argparse,fcntl,json,os,subprocess
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from tfs import native_abi2 as A,native_capability as NC,native_ttl as NT,msg_rt as MR,msg as M
from tfs.actor_artifact import WireGraph


def main():
    p=argparse.ArgumentParser()
    for name in ('step','package','service','proof','lock'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();graph=WireGraph(a.proof/'wire/application_project');checks=[]
    for phase in (1,3,5):
        x=np.load(str(a.proof/'case'/str(phase))+'.projection_input.npy');positive=graph.step(x)
        expected=np.load(str(a.proof/'case'/str(phase))+'.projected.npy')[64:64+int(positive[1])]
        assert positive[0]==1 and positive[1]>0 and np.array_equal(positive[18:18+len(expected)],expected)
        for token in (0,1,177286,178041,178366,2**32-1):
            bad=x.copy();bad[59:63]=np.frombuffer(token.to_bytes(4,'little'),np.uint8)
            y=graph.step(bad);assert y[0]==1 and y[1]==0 and y[7]==134
            checks.append(dict(phase=phase,rejected_token=token,copied=0,error=134))
        bad=x.copy();bad[43]+=1;y=graph.step(bad);assert y[0]==0 and y[1]==0
        checks.append(dict(phase=phase,wrong_nonce_no_wake=True))
    binary=a.service/'native_skill_rpc';d=A.build_descriptor(a.step,a.package,a.service,binary=binary)
    runner=NT.NativeRunner(binary,a.step,a.service,d,abi2_package=a.package,gpu_lock=a.lock,timeout=90)
    denied=[]
    try:
        for phase,skill in ((0,'sort'),(2,'calc')):
            body=np.load(str(a.proof/'case'/str(phase))+'.exported.npy').tobytes();words=np.frombuffer(body,'<u4');tokens=words[7:].astype(np.int64)
            try:runner.run(skill,tokens.tolist(),16)
            except ValueError as e:assert 'admission' in str(e)
            else:raise AssertionError('permission bypass')
            inp=a.proof/(skill+'.denied.input.npy');out=a.proof/(skill+'.denied.output.npy');np.save(inp,tokens)
            with a.lock.open('a+b') as lease:
                fcntl.flock(lease,fcntl.LOCK_EX)
                run=subprocess.run([str(binary),str(a.package/d['abi']['circuit_files'][skill]),str(inp),str(out),'16',
                    str(a.service/d['abi']['result_projections'][skill]['file']),'abi2-permission-v1','0'],capture_output=True,text=True,timeout=90)
                fcntl.flock(lease,fcntl.LOCK_UN)
            (a.proof/(skill+'.denied.log')).write_text(run.stdout+run.stderr)
            assert run.returncode==0 and len(np.load(out))==0 and np.load(str(out)+'.status.npy').tolist()==[0,0]
            denied.append(dict(skill=skill,forced_tokens=0,native_gpu_kernel_lines=run.stderr.count('gpu: kernel ')))
        # The existing signed TTL service takes the same opt-in guarded runner.
        keys=MR.Ed25519Keys.generate(range(2),signing=True);transport=MR.Local()
        services=[NT.NativeService(keys.only(i,identity=False),i,[1-i],transport,d,runner) for i in range(2)]
        for s in services:s.publish_card(keys.sign_card(s.me,s.card_body()))
        tokens=np.frombuffer(np.load(str(a.proof/'case/2')+'.exported.npy').tobytes(),'<u4')[7:].tolist()
        request=services[0].request(services[1].card,'calc',tokens,max_output=16);assert services[1].serve_once()
        reply=services[0].wait(request,timeout=2);assert reply['status']=='ok'
        schema=json.loads((a.step/'tools.json').read_text());msg=next(t for t in schema['tools'] if t['kind']=='msg')
        lay=M.Layout(msg['lo'],v0=schema['v0']);page=NT.quoted_page(reply,lay)
        tokenizer=Tokenizer.from_file(str(a.package/'tokenizer.json'))
        assert page[0]==lay.ACK and tokenizer.decode(page[1:],skip_special_tokens=False)=='7'
        result=dict(passed=True,projection_cpu_reference=checks,native_denied=denied,
            authenticated_ttl_projected_text='7',quoted_page=page,ttl_request_sha256=MR.env_hash(request),
            ttl_reply_sha256=MR.env_hash(reply),executions=runner.executions,descriptor_id=d['descriptor_id'])
        (a.proof/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k not in ('executions','projection_cpu_reference')}))
    finally:runner.close()
if __name__=='__main__':main()
