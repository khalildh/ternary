"""Replay captured Metal inputs through independent sparse integer graphs."""
import json,re,struct
from pathlib import Path
import numpy as np
from tfs.actor_artifact import WireGraph
from tfs.native_capability import file_hash

def audit(root):
    root=Path(root);case=root/'case';wire=root/'wire'
    for name,pin in json.loads((root/'provider_pins.json').read_text()).items():
        assert file_hash(root/'provider'/name)==pin
    checks=[]
    def check(name,condition):
        assert condition,name
        checks.append(name)
    ingress=WireGraph(wire/'ingress')
    captures=list(case.glob('capture*.npy'))
    for f in captures:
        x=np.load(f);got=ingress.step(x)
        check('model-source ingress '+f.stem,got[0] in (1,2,3))
        for label,index,value in [('wrong owner',20,1),('wrong epoch',21,2),('token not ready',8,0),('duplicate position',22,int(x[7]))]:
            bad=x.copy();bad[index]=value
            check(label+' '+f.stem,ingress.step(bad)[0]==0)
    packet=WireGraph(wire/'packet');phase=WireGraph(wire/'phase')
    for j in range(2):
        x=np.load(case/f'call{j}.packet_input.npy');y=packet.step(x)
        check('packet Metal parity '+str(j),np.array_equal(y,np.load(case/f'call{j}.packet.npy')))
        raw=bytes(y[13:13+int(y[12])].tolist());words=struct.unpack('<'+'I'*(len(raw)//4),raw)
        check('packet actual export '+str(j),raw==np.load(case/f'{2*j}.exported.npy').tobytes())
        lo=int(np.load(case/'params.npy')[7]);expected=([lo,lo+7,lo+8,lo+3,lo+9,lo+7,lo+5] if j==0 else [lo,lo+7,lo+1,lo+15,lo+5])
        check('native operand tokens '+str(j),list(words[7:])==expected)
        for label,index,value in [('permission denied',30,0),('wrong grant ticket',31,999),('nonce overflow',37,4294967296),('negative nonce',37,-1),('wrong scope',25,1)]:
            bad=x.copy();bad[index]=value;denied=packet.step(bad)
            check(label+' packet '+str(j),denied[0]==0 and np.count_nonzero(denied[13:269])==0)
    ins=sorted(case.glob('phase_input*.npy'))
    ready=None
    for f in ins:
        x=np.load(f);y=phase.step(x)
        check('phase Metal parity '+f.stem,np.array_equal(y,np.load(case/f.name.replace('input','output'))))
        if y[6]==1:ready=x
    assert ready is not None
    tick=len(ready)-3;ack=len(ready)-2
    x=ready.copy();x[tick]=x[4]
    check('inclusive deadline remains eligible',phase.step(x)[6]==1)
    x[tick]+=1;y=phase.step(x)
    check('expired deadline closes without issuing',y[6]==0 and y[39]==133 and y[45]==3)
    x=ready.copy();x[ack]=0;y=phase.step(x)
    check('refused handoff closes without issuing',y[6]==0 and y[39]==133 and y[45]==3)
    # Mark the exact active logical slot cancelled: no producer export/close retry.
    x=ready.copy();ledger=6+64
    for j in range(4):
        at=ledger+3+6*j
        if x[at]==x[2]:x[at+5]=4
    y=phase.step(x)
    check('cancelled ticket cannot emit',y[6]==0 and y[0]==0 and y[45]==7)
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from tfs import signed_bytes as F
    from tfs.native_numeric_service import PROFILE
    frames=json.loads((root/'authenticated_frames.json').read_text())
    peer=Ed25519PublicKey.from_public_bytes(bytes.fromhex(frames['peer_public_key']))
    service=Ed25519PublicKey.from_public_bytes(bytes.fromhex(frames['service_public_key']))
    for j,pair in enumerate(frames['frames']):
        for key,sender,receiver in [('request_hex',peer,service),('reply_hex',service,peer)]:
            frame=bytes.fromhex(pair[key])
            body=F.decode(frame,profile=PROFILE,sender_public_key=sender,recipient_public_key=receiver,max_body_bytes=256)
            check('signed frame '+str(j)+' '+key,bool(body))
            tampered=bytearray(frame);tampered[-1]^=1
            rejected=False
            try:F.decode(bytes(tampered),profile=PROFILE,sender_public_key=sender,recipient_public_key=receiver,max_body_bytes=256)
            except ValueError:rejected=True
            check('tampered frame rejected '+str(j)+' '+key,rejected)
    stderr=(root/'model.stderr.log').read_text()
    metal=dict(readiness=[l for l in stderr.splitlines() if l.startswith('tern: metal ready on ')],
               kernel_dispatches=len(re.findall(r'^gpu: kernel ',stderr,re.M)),fallback='gpu: no Metal device' in stderr)
    check('fullmodel Metal evidence',bool(metal['readiness']) and metal['kernel_dispatches']>0 and not metal['fallback'])
    result=dict(passed=True,checks=len(checks),positive_model_token_captures=len(captures),phase_captures=len(ins),metal=metal,
                checks_detail=checks,scope='supplied-token runtime replay and captured-state fault checks; no learned routing')
    (root/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    return {k:v for k,v in result.items() if k!='checks_detail'}
if __name__=='__main__':
    import sys
    print(json.dumps(audit(sys.argv[1])))
