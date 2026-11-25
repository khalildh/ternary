"""Bounded remote profile/packet graph tests; fullmodel evidence is separate."""
import os,subprocess,sys,struct
import numpy as np
import pytest
from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph

@pytest.fixture(scope='module')
def graphs(tmp_path_factory):
    out=tmp_path_factory.mktemp('call_provider')
    for name in ('profile','packet'):(out/name).mkdir()
    source=out/'export.tern'
    source.write_text('''import actor_call_provider as A
from actor_provider_context import Profile
let p=Profile {actors:2,inbox:2,calls:4,slots:2,tx:256,rx:64,max_requests:32,ticket_bytes:1024,run_bytes:4096,bindings:[]}
A.export(A.profile([10,11,12]),args()[0]+"/profile")
A.export(A.packet(p,20000),args()[0]+"/packet")
''')
    r=subprocess.run([sys.executable,'-m','tern',str(source),str(out)],cwd=ROOT,
        env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire'),'TERN_DEVICE':'cpu','TERN_NO_GPU':'1'},capture_output=True,text=True,timeout=60)
    assert r.returncode==0,r.stdout+r.stderr
    return {n:WireGraph(out/n) for n in ('profile','packet')}

@pytest.mark.parametrize('a,b,op,err',[(0,0,0,0),(31,31,2,0),(-1,1,0,124),(1,32,2,124),(1,1,1,122),(1,1,3,122)])
def test_profile_limits_before_admission(graphs,a,b,op,err):
    x=np.zeros(68,np.int64);x[:5]=[1,1,-1,0,3]
    x[5:8]=[10,1,a];x[11:14]=[11,1,b];x[17:19]=[12,2];x[62]=op
    out=graphs['profile'].step(x)
    assert out[10]==err and out[0]==(5 if err else 0)

def packet_input(a,b,op):
    x=np.zeros(42+64+27,np.int64)
    x[:9]=[1,0,0,op,1,0,1,8-len(str(a)),8-len(str(b))]
    x[9:17]=list(map(int,f'{a:08d}'));x[17:25]=list(map(int,f'{b:08d}'))
    x[25:36]=[0,1,1,op,1,1,1,1,op,0,1]
    x[37:42]=[0,4294967295,2147483648,64,2]
    x[42]=1;x[42+8]=6
    x[106:115]=[1,1,2,1,0,1,1,op,1]
    return x

@pytest.mark.parametrize('a,b,op',[(0,0,0),(1,9,0),(12,31,2),(31,31,2)])
def test_packet_exact_unsigned_bytes_and_native_tokens(graphs,a,b,op):
    x=packet_input(a,b,op);y=graphs['packet'].step(x)
    tokens=[20000,*[20006+int(d) for d in str(a)],20001+op,*[20006+int(d) for d in str(b)],20005]
    expected=struct.pack('<'+'I'*(7+len(tokens)),1,0,4294967295,2147483648,64,1,len(tokens),*tokens)
    assert y[0]==1 and y[1]==0 and bytes(y[13:13+int(y[12])].tolist())==expected
    for idx,val in [(30,0),(31,2),(25,1),(37,-1),(37,4294967296),(16,10)]:
        bad=x.copy();bad[idx]=val;denied=graphs['packet'].step(bad)
        assert denied[0]==0 and not np.any(denied[13:269])
