"""Compiled v2 descriptors, packet bytes and capability-scoped physical phases."""
import os
import struct
import subprocess
import sys
import numpy as np
import pytest
from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph


@pytest.fixture(scope='module')
def graphs(tmp_path_factory):
    out=tmp_path_factory.mktemp('call_provider_v2')
    for name in ('adapter','packet','phase','admission','scope'):(out/name).mkdir()
    src=out/'export.tern'
    src.write_text('''import actor_call_provider_v2 as A
import actor_call_adapter_v2 as B
import actor_call_admission_v2 as D
from actor_provider_context import Profile
let p=Profile {actors:2,inbox:2,calls:4,slots:2,tx:256,rx:64,max_requests:32,ticket_bytes:1024,run_bytes:4096,bindings:[]}
B.export(B.build([10,11,12,13],[100,101,102,103]),args()[0]+"/adapter")
A.export(A.packet(p,20000,30000),args()[0]+"/packet")
A.export(A.phase(p,142),args()[0]+"/phase")
D.export(D.admission(18),args()[0]+"/admission")
D.export(D.scope(),args()[0]+"/scope")
''')
    r=subprocess.run([sys.executable,'-m','tern',str(src),str(out)],cwd=ROOT,
        env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire'),'TERN_DEVICE':'cpu','TERN_NO_GPU':'1'},
        capture_output=True,text=True,timeout=180)
    assert r.returncode==0,r.stdout+r.stderr
    return {n:WireGraph(out/n) for n in ('adapter','packet','phase','admission','scope')}


def adapter_input(cap,values,op=0):
    x=np.zeros(83,np.int64);x[25:34]=[4,1,cap,0 if cap==5 else -1,0,1,0,-1,3]
    x[34:37]=[10,1,values[0]];x[40:43]=[11,1,values[1]]
    if cap==5:x[46:49]=[13,1,values[2]]
    else:x[46:52]=[12,2,0,0,0,100+op]
    return x


@pytest.mark.parametrize('cap,values,op,ok',[
    (1,[0,31],0,True),(1,[31,31],2,True),(1,[32,1],0,False),(1,[1,2],1,False),
    (5,[9,2,5],0,True),(5,[999,0,100],0,True),(5,[-1,1,2],0,False),(5,[0,1000,2],0,False),
])
def test_preview_bounds_before_admission(graphs,cap,values,op,ok):
    y=graphs['adapter'].step(adapter_input(cap,values,op))
    assert (y[35]==0)==ok
    if ok:assert y[25]==0 and y[30:32].tolist()==[cap,op]


def packet_input(cap,values,op=0):
    x=np.zeros(133,np.int64);x[:11]=[1,0,0,op,1,0,1,cap,*values,*([0] if cap==1 else [])]
    x[25:36]=[0,1,cap,op,1,1,1,cap,op,0,1]
    x[37:42]=[0,4294967295,2147483648,64,2]
    x[42]=1;x[50]=6;x[106:115]=[1,1,2,1,0,1,cap,op,1]
    return x


@pytest.mark.parametrize('cap,values,op,expected_bytes',[
    (1,[12,31],2,56),(5,[9,2,5],0,56),(5,[10,20,31],0,68),(5,[999,100,555],0,80),
])
def test_exact_packet_and_scope_rejection(graphs,cap,values,op,expected_bytes):
    x=packet_input(cap,values,op);y=graphs['packet'].step(x)
    lo=20000 if cap==1 else 30000;tokens=[lo]
    for i,value in enumerate(values):
        if i:tokens.append(lo+1+op if cap==1 else lo+8)
        tokens.extend(lo+(6 if cap==1 else 11)+int(d) for d in str(value))
    tokens.append(lo+(5 if cap==1 else 10))
    expected=struct.pack('<'+'I'*(7+len(tokens)),1,0,4294967295,2147483648,64,cap,len(tokens),*tokens)
    assert len(expected)==expected_bytes and y[0]==1 and y[1]==0
    assert bytes(y[13:13+int(y[12])].tolist())==expected
    assert y[10]==16*cap+op
    for index,value in [(30,0),(31,2),(25,1),(7,6),(37,-1),(37,4294967296),(8,1000),(11,1)]:
        bad=x.copy();bad[index]=value;denied=graphs['packet'].step(bad)
        assert denied[0]==0 and not np.any(denied[13:269])


def phase_input(cap,op=0):
    x=np.zeros(6+64+27+142+7,np.int64)
    x[:6]=[1,1,1,16*cap+op,20,80 if cap==5 else 56]
    x[6]=1;x[14]=6;x[70:79]=[1,1,2,1,0,1,cap,op,1]
    x[-7:]=[32,42,53,64,2,-1,0]
    return x


@pytest.mark.parametrize('cap,op',[(1,0),(1,2),(5,0)])
def test_phase_binds_live_capability_intent_and_failure_close(graphs,cap,op):
    x=phase_input(cap,op);y=graphs['phase'].step(x)
    assert y[6]==1 and y[12:14].tolist()==[cap,op]
    wrong=x.copy();wrong[76]=5 if cap==1 else 1
    assert graphs['phase'].step(wrong)[6]==0
    wrong=x.copy();wrong[3]=80 if cap==1 else 16
    assert graphs['phase'].step(wrong)[6]==0
    x[-3]=x[4];assert graphs['phase'].step(x)[6]==1
    x[-3]+=1;y=graphs['phase'].step(x)
    assert y[6]==0 and y[39]==133 and y[45]==3 and y[48:50].tolist()==[cap,op]
    x=phase_input(cap,op);x[-2]=0;y=graphs['phase'].step(x)
    assert y[6]==0 and y[45]==3 and y[48:50].tolist()==[cap,op]
    x=phase_input(cap,op);x[78]=4;y=graphs['phase'].step(x)
    assert y[6]==0 and y[0]==0 and y[45]==7


@pytest.mark.parametrize('cap,op',[(1,0),(1,2),(5,0)])
def test_numeric_admission_and_scope_keep_resolved_capability(graphs,cap,op):
    x=np.zeros(86,np.int64);x[:5]=[1,cap,op,0,3];x[53:56]=[0,1,1]
    x[56:68]=[0,0,0,0,0,cap,op,-1,0,1,0,0]
    admitted=graphs['admission'].step(x)
    assert admitted[3:5].tolist()==[cap,op] and admitted[7]==1 and admitted[10:12].tolist()==[0,1]
    scoped=np.r_[admitted,[1,1,1,0],1];result=graphs['scope'].step(scoped)
    assert result[:5].tolist()==[0,1,cap,op,1] and result[5]==1 and result[11]==0
    x[68+cap]=1;denied=graphs['admission'].step(x)
    assert denied[7]==0 and denied[10]==122


def test_numeric_profile_does_not_advertise_filesystem(graphs):
    x=np.zeros(86,np.int64);x[0]=1;x[54:56]=1
    y=graphs['admission'].step(x)
    assert y[7]==0 and y[10]==120 and y[11]==0
