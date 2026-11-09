"""Contiguous optional sort arguments and exact request/reply bounds in weights."""
import os
import struct
import subprocess
import sys
import numpy as np
import pytest
from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph
from tfs.lifecycle_measure import workload_plan


@pytest.fixture(scope='module')
def graphs(tmp_path_factory):
    out=tmp_path_factory.mktemp('call_provider_v3')
    for name in ('adapter','packet'):(out/name).mkdir()
    src=out/'export.tern'
    src.write_text('''import actor_call_provider_v3 as A
import actor_call_adapter_v3 as B
from actor_provider_context import Profile
let p=Profile {actors:2,inbox:2,calls:8,slots:2,tx:256,rx:64,max_requests:32,ticket_bytes:1024,run_bytes:4096,bindings:[]}
B.export(B.build([10,11,12,13,14,15],[100,101,102,103]),args()[0]+"/adapter")
A.export(A.packet(p,20000,30000),args()[0]+"/packet")
''')
    r=subprocess.run([sys.executable,'-m','tern',str(src),str(out)],cwd=ROOT,
        env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire'),'TERN_DEVICE':'cpu','TERN_NO_GPU':'1'},capture_output=True,text=True,timeout=180)
    assert r.returncode==0,r.stdout+r.stderr
    return {n:WireGraph(out/n) for n in ('adapter','packet')}


def adapter_input(values,keys=None):
    x=np.zeros(83,np.int64);x[25:34]=[4,1,5,0,0,1,0,-1,len(values)]
    for i,(key,value) in enumerate(zip(keys or [10,11,13,14,15],values)):
        x[34+6*i:37+6*i]=[key,1,value]
    return x


def packet_input(values,cap=5,op=0):
    x=np.zeros(157,np.int64);x[:14]=[1,0,0,op,1,0,1,cap,*values,*([0]*(5-len(values))),len(values)]
    x[25:36]=[0,1,cap,op,1,1,1,cap,op,0,1];x[37:42]=[0,4294967295,2147483648,64,2]
    x[42]=1;x[50]=6;x[106:115]=[1,1,2,1,0,1,cap,op,1]
    return x


@pytest.mark.parametrize('values',[r['values'] for r in workload_plan()['cases']]+[[999,999,999],[99,9,9,9,9],[999,99,9,9]])
def test_full_frozen_shape_coverage_and_exact_boundaries(graphs,values):
    preview=graphs['adapter'].step(adapter_input(values));assert preview[25]==0 and preview[35]==0
    x=packet_input(values);y=graphs['packet'].step(x);assert y[0]==1 and y[1]==0
    tokens=[30000]
    for i,value in enumerate(values):
        if i:tokens.append(30008)
        tokens.extend(30011+int(d) for d in str(value))
    tokens.append(30010)
    expected=struct.pack('<'+'I'*(7+len(tokens)),1,0,4294967295,2147483648,64,5,len(tokens),*tokens)
    assert bytes(y[13:13+int(y[12])].tolist())==expected and len(expected)<=80
    assert len(','.join(map(str,values)))<=11


@pytest.mark.parametrize('values,keys',[
    ([1],[10]),([1,2,3],[10,11,14]),([1,2,3,4],[10,11,13,15]),
    ([1000,1],[10,11]),([-1,1],[10,11]),([999,999,999,0],None),([999,99,9,9,9],None),
])
def test_arity_gaps_ranges_and_reply_overflow_are_rejected(graphs,values,keys):
    y=graphs['adapter'].step(adapter_input(values,keys));assert y[25]==5 and y[35]!=0
    if keys is None:
        p=graphs['packet'].step(packet_input(values));assert p[0]==0 and not np.any(p[13:269])


@pytest.mark.parametrize('values,op',[([0,31],0),([12,31],2),([31,31],2)])
def test_calculator_packet_compatibility(graphs,values,op):
    y=graphs['packet'].step(packet_input(values,1,op));assert y[0]==1
    tokens=[20000,*[20006+int(d) for d in str(values[0])],20001+op,*[20006+int(d) for d in str(values[1])],20005]
    expected=struct.pack('<'+'I'*(7+len(tokens)),1,0,4294967295,2147483648,64,1,len(tokens),*tokens)
    assert bytes(y[13:13+int(y[12])].tolist())==expected


def test_unused_state_and_wrong_count_cannot_be_hidden(graphs):
    for index,value in [(10,3),(13,1),(13,6),(14,1),(27,1),(30,0),(31,2)]:
        x=packet_input([1,2]);x[index]=value;y=graphs['packet'].step(x)
        assert y[0]==0 and not np.any(y[13:269])
