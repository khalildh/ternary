"""Offline graph import and compiled sampler gates; no model/GPU allocation."""
import os
import subprocess
import sys
import numpy as np
from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph
from tfs.native import write_artifact

def run(source,path,*args):
    p=path/'export.tern';p.write_text(source)
    result=subprocess.run([sys.executable,'-m','tern',str(p),*map(str,args)],cwd=ROOT,
        env={**os.environ,'TERN_PATH':str(ROOT/'examples/wire'),'TERN_NO_GPU':'1','TERN_DEVICE':'cpu'},
        capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr

def test_generic_native_import_preserves_explicit_input_order_and_undefined_zero_wires(tmp_path):
    artifact=tmp_path/'base.npy'
    write_artifact(artifact,wires=8,constants=[(0,1),(7,0)],
        operations=[(1,4,[(1,1),(2,-1)],[(0,1)]),(2,6,[(4,1)],[(3,1)])],
        inputs=[3,2,1],outputs=[6,5,7,1],capacity=1)
    out=tmp_path/'wire';out.mkdir()
    run('import native_graph as N\nimport actor_control as C\nlet a=args()\n'+
        'let n=N.load(a[0])\nC.export_graph(n.c,n.inputs,n.outputs,[],a[1])\n',tmp_path,artifact,out)
    graph=WireGraph(out)
    for gate,b,a in [(3,4,9),(0,5,12),(-2,8,1),(2,10,-3)]:
        assert graph.step([gate,b,a]).tolist()==[(a-b)*max(gate,0),0,0,a]

def test_composition_zero_flags_are_bit_exact_and_retired_openers_are_denied(tmp_path):
    artifact=tmp_path/'base.npy'
    # Explicit input order is token,force; internal wire order is force,token.
    outputs=[2,3]+[1]*16+[0]*3+[1]
    write_artifact(artifact,wires=4,constants=[(0,1),(1,0)],operations=[],
                   inputs=[3,2],outputs=outputs,capacity=1)
    out=tmp_path/'wire';out.mkdir()
    run('import skill_retired_composition as R\nR.export(R.build(args()[0],3,[0,1,2],[(0,4),(1,5),(2,6)]),args()[1])\n',
        tmp_path,artifact,out)
    graph=WireGraph(out)
    for token,force in [(7,1),(0,0),(15,1)]:
        expected=np.array([force,token]+[0]*16+[1]*3+[0],np.int64)
        np.testing.assert_array_equal(graph.step([token,force,0,0,0]),expected)
    fs=graph.step([7,1,1,0,0])
    assert fs[:2].tolist()==[0,0] and fs[2+4]==1 and fs[2+5]==0
    assert fs[18:].tolist()==[0,1,1,-1]
    other=graph.step([7,1,0,1,0])
    assert other[:2].tolist()==[1,7] and other[2+4]==0 and other[2+5]==1
    assert other[18:].tolist()==[1,0,1,0]
