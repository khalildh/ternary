"""CPU compiled prefix grammar preserves the whole allowed action set."""
import os
from pathlib import Path
import subprocess
import numpy as np
from tern.compiler import build

ROOT=Path(__file__).resolve().parents[1]


def test_compiled_prefix_masks_and_force_priority(tmp_path):
    vocabulary=179334
    controls=np.zeros(vocabulary,np.int8);controls[[0,4,177286,178609]]=1
    deny=np.zeros(vocabulary,np.int64);deny[[0,177286]]=2
    def frame(token):return [256+int(controls[token]!=0),259+token%256,259+(token//256)%256,259+token//65536,258]
    bind=frame(178609)
    queries=[([], -1,0,0),([],1,0,0),([],1,0,1),([256],-1,0,0),([256],-1,1,0),
        ([257,261,258],-1,0,0),([257,261,258,257,261],-1,0,0),
        ([257,999],-1,0,0),([258],-1,0,0)]
    queries += [(bind[:n],-1,0,0) for n in range(1,5)]
    queries += [(frame(177286)[:n],-1,0,0) for n in range(1,5)]
    queries += [(frame(vocabulary-1)[:n],1,0,0) for n in range(1,5)]
    queries += [(bind,-1,0,0),(frame(vocabulary-1),1,0,0),(frame(vocabulary-1),-1,0,0)]
    prefixes=np.full((len(queries),5),-1,np.int64)
    states=[]
    for i,(prefix,owner,binding,force) in enumerate(queries):
        prefixes[i,:len(prefix)]=prefix;states.append([len(prefix),owner,binding,force])
    for name,value in [('controls',controls),('deny',deny),('prefixes',prefixes),('states',np.array(states,np.int64))]:np.save(tmp_path/(name+'.npy'),value)
    source=ROOT/'examples/tryte_frame_grammar_probe.tern';binary=tmp_path/'probe'
    build(source.read_text(),str(binary),path=str(source))
    result=subprocess.run([str(binary),str(tmp_path)],cwd=ROOT,
        env={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu','TERN_THREADS':'1'},capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
    actual=np.load(tmp_path/'allowed.npy');expected=np.zeros_like(actual)
    native=np.arange(vocabulary);frames=np.column_stack((256+controls.astype(np.int64),259+native%256,259+(native//256)%256,259+native//65536,np.full(vocabulary,258)))
    for i,(prefix,owner,binding,force) in enumerate(queries):
        if force or len(prefix)>=5:continue
        idle=owner<0 and binding==0
        if not prefix and idle:expected[i,:256]=1
        keep=(deny==0)&((frames[:,0]==257)|(~np.full(vocabulary,idle)))
        if prefix:keep &= (frames[:,:len(prefix)]==prefix).all(1)
        expected[i,frames[keep,len(prefix)]]=1
    np.testing.assert_array_equal(actual,expected)
    # Full native vocabulary, exact type/range and nonbinary denial semantics.
    assert actual[0,256]==0 and actual[1,256]==1 and not actual[2].any()
    assert not actual[5].any() and not actual[6].any()
    assert actual[12,258]==1  # every selected prefix extension still has a legal completion
    assert not actual[16].any()  # denied calculator cannot reach a terminator
    decoded=np.load(tmp_path/'decoded.npy')
    assert decoded[6]==-1  # actual malformed generated frame fails the production decoder
    np.testing.assert_array_equal(decoded[-3:],[178609,vocabulary-1,-1])
