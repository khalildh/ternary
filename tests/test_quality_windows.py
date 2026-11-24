"""Focused interpreted Tern fixtures, independent source-byte and RNG checks."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from scripts.stage1_quality_continuation import exact_diffusion_targets
from tfs.quality_windows import Doc, pack, replay

ROOT=Path(__file__).resolve().parents[1]


def run(name,*args):
    return subprocess.run([sys.executable,"-m","tern",str(ROOT/"examples"/name),*map(str,args)],
                          cwd=ROOT,env={**os.environ,"TERN_PATH":str(ROOT/"examples"),"TERN_NO_GPU":"1","TERN_DEVICE":"cpu"},
                          capture_output=True,text=True,timeout=15)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_native_pack_preserves_real_context_and_the_last_answer_label(tmp_path):
    docs=[[0,2,18,4,3,20,4],[0,2,21,4,3,22,23,4]]
    mask=[[0,0,0,0,0,1,1],[0,0,0,0,0,1,0,1]]
    data=tmp_path/"train.bin"; m=tmp_path/"train.mask.bin"; plan=tmp_path/"plan.tsv"
    data.write_bytes(np.asarray(docs[0]+docs[1],dtype="<u4").tobytes())
    m.write_bytes(bytes(mask[0]+mask[1]))
    desc=[]
    at=0
    for d in docs:
        canonical=np.asarray(d[1:]+[0],dtype="<u4").tobytes()
        desc.append(Doc(at,len(d),hashlib.sha256(canonical).hexdigest()))
        at+=len(d)
    packed=pack(desc,n=14)
    assert len(packed)==1 and sorted(packed[0])==[0,1]
    plan.write_text("".join(f"0\t{desc[j].offset}\t{desc[j].n}\t{desc[j].digest}\n" for j in packed[0]))
    out=tmp_path/"out"
    result=run("build_quality_windows.tern",data,m,"chat-v1-bos",plan,digest(plan),out,14)
    assert result.returncode==0,result.stderr
    assert np.load(out/"train.starts.npy",allow_pickle=False).tolist()==[0]
    assert np.fromfile(out/"train.bin",dtype="<u4").tolist()==sum([docs[j] for j in packed[0]],[])
    assert list((out/"train.mask.bin").read_bytes())==sum([mask[j] for j in packed[0]],[])
    assert json.loads((out/"meta.json").read_bytes())["scored_targets"]==4


def test_long_grid_never_crosses_a_document_and_routed_rng(tmp_path):
    plan=tmp_path/"spans.tsv"; plan.write_text("5\t30\t1\n31\t45\t1\n")
    out=tmp_path/"starts.npy"
    result=run("build_quality_replay_starts.tern",plan,digest(plan),out,8)
    assert result.returncode==0,result.stderr
    assert np.load(out,allow_pickle=False).tolist()==[5,13,21,31,36]
    rows=list(replay([3,1],[[5,9],[30]],seed=7,steps=10,mixed=2,mixed_sources=[0]))
    assert [r[1] for r in rows]==[0,0,1,0,0,0,0,0,1,0]
    assert [r[3] for r in rows[:6]]==[5,9,30,9,9,5]
    assert all(not row[4] for row in rows if row[1]==1)
    assert exact_diffusion_targets(np.zeros(4096,np.uint8),7,2)==0
    m=np.zeros(4096,np.uint8);m[::16]=1
    assert exact_diffusion_targets(m,7,2)==256


def test_native_route_receipt_checks_source_start_mode_and_scored_count(tmp_path):
    import pytest
    from scripts.stage1_quality_route_audit import compare
    p=tmp_path/"log"
    p.write_text("step 1 something\nroute 1 [0] [0] ar 8\nroute 2 [1] [8193] diffusion 6\n")
    tape=[[1,0,0,0,0,8],[2,1,1,8193,1,6]]
    assert compare(p,tape,2)==2
    p.write_text(p.read_text().replace("diffusion 6","diffusion 7"))
    with pytest.raises(ValueError,match="disagrees"):
        compare(p,tape,2)
