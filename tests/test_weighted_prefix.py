"""CPU interpreter fixtures only; no compiler, real training data, or model."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tfs.ordinary_k0 import content_pin
from tfs.weighted_prefix import Row, ceiling, exposure, placement, verify_emission, visits, weighted_pool, write


ROOT = Path(__file__).resolve().parents[1]
ENV = dict(os.environ, TERN_PATH=str(ROOT/"examples"), TERN_NO_GPU="1", TERN_DEVICE="cpu")


def invoke(name, *args):
    return subprocess.run([sys.executable,"-m","tern",str(ROOT/"examples"/name), *map(str,args)],
                          cwd=ROOT,env=ENV,capture_output=True,text=True,timeout=25)


def test_weight_and_ceiling_leave_no_original_or_unique_prefix_behind():
    assert list(placement(5,0)) == [0,1,2,3,4]
    assert list(placement(5,2)) == [-1,0,1,2,-2,3,4]
    assert ceiling([20,22,512],12,30)==20
    with pytest.raises(ValueError): ceiling([20,22,512],11,30)
    with pytest.raises(ValueError): ceiling([20,22,512],19,19)
    pool=list(weighted_pool({"vm.fact":list(range(6)),"vm.fib":list(range(100,113))}))
    assert len(pool)==180
    assert pool[:12]==[(i,r) for j in range(6) for i,r in ((j,0),(100+j,0))]
    assert {len([1 for j,_ in pool if j==i]) for i in range(100,113)}=={6,7}


def test_tern_scheduler_matches_actual_cursors_and_caps(tmp_path):
    import hashlib
    def row(id, mask, prefix=False):
        return Row(id,0,mask,"language" if not prefix else "skill",prefix=prefix)
    buckets=[(12,0,[row("a",0b1111111111110),row("b",0b111100)]),
             (6,0,[row("c",0b111110)]),
             (5,1,[row("d",0b110,True),row("e",0b11110),row("f",0b10110,True)]),
             (4,1,[row("g",0b110),row("h",0b11110)])]
    cap=dict(visits=40,raw=220,policy=95,native=18,divisor=5)
    expected=list(visits(buckets,cap))
    costs=tmp_path/"costs.tsv"
    costs.write_text("".join(f"{n}\t{skill}\t{len(rows)}\t{r.supervised}\t{int(r.prefix)}\n"
                            for n,skill,rows in buckets for r in rows))
    output=tmp_path/"order.json"
    proc=invoke("plan_weighted_prefix_order.tern",costs,hashlib.sha256(costs.read_bytes()).hexdigest(),
                output,*cap.values())
    assert proc.returncode==0,proc.stderr
    actual=json.loads(output.read_text())
    assert actual==[list(x) for x in expected]
    assert [2,0] in actual and len(set(map(tuple,actual)))<len(actual)
    raw=policy=native=0
    for i,j in actual:
        n,skill,rows=buckets[i]
        cost=rows[j].supervised
        raw+=n;policy+=cost;native+=skill*cost
        assert native*cap["divisor"]<=policy
    assert raw<=cap["raw"] and policy<=cap["policy"] and native<=cap["native"]


def seed_bucket(root,n,docs):
    id=f"skill_N{n}_whole_0"
    p=root/"buckets"/id
    p.mkdir(parents=True)
    shape=(len(docs),n)
    tokens=np.empty(shape,np.int64)
    targets=np.empty((len(docs),1,n),np.int64)
    with (p/"sft_metadata.jsonl").open("w") as f:
        for i,(name,ids,mask) in enumerate(docs):
            assert len(ids)==n+1
            tokens[i]=ids[:-1]
            targets[i,0]=[t if b else -1 for t,b in zip(ids[1:],mask,strict=True)]
            origins=["policy" if b else "tool" if k>2 else "prompt" for k,b in enumerate(mask)]
            f.write(json.dumps(dict(index=i,document_id=name,document_sha256=name*64,span=[0,n+1],
                                    origin=origins,mask=mask,successful_latent_steps=0,initial_state="zero"))+"\n")
    np.save(p/"tokens.npy",tokens)
    np.save(p/"targets.npy",targets)
    write(p/"sft_manifest.json",dict(version=1,kind="ordinary-zero-state-sft-bucket",split="train",
          **{"class":"skill_sft"},N=n,K=0,S=len(docs),D=768,V=179334,state_encoding="implicit_zero",
          renderer_sha256="a"*64,tokenizer_sha256="b"*64,package_sha256="c"*64,
          runtime_sha256="d"*64,operator_sha256="e"*64,source_sha256="f"*64,
          certified_zero_history=True,successful_latent_steps=0,latent_think_id=178363,
          decoder_profile=dict(query_levels=4,rope_int=1,trained_T0=1024,yarn_length=8192,probability_bits=15,KVQ=4)))
    return dict(id=id,**{"class":"skill_sft"},state_encoding="implicit_zero",N=n,K=0,
                S=len(docs),path=f"buckets/{id}",pin=content_pin(p,"skill_sft"))


def test_exact_native_slice_lineage_and_tamper_rejection(tmp_path):
    parent=tmp_path/"parent"
    dest=seed_bucket(parent,6,[("a",[0,2,20,4,3,88,4],[0,0,0,0,1,1]),
                               ("b",[0,2,21,4,3,89,4],[0,0,0,0,1,1])])
    source=seed_bucket(parent,9,[("c",[0,2,20,4,3,99,4,6,7,4],[0,0,0,0,1,0,0,1,1])])
    # Close at 5, include a real masked position at 6, never reveal its label.
    prefix=[[0,0,0,99,5,0],[0,0,0,99,5,1]]
    plan=dict(version=1,recipe="native-close-ceiling-N-v1",dest=dest,sources=[source],prefix=prefix)
    pp=tmp_path/"plan.json"
    p=tmp_path/"out"
    proc=invoke("build_weighted_prefix_bucket.tern",parent,pp,write(pp,plan),p)
    assert proc.returncode==0,proc.stderr
    assert verify_emission(parent,plan,p)==content_pin(p,"skill_sft")
    assert json.loads((p/"sft_manifest.json").read_text())["S"]==4
    lineage=[line.split("\t") for line in (p/"row_lineage.tsv").read_text().splitlines()]
    assert lineage==[[str(i),entry["id"],str(j),str(call),str(close),str(repeat)]
                      for i,(entry,j,call,close,repeat) in enumerate([
                          (source,0,0,5,0),(dest,0,-1,-1,-1),(source,0,0,5,1),(dest,1,-1,-1,-1)])]
    metadata=[json.loads(line) for line in (p/"sft_metadata.jsonl").read_text().splitlines()]
    assert metadata[0]["span"]==[0,7] and metadata[0]["mask"]==[0,0,0,0,1,0]
    assert metadata[0]["origin"][-1]=="tool"
    assert np.load(p/"targets.npy")[0,0].tolist()==[-1,-1,-1,-1,99,-1]
    np.testing.assert_array_equal(np.load(p/"tokens.npy")[[1,3]],np.load(parent/dest["path"]/"tokens.npy"))
    plan["prefix"]=[[0,0,0,4,5,0]]
    proc=invoke("build_weighted_prefix_bucket.tern",parent,pp,write(pp,plan),tmp_path/"bad")
    assert proc.returncode!=0 and "weighted prefix source close" in proc.stderr
    assert not (tmp_path/"bad").exists()


def test_exposure_distinguishes_duplicates_and_postclose_roles():
    calls=((5,7,7,"calc:add"),(8,10,10,"echo:echo"))
    first=Row("x",0,(1<<5)|(1<<6),"composition",calls,True,6)
    next_=Row("x",0,first.mask|(1<<8)|(1<<9)|(1<<11),"composition",calls,True,9)
    original=Row("x",0,next_.mask,"composition",calls)
    stats=exposure([(11,1,[first,next_,original])],[(0,0),(0,1),(0,2)])
    assert stats["total"]["duplicate_policy"]==7
    assert stats["total"]["extension_forced"]==6 and stats["total"]["extension_answer"]==1
