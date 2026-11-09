"""Small interpreter fixtures; real source materialization needs a CPU lease."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def run(name,*args):
    return subprocess.run([sys.executable,"-m","tern",str(ROOT/"examples"/name),*map(str,args)],
                          cwd=ROOT,env={**os.environ,"TERN_PATH":str(ROOT/"examples"),"TERN_NO_GPU":"1","TERN_DEVICE":"cpu"},
                          capture_output=True,text=True,timeout=20)


def test_chat_preserves_roles_and_complete_source_spans(tmp_path):
    def doc(xs):
        return np.array(xs,dtype="<u4").tobytes()
    good=[2,45,4,3,120,4,2,50,4,3,140,4,0]
    second=[2,52,4,3,166,4,0]
    validation=[2,41,4,3,121,4,0]
    prohibited=[2,42,4,3,5,72,6,4,0]
    phrase=[2,44,46,4,3,77,4,0]
    v=tmp_path/"valid.bin";v.write_bytes(doc(validation)+doc(validation))
    hashes=tmp_path/"exclusions.txt"
    result=run("quality_validation_hashes.tern",v,hashes)
    assert result.returncode==0,result.stderr
    assert hashes.read_text().splitlines()==[hashlib.sha256(doc(validation)).hexdigest()]*2
    a,b=tmp_path/"a.bin",tmp_path/"b.bin"
    a.write_bytes(b"".join(map(doc,(good,validation,prohibited,phrase))))
    b.write_bytes(b"".join(map(doc,(good,second))))
    plan=tmp_path/"plan.tsv"
    plan.write_text(f"smol\t{a}\t{a.stat().st_size//4}\t{a.stat().st_size//4}\n"
                    f"ultra\t{b}\t{b.stat().st_size//4}\t{b.stat().st_size//4}\n")
    pp=tmp_path/"p.npy"; ll=tmp_path/"l.npy"
    np.save(pp,np.array([[44,46]],np.int64)); np.save(ll,np.array([2],np.int64))
    o=tmp_path/"out"
    result=run("build_quality_chat.tern",plan,hashes,pp,ll,o)
    assert result.returncode==0,result.stderr
    assert (o/"train.bin").read_bytes()==doc(good)+doc(second)
    assert (o/"train.mask.bin").read_bytes()==bytes([0,0,0,0,1,1,0,0,0,0,1,1,0,0,0,0,0,1,1,0])
    rows=[json.loads(s) for s in (o/"documents.jsonl").read_text().splitlines()]
    assert [(r["source"],r["source_span"],r["output_span"]) for r in rows]==[
        ("smol",[0,len(good)],[0,len(good)]),("ultra",[len(good),len(good)+len(second)],[len(good),len(good)+len(second)])]
    summary=json.loads((o/"meta.json").read_text())
    assert summary["supervised_tokens"]==6
    assert [r["excluded_or_duplicate"] for r in summary["sources"]]==[1,1]
    assert summary["sources"][0]["heldout_phrase"]==summary["sources"][0]["invalid"]==1


def test_reference_validation_keeps_long_complete_document_across_chunk_boundary(tmp_path):
    from scripts.stage1_quality_chat import document_hashes
    doc=np.full(262145,17,dtype="<u4")
    doc[-1]=0
    source=tmp_path/"long.bin"
    source.write_bytes(doc.tobytes()+np.array([22,0],dtype="<u4").tobytes())
    assert list(document_hashes(source))==[
        hashlib.sha256(doc.tobytes()).hexdigest(),
        hashlib.sha256(np.array([22,0],dtype="<u4").tobytes()).hexdigest()]


def test_labeled_general_uses_docsrc_ordinals_and_all_target_mask(tmp_path):
    docs=[[30,31,0],[2,35,4,3,36,4,0],[40,41,0],[50,51,0],[30,31,0]]
    source=tmp_path/"train.bin"
    source.write_bytes(np.array(sum(docs,[]),dtype="<u4").tobytes())
    labels=tmp_path/"labels.txt";labels.write_text("wiki\nchat\ncode\n")
    ids=tmp_path/"docsrc.bin";ids.write_bytes(np.array([0,1,2,2,0],dtype="<u4").tobytes())
    quotas=tmp_path/"quotas.tsv";quotas.write_text("wiki\t3\t2\t8\ncode\t3\t2\t8\n")
    excluded=tmp_path/"exclude.txt"
    excluded.write_text(hashlib.sha256(np.array(docs[2],dtype="<u4").tobytes()).hexdigest()+"\n")
    pp=tmp_path/"p.npy"; ll=tmp_path/"l.npy"
    np.save(pp,np.array([[99]],np.int64));np.save(ll,np.array([1],np.int64))
    out=tmp_path/"out"
    result=run("build_quality_general.tern",source,ids,labels,quotas,excluded,pp,ll,out,sum(map(len,docs)))
    assert result.returncode==0,result.stderr
    assert np.fromfile(out/"train.bin",dtype="<u4").tolist()==docs[0]+docs[3]
    assert (out/"train.mask.bin").read_bytes()==bytes([1]*6)
    lineage=[json.loads(row) for row in (out/"documents.jsonl").read_text().splitlines()]
    assert [(r["source"],r["source_document"]) for r in lineage]==[("wiki",0),("code",3)]
