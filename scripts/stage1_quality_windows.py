"""Assemble exact 8K training windows from already sealed Stage1 corpora."""
import argparse
import hashlib
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tfs import quality_windows as W
from scripts.stage1_quality_chat import digest,dump,load

CHAT="0b97f6ccfc774e2c3370e7dc95b78dc19f6d7861217d1819ed235063348cab17"
GENERAL="db396c7d27f15f02230c8f2a02d004016b7af6192d7e563728c59a1d9331e453"
OLD_NATIVE="50fc9d3c58cdfb36a65d34718d90931d3cdc23140e9a8126ea80d21bc79c5fff"
TOKENIZER="010108602544f60adcd8ae2fad24fa3a62d4770ca588f54b5acb3f6c50527077"
NATIVE_PROFILE=dict(
    package_binding_sha256="4e70361267162dc6ef0759f7df054c3e1d9c9488705d2d900da592a57e06e3d6",
    runtime_manifest_sha256="7bd117c132596e3921e867d4d23aed459e112ff17a8983b41d334c5208814a76",
    call_manifest_sha256="400716e3bbaf7360c24761a13f1165e3412d747c6dc32d67725204e1589501ea",
    profile_sha256="4ba50f2c770026d762997af8a71bfff759af77f8a3871f2b60e54467117be25f",
    tokenizer_sha256=TOKENIZER,
)


def rows(path):
    with path.open() as stream:
        yield from map(json.loads,stream)


def require_parent(root,name,pin):
    manifest=root/"manifest.json"
    if digest(manifest)!=pin or (root/"SEALED.sha256").read_text().strip()!=pin:
        raise ValueError("source seal differs: "+name)
    m=load(manifest)
    if m["tokenizer_sha256"]!=TOKENIZER:
        raise ValueError("source tokenizer differs")
    if name in ("chat","general"):
        d=root/"corpus"
        inventory=m["output"]
        docs=list(rows(d/"documents.jsonl"))
        if len(docs)!=m["totals" if name=="chat" else "stats"]["documents"]:
            raise ValueError("source document count differs")
        return d,m,inventory,docs
    if name=="native_fresh" and m["provenance"]["splits"]["extension_coverage"]["sha_positive_bytes"]!=256:
        raise ValueError("native extension is missing byte coverage")
    plan=load(root/"plan.json")
    semantic=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    if (semantic!=m["provenance"]["plan_sha256"] or
            any(plan[k]!=v for k,v in NATIVE_PROFILE.items())):
        raise ValueError("native source learned-capture/runtime/operator profile differs")
    n=m["splits"]["train"]["unique_documents"]
    inventory={"train.bin":m["splits"]["train"]["tokens_sha256"],
               "train.mask.bin":m["splits"]["train"]["mask_sha256"],
               "documents.jsonl":m["provenance"]["documents_sha256"]}
    d=root
    docs=[]
    stream=rows(d/"documents.jsonl")
    start=0
    for _ in range(n):
        row=next(stream)
        if row["split"]!="train":
            raise ValueError("native source included a non-TRAIN descriptor")
        count=row["verification"]["tokens"]
        row["output_span"]=[start,start+count]
        docs.append(row)
        start+=count
    stream.close()
    if start!=m["splits"]["train"]["tokens"]:
        raise ValueError("native train lineage length differs")
    return d,m,inventory,docs


def verify_bytes(root,inventory):
    if any(digest(root/k)!=v for k,v in inventory.items()):
        raise ValueError("sealed source bytes differ: "+str(root))


def stats(row):
    if "verification" in row:
        v=row["verification"]
        return dict(invocation=v["supervised_invocation_tokens"],answer=v["supervised_answer_tokens"],forced=v["forced_tokens"])
    return {}


def copy_verified_windows(source,docs,plan,out,pack_bin,framing):
    import numpy as np

    records=[W.Doc(lo,hi-lo,r["document_sha256"]) for r in docs for lo,hi in [r["output_span"]]]
    if len({x.digest for x in records})!=len(records):
        raise ValueError("TRAIN source includes duplicate document identity")
    windows=W.pack(records)
    with plan.open("w") as f:
        for i,window in enumerate(windows):
            for j in window:
                d=records[j]
                f.write(f"{i}\t{d.offset}\t{d.n}\t{d.digest}\n")
    subprocess.run([str(pack_bin),str(source/"train.bin"),str(source/"train.mask.bin"),framing,str(plan),digest(plan),str(out),str(W.N)],
                   cwd=ROOT,check=True,timeout=90,env={**os.environ,"TERN_DEVICE":"cpu","TERN_NO_GPU":"1"})
    starts=np.load(out/"train.starts.npy",allow_pickle=False)
    if starts.dtype.str!="<i8" or starts.tolist()!=list(range(0,len(windows)*(W.N+1),W.N+1)):
        raise ValueError("native packed starts differ")
    count=0; visits=0; repeated_tokens=0; seen=set()
    a=np.memmap(source/"train.bin",mode="r",dtype="<u4")
    b=np.memmap(source/"train.mask.bin",mode="r",dtype="u1")
    x=np.memmap(out/"train.bin",mode="r",dtype="<u4")
    y=np.memmap(out/"train.mask.bin",mode="r",dtype="u1")
    with (out/"window_lineage.jsonl").open("w") as f:
        for i,window in enumerate(windows):
            start=count; metadata=[]
            for j in window:
                d=records[j]
                end=d.offset+d.n
                np.testing.assert_array_equal(x[count:count+d.n],a[d.offset:end])
                np.testing.assert_array_equal(y[count:count+d.n],b[d.offset:end])
                repeat=d.digest in seen
                seen.add(d.digest)
                repeated_tokens+=d.n*repeat
                s=dict(document_sha256=d.digest,source_span=[d.offset,end],emitted_span=[count,count+d.n],
                       source=docs[j].get("source"),family=docs[j].get("family"),filler_repeat=repeat,**stats(docs[j]))
                metadata.append(s)
                count+=d.n
                visits+=1
            if count-start!=W.N+1 or (framing=="chat-v1-bos" and y[start]!=0):
                raise ValueError("native packed window truncated an original document")
            f.write(json.dumps(dict(window=i,start=start,stop=count,documents=metadata))+"\n")
    if count!=len(x) or len(x)!=len(y) or len(seen)!=len(records):
        raise ValueError("native packed source lengths differ")
    return dict(unique_source_docs=len(records),windows=len(windows),doc_visits=visits,
                repeated_filler_docs=sum(W.repeated_docs(windows).values()),repeated_filler_tokens=repeated_tokens,plan_sha256=digest(plan),
                source_frame=framing,scored_AR_targets=int(load(out/"meta.json")["scored_targets"]))


def long_starts(source,docs,plan,out,writer):
    import numpy as np
    out.mkdir()
    with plan.open("w") as f:
        for r in docs:
            a,b=r["output_span"]
            f.write(f"{a}\t{b}\t1\n")
    subprocess.run([str(writer),str(plan),digest(plan),str(out/"train.starts.npy"),str(W.N)],
                   cwd=ROOT,check=True,timeout=30,env={**os.environ,"TERN_DEVICE":"cpu","TERN_NO_GPU":"1"})
    expected=[]
    with (out/"window_lineage.jsonl").open("w") as f:
        for d in docs:
            a,b=d["output_span"]
            ss=list(range(a,b-W.N,W.N))
            if ss[-1]!=b-W.N-1:
                ss.append(b-W.N-1)
            for s in ss:
                f.write(json.dumps(dict(window=len(expected),start=s,stop=s+W.N+1,
                    documents=[dict(document_sha256=d["document_sha256"],source_span=[a,b],source=d["source"])]))+"\n")
                expected.append(s)
    array=np.load(out/"train.starts.npy",allow_pickle=False)
    if array.dtype.str!="<i8" or array.tolist()!=expected:
        raise ValueError("native long starts differ from exact within-doc grid")
    for f in ("train.bin","train.mask.bin","meta.json"):
        os.link(source/f,out/f)
    return dict(unique_source_docs=len(docs),windows=len(expected),doc_visits=len(expected),repeated_filler_docs=0,
                plan_sha256=digest(plan),source_frame="original long EOT-terminated document span",scored_AR_targets=len(expected)*W.N)


def materialize(a):
    out=a.out
    out.mkdir(parents=True,exist_ok=False)
    labels={}
    inputs=[]
    original_valid_pin=None
    for name,root,pin in (("chat",a.chat,CHAT),("general",a.general,GENERAL),
                          ("native_old",a.native_old,OLD_NATIVE),("native_fresh",a.native_fresh,a.fresh_pin)):
        source,source_meta,inventory,docs=require_parent(root,name,pin)
        if name=="chat":
            original_valid_pin=source_meta["validation_inventory"]["valid.bin"]["sha256"]
        verify_bytes(source,inventory)
        inputs.append((source,inventory))
        recipes=[(name,docs,False)] if name!="general" else [
            ("general_short",[r for r in docs if r["output_span"][1]-r["output_span"][0]<=W.N],False),
            ("general_long",[r for r in docs if r["output_span"][1]-r["output_span"][0]>W.N],True)]
        for label,subset,long in recipes:
            dest=out/label
            plan=out/(label+".tsv")
            if long:
                detail=long_starts(source,subset,plan,dest,a.long_bin)
            else:
                detail=copy_verified_windows(source,subset,plan,dest,a.pack_bin,
                        "chat-v1-bos" if name.startswith("native_") else "uint32-le-eot0-v1")
            labels[label]=dict(source_manifest_sha256=pin,**detail,
                files={f:digest(dest/f) for f in ("train.bin","train.mask.bin","meta.json","train.starts.npy","window_lineage.jsonl")})
    for source,inventory in inputs:
        verify_bytes(source,inventory)
    report=dict(version=1,kind="stage1-quality-8192-start-pools",sequence=W.N,pack_seed=W.SEED,
                tokenizer_sha256=TOKENIZER,pools=labels,native_profile=NATIVE_PROFILE,
                diagnostic_validation_tokens_sha256=original_valid_pin,
                provenance="N+1 exact original rows or same-source within-document long grid; no padding or new labels",
                executables={"pack":digest(a.pack_bin),"long":digest(a.long_bin)})
    seal=dump(out/"manifest.json",report)
    (out/"SEALED.sha256").write_text(seal+"\n")
    print(json.dumps(dict(seal=seal,pools=labels)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("chat","general","native_old","native_fresh","pack_bin","long_bin","out"):
        p.add_argument(name,type=lambda s:Path(s).resolve())
    p.add_argument("fresh_pin")
    materialize(p.parse_args())
