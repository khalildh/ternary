"""Offline projection of sealed source tapes to the existing mixed-v4 K0 ABI."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .ordinary_k0 import content_pin
from .skill_data_contract import document_sha256

CAP=524288


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def dump(path,obj):
    path.write_text(json.dumps(obj,sort_keys=True,separators=(",",":"))+"\n")
    return sha(path)


def windows(length):
    """All next-token positions appear, including the end-aligned tail."""
    targets=length-1
    if targets<1:
        return []
    n=min(512,1<<(targets.bit_length()-1))
    starts=list(range(0,targets-n+1,n))
    if starts[-1]!=targets-n:
        starts.append(targets-n)
    return [(n,s) for s in starts]


def read_source(root, kind, source_pin):
    manifest=root/"manifest.json"
    pin=sha(manifest)
    expected=source_pin if source_pin is not None else (root/"SEALED.sha256").read_text().strip()
    if expected!=pin:
        raise ValueError("source corpus seal differs")
    data=json.loads(manifest.read_bytes())
    if kind in ("reason","browser"):
        p=root
        records=p/"train.jsonl"
        inventory={name:data["files"][name] for name in ("train.bin","train.mask.bin","train.jsonl")}
    elif kind in ("skill","actor"):
        p=root
        records=p/("contexts.jsonl" if kind=="actor" else "train.jsonl")
        inventory={"train.bin":data["splits"]["train"]["tokens_sha256"],
                   "train.mask.bin":data["splits"]["train"]["mask_sha256"]}
        if kind=="skill":
            inventory[records.name]=data["provenance"]["train_jsonl_sha256"]
        else:
            inventory[records.name]=data["contexts_sha256"]
    else:
        p=root/"corpus"
        records=p/"documents.jsonl"
        inventory=data["output"]
    for name,expected in inventory.items():
        if sha(p/name)!=expected:
            raise ValueError("source member differs: "+name)
    return p,pin,records


def source_group(kind, row):
    family=row.get("family","")
    if kind=="skill":
        return "echo" if family.endswith("->echo") else family.split(".",1)[0]
    if kind in ("actor","browser"):
        label=row.get("capability",family.split(".",1)[0])
        if kind=="actor":
            label="ask" if family.startswith(("ask","self_ask")) else "msg" if family.startswith("msg") else "actor"
        return label.replace("-","_")
    return kind


def masked_targets(tokens, mask):
    """Encode an unsigned token tape in the signed K0 target ABI."""
    return np.where(mask, np.asarray(tokens, dtype=np.int64), -1)


def prepare(root,kind,template,out,source_pin=None):
    """Emit exact mixed-v4 ordinary arrays and role metadata.

    Input must be a sealed CPU-reference source or the sealed chat/broad tape.
    Actor K1/K2 are produced by separate capture code, not fabricated here.
    """
    p,pin,records=read_source(root,kind,source_pin)
    reference=json.loads(template.read_bytes())
    think=reference["latent_think_id"]
    v=reference["V"]
    ids=np.memmap(p/"train.bin",mode="r",dtype="<u4")
    masks=np.memmap(p/"train.mask.bin",mode="r",dtype="u1")
    if len(ids)!=len(masks):
        raise ValueError("source token/mask count differs")
    out.mkdir(parents=True,exist_ok=False)
    groups=defaultdict(list)
    descriptions=[]
    seen=set(); record_ids=set(); offset=0
    unique_targets=0; first_target_dropped=0; phase_owned=0
    tool_source=kind in ("skill","actor","browser","reason")
    framing="chat-v1-bos" if tool_source else "uint32-le-eot0-v1"
    with records.open() as f:
        for line in f:
            r=json.loads(line)
            if kind=="actor" and r.get("split")!="train":
                continue
            if r.get("split","train")!="train":
                raise ValueError("K0 stage received a nontrain record")
            lo,hi=r["token_span" if kind=="reason" else "span" if tool_source else "output_span"]
            if not 0<=lo==offset<hi<=len(ids):
                raise ValueError("source document spans are not a complete partition")
            offset=hi
            d=ids[lo:hi]; mask=masks[lo:hi]
            h=document_sha256(d,framing)
            if kind=="actor":
                source_hash=hashlib.sha256(d.astype("<i8").tobytes()).hexdigest()
            else:
                source_hash=h
            # Browser v1 authenticates the complete tape and descriptor stream
            # together; its descriptor has an episode ID instead of a doc hash.
            expected=h if kind=="browser" else r["document_id" if kind=="reason" else "document_sha256"]
            if source_hash!=expected or h in seen or d.max()>=v or (d==think).any() or (mask>1).any():
                raise ValueError("source identity, duplicated document, vocabulary or mask")
            record_id=r.get("id",h)
            if record_id in record_ids:
                raise ValueError("duplicate source record identity")
            record_ids.add(record_id)
            seen.add(h)
            # Origin is derived from source framing and verified mask. A
            # zero-loss interval after a call is tool output, never policy.
            first_target_dropped+=int(mask[0])
            skip=-1
            if kind=="reason":
                first=r["teacher_schedule"][0]
                if first["prescribed_k"]>0:
                    skip=first["prefix_length"]
                    if not 0<skip<len(d) or not mask[skip] or int(d[skip])!=first["final_token_id"]:
                        raise ValueError("positive teacher opener does not match its ordinary tape")
                    phase_owned+=1
                first_model=min((x["span"][0] for x in r.get("calls",())),default=len(d))
            elif kind=="browser":
                first_model=next((i for i,bit in enumerate(mask) if bit),len(d))
            else:
                first_model=min((x.get("start",len(d)) for x in r.get("calls",())),default=len(d))
            unique_targets+=int(mask[1:].sum())-int(skip>=0)
            desc_index=len(descriptions)
            descriptions.append((h,lo,hi,first_model,r.get("id",h),skip))
            source=source_group(kind,r)
            for n,start in windows(hi-lo):
                window_mask=mask[start+1:start+n+1]
                phase_in_window=start<skip<=start+n
                if int(window_mask.sum())>int(phase_in_window):
                    groups[source,n].append((desc_index,start))
    if offset!=len(ids):
        raise ValueError("source lineage does not cover complete token tape")
    buckets=[]
    emitted_targets=0
    for (source,n),group in sorted(groups.items()):
        # The frozen ABI bounds text sidecars as well as numeric arrays.
        chunk=min(CAP//n, ((8<<20)-1)//(12*n+600))
        for off in range(0,len(group),chunk):
            rows=group[off:off+chunk]
            name=f"{kind}_{source}_N{n:03d}_{off//chunk:03d}"
            bucket=out/name
            bucket.mkdir()
            x=np.empty((len(rows),n),np.int64)
            y=np.full((len(rows),1,n),-1,np.int64)
            with (bucket/"sft_metadata.jsonl").open("w") as f:
                for j,(i,start) in enumerate(rows):
                    h,lo,hi,first_model,doc_id,skip=descriptions[i]
                    k=lo+start
                    x[j]=ids[k:k+n]
                    targets=ids[k+1:k+n+1]
                    mask=masks[k+1:k+n+1]
                    if start<skip<=start+n:
                        mask=mask.copy()
                        mask[skip-start-1]=0
                    y[j,0]=masked_targets(targets,mask)
                    emitted_targets+=int(mask.sum())
                    role=["policy" if m else "runtime" if kind=="actor" or start+t+1==skip else "tool" if start+t+1>=first_model else "prompt"
                          for t,m in enumerate(mask)]
                    rec=dict(index=j,document_id=doc_id,document_sha256=h,span=[start,start+n+1],
                             origin=role,mask=mask.tolist(),successful_latent_steps=0,initial_state="zero")
                    f.write(json.dumps(rec,separators=(",",":"))+"\n")
            np.save(bucket/"tokens.npy",x)
            np.save(bucket/"targets.npy",y)
            cls="skill_sft" if tool_source else "language_sft"
            dump(bucket/"sft_manifest.json",{**reference,"class":cls,"N":n,"S":len(rows),"source_sha256":pin})
            bucket_pin=content_pin(bucket,cls)
            (bucket/"bucket.pin").write_text(bucket_pin+"\n")
            buckets.append(dict(id=name,path=name,N=n,K=0,S=len(rows),state_encoding="implicit_zero",
                                pin=bucket_pin,source=source,**{"class":cls}))
    result=dict(version=1,kind="sealed-source-k0-windows",source_sha256=pin,source=str(root.resolve()),
                source_documents=len(seen),unique_supervised_targets=unique_targets,
                first_unpredictable_source_targets=first_target_dropped,positive_phase_owned_openers=phase_owned,emitted_target_visits=emitted_targets,
                buckets=buckets,source_framing=framing,zero_history=True,producer_scope="offline reference source projection")
    seal=dump(out/"manifest.json",result)
    (out/"SEALED.sha256").write_text(seal+"\n")
    print(json.dumps(dict(seal=seal,source_documents=len(seen),buckets=len(buckets),
                          unique_supervised_targets=unique_targets,emitted_target_visits=emitted_targets)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("kind",choices=["skill","actor","browser","chat","general","reason"])
    p.add_argument("template",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--source-pin")
    a=p.parse_args()
    prepare(a.source,a.kind,a.template,a.output,a.source_pin)
