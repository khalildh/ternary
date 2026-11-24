"""Bounded, source-labeled general replay from the original mixed TRAIN stream."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage1_quality_chat import BASE, digest, dump, load

META="6db7d2a6621ee9aa4b213c89ae937867bb5cc4c5f79118ac57cb54ce6e268368"
CHAT="0b97f6ccfc774e2c3370e7dc95b78dc19f6d7861217d1819ed235063348cab17"
SCAN=48_000_000
QUOTAS={
    "fineweb-edu":(650_000,2,8192),"wikipedia":(450_000,2,8192),
    "math":(450_000,2,8192),"python":(450_000,2,8192),"stack-edu":(400_000,2,8192),
    "cosmopedia":(400_000,2,8192),"wiki_es":(150_000,2,8192),"wiki_de":(150_000,2,8192),
    "gutenberg":(500_000,8193,65536),"arxiv":(500_000,8193,65536),
}


def boundaries(source, scan):
    """Independent bounded chunked document-boundary oracle."""
    import numpy as np
    lo=0; ordinal=0
    with source.open("rb") as f:
        for offset in range(0,scan,262144):
            chunk=np.frombuffer(f.read(4*min(262144,scan-offset)),dtype="<u4")
            for j in np.flatnonzero(chunk==0):
                hi=offset+int(j)+1
                yield ordinal,lo,hi
                lo=hi
                ordinal+=1


def audit(corpus,source,labels_path,labels,exclusions,phrases,stats):
    import numpy as np

    rows=(json.loads(line) for line in (corpus/"documents.jsonl").open())
    tokens=np.memmap(corpus/"train.bin",mode="r",dtype="<u4")
    masks=np.memmap(corpus/"train.mask.bin",mode="r",dtype="u1")
    label_ids=np.memmap(labels_path,mode="r",dtype="<u4")
    seen=set()
    counts=defaultdict(Counter)
    row=next(rows,None); cursor=0; checked=0
    with source.open("rb") as f:
        for doc,lo,hi in boundaries(source,stats["scanned_tokens"]):
            checked=doc+1
            if row is None or row["source_document"]!=doc:
                continue
            label=labels[int(label_ids[doc])]
            if label!=row["source"] or [lo,hi]!=row["source_span"]:
                raise ValueError("replay source label/document span differs")
            budget,minimum,maximum=QUOTAS[label]
            n=hi-lo
            a,b=row["output_span"]
            if a!=cursor or b-a!=n or not minimum<=n<=maximum:
                raise ValueError("replay output offset/length differs")
            f.seek(4*lo)
            raw=f.read(4*n)
            ids=np.frombuffer(raw,dtype="<u4")
            pin=hashlib.sha256(raw).hexdigest()
            if pin!=row["document_sha256"] or pin in exclusions or pin in seen:
                raise ValueError("replay original document hash, dedup or heldout differs")
            if np.any(ids[:-1]<17) or ids.max()>=177147 or ids[-1]!=0:
                raise ValueError("replay is not original unframed base text")
            for phrase in phrases:
                for j in np.flatnonzero(ids==phrase[0]):
                    if np.array_equal(ids[j:j+len(phrase)],phrase):
                        raise ValueError("replay contains a frozen heldout phrase")
            np.testing.assert_array_equal(tokens[a:b],ids)
            np.testing.assert_array_equal(masks[a:b],1)
            counts[label].update(tokens=n,documents=1,long_tokens=n if n>8192 else 0)
            seen.add(pin)
            cursor=b
            row=next(rows,None)
    if row is not None or checked!=stats["scanned_documents"] or cursor!=len(tokens) or len(tokens)!=len(masks):
        raise ValueError("replay document or label inventory incomplete")
    if stats["train_tokens"]!=cursor or stats["supervised_tokens"]!=cursor or stats["documents"]!=len(seen):
        raise ValueError("replay native/reference mass differs")
    if len(stats["sources"])!=len(QUOTAS) or set(counts)!=set(QUOTAS):
        raise ValueError("replay missing named source")
    for r in stats["sources"]:
        label=r["source"]
        budget,_,_=QUOTAS[label]
        if any(r[k]!=counts[label][k] for k in ("tokens","documents","long_tokens")) or not budget*.9<=r["tokens"]<=budget:
            raise ValueError("replay per-source mass differs")
    return counts


def materialize(a):
    import numpy as np
    data=a.data
    if digest(data/"meta.json")!=META or digest(data/"tokenizer.json")!=BASE:
        raise ValueError("not the pinned next-pile2c base corpus")
    meta=load(data/"meta.json")
    labels=(data/"docsrc.txt").read_text().split()
    if len(labels)!=len(set(labels)) or not set(QUOTAS)<=set(labels):
        raise ValueError("next-pile2c source labels differ")
    for k in QUOTAS:
        if meta["sources"][k]["kind"]!="text":
            raise ValueError("replay source is not original broad pretraining: "+k)
    source=data/"train.bin"; label_ids=data/"train.docsrc.bin"
    if source.stat().st_size!=4*meta["train_tokens"] or label_ids.stat().st_size!=4*meta["train_docs"]:
        raise ValueError("next-pile2c mixed TRAIN counts differ")
    if digest(a.chat/"manifest.json")!=CHAT:
        raise ValueError("quality chat seal differs")
    chat=load(a.chat/"manifest.json")
    exclude=a.chat/"excluded_hashes.txt"
    if digest(exclude)!=chat["excluded_hashes_sha256"]:
        raise ValueError("validation exclusion bytes differ")
    chat_docs=a.chat/"corpus/documents.jsonl"
    if digest(chat_docs)!=chat["output"]["documents.jsonl"]:
        raise ValueError("quality chat identities differ")
    excluded=set(exclude.read_text().split())
    with chat_docs.open() as stream:
        excluded.update(json.loads(s)["document_sha256"] for s in stream)
    phrase_files=[a.replay/f for f in ("phrases.npy","lengths.npy")]
    if list(map(digest,phrase_files))!=chat["generation_phrase_sha256"]:
        raise ValueError("phrase file identities differ")
    p,l=(np.load(f,allow_pickle=False) for f in phrase_files)
    if p.shape[0]!=len(l):
        raise ValueError("phrase shape mismatch")
    phrases=[p[i,:int(n)] for i,n in enumerate(l)]

    out=a.out
    out.mkdir(parents=True,exist_ok=False)
    quota=out/"quotas.tsv"; quota.write_text("".join(f"{k}\t{b}\t{lo}\t{hi}\n" for k,(b,lo,hi) in QUOTAS.items()))
    exclusion=out/"excluded_hashes.txt"; exclusion.write_text("\n".join(sorted(excluded))+"\n")
    # At most this prefix is read; the source's remaining 8GiB is not hashed.
    prefix=digest(source,4*SCAN)
    labels_pin=digest(label_ids)
    names_pin=digest(data/"docsrc.txt")
    command=[a.builder,source,label_ids,data/"docsrc.txt",quota,exclusion,*phrase_files,out/"corpus",SCAN]
    with (out/"builder.log").open("w") as log:
        subprocess.run(list(map(str,command)),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=90,
                       env={**os.environ,"TERN_NO_GPU":"1","TERN_DEVICE":"cpu"},check=True)
    stats=load(out/"corpus/meta.json")
    per_source=audit(out/"corpus",source,label_ids,labels,excluded,phrases,stats)
    if prefix!=digest(source,4*SCAN) or labels_pin!=digest(label_ids) or names_pin!=digest(data/"docsrc.txt"):
        raise ValueError("replay source changed during assembly")
    manifest=dict(version=1,kind="stage1-quality-general-replay-v1",base_tokenizer_sha256=BASE,
                  tokenizer_sha256=chat["tokenizer_sha256"],quality_chat_sha256=CHAT,
                  evaluation_manifest_pins=chat["evaluation_manifest_pins"],source_metadata_sha256=META,
                  source_prefix_tokens=SCAN,source_prefix_sha256=prefix,docsrc_sha256=labels_pin,labels_sha256=names_pin,
                  quota_sha256=digest(quota),excluded_hashes_sha256=digest(exclusion),
                  mask="all targets including EOT; original uint32-le-eot0-v1 plain documents",
                  no_controls=True,per_source=per_source,stats=stats,builder_sha256=digest(a.builder),
                  output={f:digest(out/"corpus"/f) for f in ("train.bin","train.mask.bin","documents.jsonl","meta.json")})
    seal=dump(out/"manifest.json",manifest)
    (out/"SEALED.sha256").write_text(seal+"\n")
    print(json.dumps(dict(seal=seal,stats=stats)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","chat","replay","builder","out"):
        p.add_argument(name,type=lambda raw:Path(raw).resolve())
    materialize(p.parse_args())
