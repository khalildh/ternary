"""Assemble an assistant-only tranche from the original native-vocabulary TRAIN caches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

CHAT=(("smoltalk2_if","next-pile2c"),("ultrachat_mt","next-pile2b"),
      ("oasst2_mt","next-pile2b"),("codefb_mt","next-pile2c"))
BASE="e175606c214aa03f4fd9d4e3ef17d5645142c748799a477c3b7f1a330349276c"
SCAN=4_194_304
QUOTA=3_000_000


def digest(path, count=None):
    sha=hashlib.sha256()
    with path.open("rb") as f:
        while count is None or count:
            raw=f.read(1<<20 if count is None else min(count,1<<20))
            if not raw:
                if count:
                    raise ValueError("short input")
                break
            sha.update(raw)
            if count is not None:
                count-=len(raw)
    return sha.hexdigest()


def dump(path,value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n")
    return digest(path)


def load(path):
    return json.loads(path.read_bytes())


def source_metadata(data):
    main=data/"next-pile2c"
    metadata={}
    rows={}
    for pile in ("next-pile2b","next-pile2c"):
        directory=data/pile
        meta=load(directory/"meta.json")
        if digest(directory/"tokenizer.json")!=BASE or meta["vocab_size"]!=177147 or meta["dtype"]!="uint32":
            raise ValueError("chat source base vocabulary mismatch")
        specials=meta["special_tokens"]
        if [specials[f"<|{t}|>"] for t in ("endoftext","system","user","assistant","end")]!=list(range(5)):
            raise ValueError("chat source role framing differs")
        metadata[pile]=digest(directory/"meta.json")
        if load(directory/"work/tok/meta.json")!={"dtype":"uint32"}:
            raise ValueError("chat cache storage metadata differs")
        for label,owner in CHAT:
            if owner!=pile:
                continue
            f=directory/"work/tok"/f"train.{label}.bin"
            evidence=meta["sources"][label]
            if f.stat().st_size!=4*evidence["fresh_tokens_available"] or evidence["kind"]!="chat":
                raise ValueError("chat cache does not match source corpus inventory: "+label)
            rows[label]=dict(path=str(f),pile=pile,total_tokens=f.stat().st_size//4,
                             scan=SCAN,quota=QUOTA,original_license=evidence["license"],
                             cache_source_stamp_sha256=digest(f.with_suffix(".bin.src")))
    paths=sorted(p for p in main.glob("valid*.bin") if not p.name.endswith(".mask.bin"))
    declared=set(load(main/"meta.json")["valid_files"].values())
    if not declared.issubset({p.name for p in paths}) or not 1<=len(paths)<=64:
        raise ValueError("declared validation streams are missing")
    return metadata,rows,paths


def document_hashes(path):
    """Independent chunked validation reference; boundaries survive block splits."""
    import numpy as np
    pending=b""
    with path.open("rb") as stream:
        while raw:=stream.read(1<<20):
            a=np.frombuffer(raw,dtype="<u4")
            if a.max()>=177147:
                raise ValueError("validation token outside original vocabulary")
            lo=0
            for cell in np.flatnonzero(a==0):
                hi=4*(int(cell)+1)
                doc=pending+raw[lo:hi]
                if len(doc)>4:
                    yield hashlib.sha256(doc).hexdigest()
                pending=b""
                lo=hi
            pending+=raw[lo:]
            if len(pending)>4*4194304:
                raise ValueError("validation document bound")
    if pending:
        raise ValueError("unterminated validation document")


def audit_rows(out, sources, excluded, phrases):
    import collections
    import numpy as np
    from phase0.sft_data import chat_mask

    corpus=out/"corpus"
    tokens=np.memmap(corpus/"train.bin",mode="r",dtype="<u4")
    masks=np.memmap(corpus/"train.mask.bin",mode="r",dtype="u1")
    inputs={label:np.memmap(row["path"],mode="r",dtype="<u4",shape=(row["scan"],)) for label,row in sources.items()}
    seen=set()
    counts=collections.defaultdict(collections.Counter)
    cursor=0
    offsets=collections.Counter()
    with (corpus/"documents.jsonl").open() as stream:
        for row in map(json.loads,stream):
            label=row["source"]
            lo,hi=row["source_span"]
            a,b=row["output_span"]
            if a!=cursor or b-a!=hi-lo or not 0<=offsets[label]<=lo<hi<=sources[label]["scan"]:
                raise ValueError("chat source/output span differs")
            src=inputs[label]
            ids=src[lo:hi]
            if ids[-1]!=0 or (lo and src[lo-1]!=0) or np.count_nonzero(ids==0)!=1:
                raise ValueError("chat output is not a whole original source document")
            offsets[label]=hi
            doc=hashlib.sha256(ids.tobytes()).hexdigest()
            if doc!=row["document_sha256"] or doc in excluded or doc in seen:
                raise ValueError("chat source identity, exclusion or duplicate differs")
            seen.add(doc)
            if np.any((ids>=5)&(ids<=16)) or ids.max()>=177147:
                raise ValueError("chat output contains reserved controls")
            for phrase in phrases:
                for j in np.flatnonzero(ids==phrase[0]):
                    if np.array_equal(ids[j:j+len(phrase)],phrase):
                        raise ValueError("chat output contains a frozen heldout phrase")
            np.testing.assert_array_equal(tokens[a:b],ids)
            np.testing.assert_array_equal(masks[a:b],chat_mask(ids))
            sup=int(masks[a:b].sum())
            users,assistants=int((ids==2).sum()),int((ids==3).sum())
            if not sup or users!=assistants or (sup,users,assistants)!=(row["supervised_tokens"],row["user_turns"],row["assistant_turns"]):
                raise ValueError("chat role/target accounting differs")
            counts[label].update(tokens=b-a,supervised=sup,documents=1,user_turns=users,assistant_turns=assistants)
            cursor=b
    if cursor!=len(tokens) or cursor!=len(masks) or len(counts)!=len(sources) or cursor<10_000_000:
        raise ValueError("chat did not reach the complete 10M+ tranche")
    meta=load(corpus/"meta.json")
    for r in meta["sources"]:
        expected=counts[r["source"]]
        if any(r[k]!=expected[k] for k in ("tokens","supervised","documents")):
            raise ValueError("native/reference per-source totals differ")
        if not 2_500_000<=r["tokens"]<=QUOTA:
            raise ValueError("one named chat source is underrepresented")
    if (meta["train_tokens"],meta["documents"],meta["supervised_tokens"])!=(cursor,len(seen),sum(c["supervised"] for c in counts.values())):
        raise ValueError("native/reference global totals differ")
    return meta,dict(counts)


def materialize(a):
    import numpy as np
    from tfs.local_native_profile import RETENTION, ASSISTANT_VALIDATION, ASSISTANT_REPLAY

    roots, sources, valid=source_metadata(a.data)
    seals={"retention":RETENTION,"assistant_validation":ASSISTANT_VALIDATION,"replay":ASSISTANT_REPLAY}
    for key, expected in seals.items():
        if digest(getattr(a,key)/"manifest.json")!=expected:
            raise ValueError("frozen evaluation/source manifest differs: "+key)
    replay=load(a.replay/"manifest.json")
    retention=load(a.retention/"manifest.json")
    validation=load(a.assistant_validation/"manifest.json")
    if (replay["base_tokenizer_sha256"]!=BASE or replay["tokenizer_sha256"]!=retention["tokenizer_sha256"] or
            digest(a.replay/"excluded_hashes.txt")!=replay["excluded_hashes_sha256"] or
            digest(a.retention/"generation_prompts.json")!=retention["generation_prompt_sha256"] or
            replay["generation_prompt_sha256"]!=retention["generation_prompt_sha256"]):
        raise ValueError("frozen tokenizer, phrase or exclusion inventory differs")
    excluded=set((a.replay/"excluded_hashes.txt").read_text().splitlines())
    excluded.update(retention["retention_document_hashes"])
    excluded.update(validation["evaluation_document_hashes"])
    if len(excluded)<3823 or len(retention["retention_document_hashes"])!=117 or len(validation["evaluation_document_hashes"])!=128:
        raise ValueError("evaluation document inventory differs")
    if not all(digest(a.replay/f)==expected for f,expected in (
            ("phrases.npy",a.phrases_sha256),("lengths.npy",a.lengths_sha256))):
        raise ValueError("frozen generation token phrase tables differ")
    phrases=np.load(a.replay/"phrases.npy",allow_pickle=False)
    lengths=np.load(a.replay/"lengths.npy",allow_pickle=False)
    if phrases.shape[0]!=len(lengths):
        raise ValueError("frozen phrase dimensions differ")
    phrase_rows=[phrases[i,:int(n)] for i,n in enumerate(lengths)]

    a.out.mkdir(parents=True,exist_ok=False)
    out=a.out
    env={**os.environ,"TERN_NO_GPU":"1","TERN_DEVICE":"cpu","TERN_PATH":str(ROOT/"examples")}
    def run(argv, log):
        with log.open("w") as f:
            subprocess.run(list(map(str,argv)),cwd=ROOT,env=env,check=True,stdout=f,stderr=subprocess.STDOUT,timeout=120)
    validation_sources={}
    for file in valid:
        expected=digest(file)
        hashes=out/(file.name+".hashes")
        run([a.hashes,file,hashes],out/(file.name+".log"))
        native=hashes.read_text().splitlines()
        if native!=list(document_hashes(file)) or expected!=digest(file):
            raise ValueError("native/reference validation bytes or hash sequence differs")
        excluded.update(native)
        validation_sources[file.name]=dict(tokens=file.stat().st_size//4,sha256=expected,documents=len(native),
                                           document_hashes_sha256=digest(hashes))
    (out/"excluded_hashes.txt").write_text("\n".join(sorted(excluded))+"\n")
    for row in sources.values():
        row["scanned_prefix_sha256"]=digest(Path(row["path"]),4*row["scan"])
    (out/"plan.tsv").write_text("".join(f"{label}\t{row['path']}\t{row['scan']}\t{row['quota']}\n" for label,row in sources.items()))
    run([a.builder,out/"plan.tsv",out/"excluded_hashes.txt",a.replay/"phrases.npy",a.replay/"lengths.npy",out/"corpus"],
        out/"builder.log")
    totals,counts=audit_rows(out,sources,excluded,phrase_rows)
    for row in sources.values():
        if digest(Path(row["path"]),4*row["scan"])!=row["scanned_prefix_sha256"]:
            raise ValueError("TRAIN source changed during assembly")
    manifest=dict(version=1,kind="stage1-quality-chat-tranche-v1",evaluation_manifest_pins=seals,
                  generation_phrase_sha256=[a.phrases_sha256,a.lengths_sha256],source_metadata_sha256=roots,
                  validation_inventory=validation_sources,train_source_caches=sources,
                  framing="original shared role-marked chat/uint32-le-eot0-v1; no retokenization",
                  training_mask="assistant content and assistant closing END; no role/user/system/EOT targets",
                  base_tokenizer_sha256=BASE,tokenizer_sha256=retention["tokenizer_sha256"],
                  validation_exclusions=len(excluded),excluded_hashes_sha256=digest(out/"excluded_hashes.txt"),
                  source_counts=counts,totals=totals,plan_sha256=digest(out/"plan.tsv"),
                  source_scope="original per-source TRAIN caches, including eligible unsampled mixed-train candidates",
                  limits="exact document/phrase exclusions, not semantic paraphrase detection or fact verification",
                  output={f:digest(out/"corpus"/f) for f in ("train.bin","train.mask.bin","documents.jsonl","meta.json")},
                  executables={name:digest(path) for name,path in (("writer",a.builder),("validation",a.hashes))})
    pin=dump(out/"manifest.json",manifest)
    (out/"SEALED.sha256").write_text(pin+"\n")
    print(json.dumps(dict(seal=pin,totals=totals,source_counts=counts)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--metadata-only",action="store_true")
    for name in ("retention","assistant-validation","replay","out","hashes","builder"):
        p.add_argument("--"+name,type=lambda raw:Path(raw).resolve())
    p.add_argument("--phrases-sha256");p.add_argument("--lengths-sha256")
    a=p.parse_args();a.data=a.data.resolve()
    if a.metadata_only:
        print(json.dumps(source_metadata(a.data),indent=2,default=str))
    else:
        for name in ("retention","assistant_validation","replay","out","hashes","builder","phrases_sha256","lengths_sha256"):
            if getattr(a,name) is None:
                p.error("--"+name.replace("_","-")+" is required")
        materialize(a)
