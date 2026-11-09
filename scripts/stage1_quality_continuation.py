"""Prepare and audit a new RAW896 routed continuation; never execute training."""
import argparse
from collections import Counter,defaultdict
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.stage1_quality_chat import digest,dump,load
from scripts.stage1_quality_windows import TOKENIZER,NATIVE_PROFILE
from tfs import quality_windows as W

SOURCES={"chat":(65,"mixed"),"general_short":(10,"mixed"),"general_long":(15,"mixed"),
         "native_old":(5,"ar"),"native_fresh":(5,"ar")}
RAW896="ebe6bde427dd2c21a4f654b6e54451028efe4284d203d7b32f66748b238b2c7e"
TOTAL=16_777_216
FIRST=8_388_608
D_LEN=4096
D_BLOCK=16
MIXED=4


def exact_diffusion_targets(mask,seed,step):
    """Independent count from the same documented integer mask draw semantics."""
    import numpy as np
    from tern.tensor import rand32
    n=mask.reshape(D_LEN//D_BLOCK,D_BLOCK).sum(axis=1,dtype=np.int64)
    draws=rand32([len(n)],seed+3*4294967296,step).a
    return int(np.where(n,1+((draws*n)>>32),0).sum())


def exposure(windows,seed=W.SEED):
    import numpy as np

    starts=[]; masks=[]; lineages=[]
    for name in SOURCES:
        path=windows/name
        starts.append(np.load(path/"train.starts.npy",allow_pickle=False).tolist())
        masks.append(np.memmap(path/"train.mask.bin",mode="r",dtype="u1"))
        with (path/"window_lineage.jsonl").open() as f:
            lineages.append([json.loads(line) for line in f])
        if [r["start"] for r in lineages[-1]]!=starts[-1]:
            raise ValueError("starts and whole source witness differ")
    caps=[mass*65536 for mass,_ in SOURCES.values()]
    mixed_sources={i for i,(_,obj) in enumerate(SOURCES.values()) if obj=="mixed"}
    totals=defaultdict(Counter); families=defaultdict(Counter); unique=defaultdict(set)
    unique_windows=defaultdict(set); tape=[]; checkpoints={}
    for step,i,j,s,diffusion in W.replay(caps,starts,seed=seed,steps=TOTAL//W.N,mixed=MIXED,mixed_sources=mixed_sources):
        name=list(SOURCES)[i]; r=lineages[i][j]; t=totals[name]
        if r["stop"]!=s+W.N+1 or r["stop"]>len(masks[i]):
            raise ValueError("scheduled source window out of bounds")
        t.update(processed=W.N,visits=1)
        unique_windows[name].add(j)
        if diffusion:
            if name.startswith("native_"):
                raise ValueError("native call selected for diffusion")
            m=masks[i][s:s+D_LEN]
            eligible=int(m.sum())
            scored=exact_diffusion_targets(m,seed,step)
            t.update(diffusion_visits=1,diffusion_clean_input=D_LEN,diffusion_eligible=eligible,diffusion_scored=scored)
        else:
            scored=int(masks[i][s+1:s+W.N+1].sum())
            t.update(ar_visits=1,ar_scored=scored)
            if name.startswith("native_"):
                native_invocation=sum(doc["invocation"] for doc in r["documents"])
                native_answer=sum(doc["answer"] for doc in r["documents"])
                native_forced=sum(doc["forced"] for doc in r["documents"])
                if native_invocation+native_answer!=scored:
                    raise ValueError("native scheduled full trajectory mask differs")
                t.update(native_invocation=native_invocation,native_answer=native_answer,native_forced=native_forced)
        for doc in r["documents"]:
            t["filler_document_visits"]+=int(doc.get("filler_repeat",False))
            unique[name].add(doc["document_sha256"])
            if name.startswith("native_"):
                families[name+":"+doc["family"]].update(invocation=doc["invocation"],answer=doc["answer"],
                                                       forced=doc["forced"],document_visits=1)
        t["source_document_visits"]+=len(r["documents"])
        tape.append([step,i,j,s,int(diffusion),scored])
        if step in (FIRST//W.N,TOTAL//W.N):
            checkpoints[str(step*W.N)]=dict(sources={k:dict(v,unique_documents=len(unique[k]),unique_windows=len(unique_windows[k]))
                                                        for k,v in totals.items()},native_families={k:dict(v) for k,v in families.items()})
    return checkpoints,tape


def prepare(a):
    import numpy as np
    from tfs.local_native_profile import RETENTION, ASSISTANT_VALIDATION

    inputs=a.windows
    if (inputs/"SEALED.sha256").read_text().strip()!=a.windows_pin or digest(inputs/"manifest.json")!=a.windows_pin:
        raise ValueError("prepared starts inventory changed")
    data=load(inputs/"manifest.json")
    if (data["sequence"]!=W.N or set(data["pools"])!=set(SOURCES) or
        data["tokenizer_sha256"]!=TOKENIZER or data["native_profile"]!=NATIVE_PROFILE):
        raise ValueError("continuation exact source profile differs")
    for k,v in data["pools"].items():
        if any(digest(inputs/k/p)!=h for p,h in v["files"].items()):
            raise ValueError("packed source byte inventory differs")
    prior=load(a.raw896_receipt)
    if prior["inventory_sha256"]!=RAW896 or prior["regular_files"]!=443 or not prior["all_member_bytes_authenticated"]:
        raise ValueError("parent RAW896 reference receipt differs")
    if a.checkpoint.name!="step_00896" or a.checkpoint.parent.name!="stage1-local-native-20261108-v3":
        raise ValueError("continuation requires the measured RAW896 checkpoint")
    if digest(a.valid)!=data["diagnostic_validation_tokens_sha256"]:
        raise ValueError("in-trainer validation bytes differ from the original excluded source")
    if not all((a.checkpoint/f).is_file() for f in ("E.tst.npy","E.tacc.npy","E.tr2hi.npy","E.tr2lo.npy","E.ct.npy","E.tset.txt")):
        raise ValueError("parent optimizer state incomplete")
    source_settings=dict(r.split("=") for r in (a.checkpoint/"E.tset.txt").read_text().splitlines())
    if digest(a.checkpoint.parent/"tokenizer.json")!=TOKENIZER:
        raise ValueError("RAW896 tokenizer identity differs")
    cfg=np.load(a.checkpoint.parent/"cfg.npy",allow_pickle=False)
    if tuple(cfg[:3])!=(179334,768,12):
        raise ValueError("unexpected RAW896 model dimensions")
    current_opt={"E_trit_state":np.load(a.checkpoint/"E.tst.npy",allow_pickle=False).tolist(),
                 "E_SRM_state":np.load(a.checkpoint/"E.ct.npy",allow_pickle=False).tolist(),
                 "E_settings":source_settings}
    if a.output.exists() or a.run.exists():
        raise FileExistsError("fresh continuation or run paths required")
    a.output.mkdir(parents=True)
    td=a.output/"trainer_data";td.mkdir()
    for name, path in (("tokenizer.json",a.checkpoint.parent/"tokenizer.json"),
                       ("valid.bin",a.valid),("valid.mask.bin",a.valid.with_suffix(".mask.bin")),
                       ("train.bin",inputs/"general_short/train.bin"),("train.mask.bin",inputs/"general_short/train.mask.bin")):
        if not path.is_file():
            raise ValueError("trainer validation/metadata source missing")
        os.link(path,td/name)
    (td/"meta.json").write_text('{"dtype":"uint32","V":179334}\n')
    data_mass,tape=exposure(inputs,seed=W.SEED)
    tape_pin=dump(a.output/"route_reference.json",tape)
    if not a.trainer.is_file():
        raise ValueError("exact routed trainer binary is required before sealing continuation")
    trainer_pin=digest(a.trainer)
    train_options=[
        "from="+str(a.checkpoint),"from_opt=1","head=two","qlevels=4","batch=1","seq=8192",
        "rope=yarn","yarn=8192","yarn_base=1024","attn=recompute","layer_recompute=1","attn_chunk=128",
        "mixed=4","dlen=4096","dblock=16","mask_id=8",
        "etrit=1","egamma=0.0005","etau=0.05","efrac=5","elr=0",
        "sched=wsd","lr=268435","warmup_tokens=0","decay_tokens=520110080",
        "tokens="+str(TOTAL),"stop="+str(FIRST//W.N),"ckpt_every=256","eval_tokens=32768","seed="+str(W.SEED),
        "data="+str(td),"sources="+",".join(f"{inputs/name}:{share}" for name,(share,_) in SOURCES.items()),
        "source_objectives="+",".join(obj for _,obj in SOURCES.values()),"source_starts=1",
    ]
    resume_options=[("stop="+str(TOTAL//W.N) if v.startswith("stop=") else v)
                    for v in train_options if not v.startswith(("from=","from_opt="))]
    manifest=dict(version=1,kind="stage1-quality-raw896-continuation",training_started=False,
        checkpoint=str(a.checkpoint),previous_source_inventory_sha256=RAW896,
        reference_inventory_receipt_sha256=digest(a.raw896_receipt),launch_environment={"TERN_DEVICE":"gpu"},
        parent_inventory_requirement="reverify all RAW896 members immediately before actual training; prepared plan is not an authentication or authorization",
        inherited_optimizer=current_opt,window_pools_sha256=a.windows_pin,tokenizer_sha256=TOKENIZER,
        native_runtime_profile=NATIVE_PROFILE,
        source_order=list(SOURCES),source_weights={k:v[0] for k,v in SOURCES.items()},
        objective_route={k:v[1] for k,v in SOURCES.items()},initial_data_rng=W.SEED+1,
        score_accounting=data_mass,route_reference_sha256=tape_pin,
        trainer_binary_sha256=trainer_pin,
        command=[str(a.trainer),"train",str(a.run),*train_options],
        resume_command=[str(a.trainer),"train",str(a.run),*resume_options],
        initial_processed_tokens=FIRST,total_schedule_processed_tokens=TOTAL,
        continuation="resume same job/state/route identity after frozen 8M gate; no source RNG reset",
        lr_checkpoints=dict(first=34635,step_1024=30744,step_2048=26845,lr_min_q16=6554,
                            embedding_eta_gamma_q16=[[169,4],[150,3],[131,3]]),
        promotion_gates=dict(retention_v3=RETENTION,assistant_validation_v1=ASSISTANT_VALIDATION,
            fixed_full_valid_native="existing 100 cases; exact free-generation answers and complete workflows; no TEST selection",
            long_context="pinned original 8K mix/books likelihood and passkey/MQAR recall, with original mask and same decoder framing"),
        diagnostic_validation_files={p.name:digest(p) for p in td.iterdir()})
    seal=dump(a.output/"manifest.json",manifest)
    (a.output/"SEALED.sha256").write_text(seal+"\n")
    print(json.dumps(dict(seal=seal,mass=data_mass,command=manifest["command"])),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("windows","checkpoint","raw896_receipt","valid","trainer","run","output"):
        p.add_argument(k,type=lambda s:Path(s).resolve())
    p.add_argument("windows_pin")
    prepare(p.parse_args())
