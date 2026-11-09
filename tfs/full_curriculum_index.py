"""Seal the actual raw and exact-window curriculum inventories for the trainer."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .curriculum_k0 import dump,sha

BANKS={
    "native":("full_skill_curriculum_v1","full_skill_k0_v1","train.jsonl"),
    "actors":("actor_ask_curriculum_v1","full_actor_k0_v2","episodes.jsonl"),
    "reason_more":("reason_more_curriculum_v1","full_reason_k0_v2","train.jsonl"),
    "browser":("web_curriculum_v2","full_browser_k0_v1","train.jsonl"),
    "chat":("quality_chat_v2","full_chat_k0_v1",None),
    "general":("quality_general_v1","full_general_k0_v1",None),
}


def read(root):
    p=root/"manifest.json"
    pin=sha(p)
    if (root/"SEALED.sha256").read_text().strip()!=pin:
        raise ValueError("curriculum input seal differs: "+root.name)
    return pin,json.loads(p.read_bytes())


def rows_pin(raw,kind,records):
    if kind=="native":
        return raw["provenance"]["train_jsonl_sha256"]
    if kind=="actors":
        return raw["episodes_sha256"]
    return raw["files"][records]


def plan(stage,out):
    out.mkdir(parents=True,exist_ok=False)
    task_ids=set()
    bucket_ids=set()
    group_counts=Counter()
    task_counts=Counter()
    phases={}
    ordinary=[]
    raw_sources={}
    costs=Counter()
    path_calls=Counter()
    record_index=out/"train_index.jsonl"
    with record_index.open("w") as index:
        for kind,(source_name,bank_name,records) in BANKS.items():
            src=stage/source_name
            bank=stage/bank_name
            raw_pin,raw=read(src)
            pin,derived=read(bank)
            if derived["source_sha256"]!=raw_pin:
                raise ValueError("projected bank differs from sealed source")
            for row in derived["buckets"]:
                if row["id"] in bucket_ids:
                    raise ValueError("duplicate trainer bucket ID")
                bucket_ids.add(row["id"])
                ordinary.append({**row,"path":str((bank/row["path"]).resolve()),"bank":kind})
            raw_sources[kind]=dict(path=str(src.resolve()),seal=raw_pin,
                                   projection_path=str(bank.resolve()),projection_seal=pin,
                                   source_documents=derived["source_documents"],
                                   unique_supervised_targets=derived["unique_supervised_targets"])
            if records:
                rows=src/records
                if sha(rows)!=rows_pin(raw,kind,records):
                    raise ValueError("raw teacher record inventory differs")
                with rows.open("rb") as f:
                    position=0
                    for line in f:
                        offset=position
                        position+=len(line)
                        row=json.loads(line)
                        if row["split"]!="train":
                            continue
                        identity=row["id"]
                        if identity in task_ids:
                            raise ValueError("teacher task identity duplicated between shards")
                        task_ids.add(identity)
                        task_counts[kind]+=1
                        family=row.get("skill",row["family"])
                        group_counts[kind+":"+family]+=1
                        cost=row.get("optimization",{}).get("cost",{})
                        if kind=="native" and cost:
                            path_calls[str(cost["tool_calls"])]+=1
                            costs["native_invocation_token_decisions"]+=cost["model_tokens"]
                        if row.get("optimization",{}).get("proof_status")=="bounded-enumeration":
                            v=row["optimization"]
                            costs["locally_optimized"]+=1
                            if v["alternatives"]:
                                costs["with_comparable_alternatives"]+=1
                                costs["removed_native_calls"]+=max(a["cost"]["tool_calls"] for a in v["alternatives"])-v["cost"]["tool_calls"]
                        index.write(json.dumps(dict(id=identity,source=kind,family=family,
                                            split="train",record_offset=offset,record_bytes=len(line)),
                                            separators=(",",":"))+"\n")
                raw_sources[kind]["train_records"]=records
                raw_sources[kind]["train_records_sha256"]=rows_pin(raw,kind,records)
            if kind=="reason_more":
                phases=dict(root=str(src.resolve()),source_sha256=raw_pin,
                            buckets=raw["zero_history_teacher_buckets"],
                            scope="prescribed first-decision K1/K2 teacher labels on true zero-history inputs")
    if task_counts!=dict(native=44000,actors=12000,reason_more=4000,browser=12000):
        raise ValueError("curriculum TRAIN scenario quotas differ")
    if any(group_counts["actors:"+k]!=4000 for k in ("actor","ask","msg")):
        raise ValueError("actor/ASK/MSG coverage differs")
    if any(group_counts["browser:"+k]!=4000 for k in ("fetch3","find","dns")):
        raise ValueError("browser/FIND/DNS coverage differs")
    if not phases or len(ordinary)+len(phases["buckets"])>256:
        raise ValueError("curriculum exceeds one mixed trainer inventory")
    result=dict(version=1,kind="full-skill-curriculum",unique_train_scenarios=len(task_ids),
                scenario_counts=dict(group_counts),scenario_sources=dict(task_counts),static_cost_summary=dict(costs),native_call_count_histogram=dict(path_calls),source_inventories=raw_sources,
                trainer=dict(ordinary_buckets=ordinary,positive_teacher=phases),
                train_index_sha256=sha(record_index),heldout_policy="original source validation/test files remain separate",
                evidence="source reference teacher tapes, exact ordinary masks and explicit offline phase labels")
    seal=dump(out/"manifest.json",result)
    (out/"SEALED.sha256").write_text(seal+"\n")
    print(json.dumps(dict(seal=seal,scenarios=len(task_ids),ordinary_buckets=len(ordinary),teacher_buckets=len(phases["buckets"]),
                          static_cost_summary=dict(costs))),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    plan(a.stage,a.output)
