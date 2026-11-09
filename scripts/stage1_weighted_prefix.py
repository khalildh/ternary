"""Stage metadata or run the leased native weighted-prefix producer and audit."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tfs import weighted_prefix as W


def run(a):
    """Fresh assembly plus independent checks. Requires a separate CPU lease."""
    from tfs import ordinary_k0 as K0
    import shutil
    from tempfile import TemporaryDirectory

    source_index=a.parent/"index.json"
    parent=W.read(source_index)
    if K0.sha(source_index)!=W.PARENT or K0.sha(a.plan/"plan.json")!=a.plan_sha256:
        raise ValueError("weighted parent or plan pin differs")
    if (a.parent/"CONTENT.sha256").read_text().strip()!=W.PARENT:
        raise ValueError("weighted parent seal differs")
    if a.out.exists():
        raise FileExistsError(a.out)

    frozen_stage=a.parent/"stage"
    original_spec=frozen_stage/"collection.json"
    if K0.sha(original_spec)!=parent["collection_sha256"]:
        raise ValueError("original producer collection pin differs")
    original=W.read(original_spec)

    def authenticate():
        parents={}
        for key, spec in original["sources"].items():
            path=frozen_stage/spec["stage"]/"plan.json"
            if K0.sha(path)!=spec["plan_sha256"]:
                raise ValueError("original source plan pin differs")
            source_plan=W.read(path)
            if key=="skill" and Path(source_plan["source"]["manifest_path"]).resolve().parent!=a.source:
                raise ValueError("planned TRAIN native source is not the authenticated source")
            info=K0.validate_parent_source(source_plan)
            info.pop("document_annotations")
            parents[key]=info
        for row in parent["buckets"]:
            path=a.parent/row["path"]
            if K0.content_pin(path,row["class"])!=row["pin"]:
                raise ValueError("original bucket bytes differ: "+row["id"])
        return parents

    before=authenticate()
    # Re-derive every TRAIN close and weighting decision after authenticating
    # raw source and original rows. Reject a forged yet internally hash-consistent
    # private plan; no production control decisions are based on heldout data.
    a.out.mkdir(parents=True)
    out=a.out
    shutil.copytree(a.plan,out/"recipe")
    with TemporaryDirectory() as tmp:
        expected=Path(tmp)/"plan"
        if W.stage(a.parent,a.source,expected)!=a.plan_sha256:
            raise ValueError("weighted plan is not the deterministic TRAIN recipe")
        for f in expected.iterdir():
            if K0.sha(f)!=K0.sha(out/"recipe"/f.name):
                raise ValueError("weighted private plan bytes differ: "+f.name)

    plan=W.read(out/"recipe/plan.json")
    order_program=a.order.resolve()
    writer=a.writer.resolve()
    programs={x.name:K0.sha(x) for x in (order_program,writer)}
    if len(programs)!=2:
        raise ValueError("weighted producer executable identities must be distinct")
    env={**os.environ,"TERN_NO_GPU":"1","TERN_DEVICE":"cpu","TERN_PATH":str(ROOT/"examples")}
    def process(command, name, timeout):
        with (out/(name+".log")).open("w") as log:
            subprocess.run(list(map(str,command)),cwd=ROOT,env=env,check=True,timeout=timeout,
                           stdout=log,stderr=subprocess.STDOUT)
    buckets=[]
    outputs=out/"buckets"; outputs.mkdir()
    for record in plan["bucket_plans"]:
        entry=record["original"]
        p=out/entry["path"]
        new=entry.copy()
        if "plan" in record:
            part=out/"recipe"/record["plan"]
            process([writer,a.parent,part,record["plan_sha256"],p],entry["id"],30)
            new.update(S=record["derived_S"],pin=W.verify_emission(a.parent,W.read(part),p))
            new["lineage_sha256"]=K0.sha(p/"row_lineage.tsv")
        else:
            p.mkdir()
            for f in a.parent.joinpath(entry["path"]).iterdir():
                if not f.is_file() or f.is_symlink():
                    raise ValueError("unexpected original bucket member")
                os.link(f,p/f.name)
        buckets.append(new)

    # Verify actual row costs read back from emitted sidecars, then native cursor
    # replay must agree with the independent, original-source projection.
    with (out/"recipe/costs.tsv").open() as expected:
        for r in buckets:
            p=out/r["path"]
            rows=0
            flags=(line.split("\t")[3]!="-1" for line in (p/"row_lineage.tsv").read_text().splitlines()) if "lineage_sha256" in r else iter([False]*r["S"])
            for row, flag in zip(W.jsonl(p/"sft_metadata.jsonl"),flags,strict=True):
                raw=f'{r["N"]}\t{int(r["class"]=="skill_sft")}\t{r["S"]}\t{sum(row["mask"])}\t{int(flag)}\n'
                if raw!=expected.readline():
                    raise ValueError("actual bucket costs differ")
                rows+=1
            if rows!=r["S"]:
                raise ValueError("actual bucket row count differs")
        if expected.readline():
            raise ValueError("unexpected extra projected costs")

    process([order_program,out/"recipe/costs.tsv",plan["costs_sha256"],out/"native_order.json",
             *W.BUDGET.values()],"order",30)
    order=W.read(out/"native_order.json")
    if order!=W.read(out/"recipe/reference_order.json"):
        raise ValueError("native cursor order differs")
    if authenticate()!=before or any(K0.sha(x)!=programs[x.name] for x in (order_program,writer)):
        raise ValueError("parent or producer changed during assembly")
    receipt=dict(version=1,kind="weighted-native-prefix-producer-evidence",recipe=W.RECIPE,
                 trusted_admission=False,parent_index_sha256=W.PARENT,plan_sha256=a.plan_sha256,
                 producer_binaries=programs,source_inventories=before,original_buckets=parent["buckets"],
                 buckets=buckets,initial_cursors=[0]*len(buckets),
                 native_order_sha256=K0.sha(out/"native_order.json"),
                 proposal_sha256=K0.sha(out/"recipe/proposal.json"),
                 learner_inventory="separate job binding; no resume cursors reinterpreted")
    pin=W.write(out/"receipt.json",receipt)
    (out/"CONTENT.sha256").write_text(pin+"\n")
    print(pin)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="command",required=True)
    for name in ("stage","run"):
        s=subs.add_parser(name)
        for arg in ("parent","source","out"):
            s.add_argument(arg,type=lambda value:Path(value).resolve())
        if name=="run":
            s.add_argument("plan",type=lambda value:Path(value).resolve())
            s.add_argument("plan_sha256")
            s.add_argument("writer",type=Path)
            s.add_argument("order",type=Path)
    a=p.parse_args()
    if a.command=="stage":
        print(W.stage(a.parent,a.source,a.out))
    else:
        run(a)


if __name__=="__main__":
    main()
