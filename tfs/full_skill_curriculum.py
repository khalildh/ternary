"""Large source-isolated skill fuzzer adapter for the local-native-v3 corpus.

The PR289 graph family split, coverage tags and independent DAG evaluation
remain in use. Additional local operations are checked by the same complete
source-isolated trace oracle as the native corpus. This offline exporter emits
real policy IDs and masks. It does not claim per-record circuit capture.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from ternary.tokens import Tokenizer
from . import data, task_fuzz as F, vm
from .native_cases import Call, Case, Factory
from .native_corpus import legacy_exclusions, leaf_arguments
from .native_quality_recipes import vm_case
from .native_trace import Description
from .session2 import layouts
from .skill_data_contract import document_sha256

QUOTAS = dict.fromkeys(("calc","sort","spell","big","vm","fs","json","sha","echo","dictionary","composition"),4000)
PARENT_PINS = (
    "50fc9d3c58cdfb36a65d34718d90931d3cdc23140e9a8126ea80d21bc79c5fff",
    "38c6a25c0ea432115a013fd178c70bd66de124101fec35e7fac38757784d24f0",
)
PACKAGE = "4e70361267162dc6ef0759f7df054c3e1d9c9488705d2d900da592a57e06e3d6"
THINK = 178363


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def parent_exclusions(parents):
    documents, arguments, leaves = set(), set(), set()
    for root, pin in zip(parents, PARENT_PINS, strict=True):
        if sha(root/"manifest.json") != pin:
            raise ValueError("prior native corpus seal differs")
        source = read(root/"manifest.json")
        path = root/"documents.jsonl"
        if sha(path) != source["provenance"]["documents_sha256"]:
            raise ValueError("prior native corpus lineage differs")
        with path.open() as rows:
            for line in rows:
                r = json.loads(line)
                p = r["provenance"]
                documents.add(r["document_sha256"])
                arguments.add(p["argument_sha256"])
                leaves.update(p["leaf_argument_sha256s"])
    return documents, arguments, leaves


def dataset_context(package, catalog):
    if (package/"BOUND.sha256").read_text().strip() != PACKAGE:
        raise ValueError("native preparation pin differs")
    metadata = read(package/"tools.json")
    binding = metadata["native_runtime"]
    bundle = package/binding["bundle_dir"]
    if sha(bundle/"manifest.json") != binding["bundle_manifest_sha256"]:
        raise ValueError("native runtime source pin differs")
    d = Description(layouts(metadata), read(catalog), available=np.load(bundle/"available.npy"),
                    blocked_ranges=np.load(bundle/"blocked_ranges.npy"), fs_profile=bundle/"canonical_fs")
    tokenizer_path = package/"tokenizer.json"
    if sha(tokenizer_path) != binding["tokenizer_sha256"]:
        raise ValueError("native tokenizer pin differs")
    f = Factory(d, Tokenizer(tokenizer_path))
    f.d_profile_spans = np.load(d.fs_profile/"codec/token_piece_offsets.npy", mmap_mode="r")
    f.d_profile_bytes = np.load(d.fs_profile/"codec/token_piece_bytes.npy", mmap_mode="r")
    entries = f.d.ts.get("dictionary").lay.entries
    body_hashes = sorted({hashlib.sha256(np.asarray(body, dtype="<u4").tobytes()).hexdigest() for _,body in entries})
    train_bodies = set(body_hashes[:70])
    f.train_dictionary = [(list(key), list(body)) for key,body in entries
                          if hashlib.sha256(np.asarray(body,dtype="<u4").tobytes()).hexdigest() in train_bodies]
    f.dictionary_keys = {tuple(key) for key,_ in entries}
    return f,binding


def choice(rng, xs):
    return xs[int(rng.integers(len(xs)))]


def machine_expression(f, rng):
    # 2 registers, arbitrary bounded constants, all intermediate values <=999999.
    a,b,c = map(int, rng.integers(1,100,3))
    op1 = choice(rng, ("add","sub","mul","mod"))
    op2 = choice(rng, ("add","sub","mul"))
    fn = dict(add=lambda x,y:x+y, sub=lambda x,y:x-y, mul=lambda x,y:x*y, mod=lambda x,y:x%y)
    value = fn[op2](fn[op1](a,b),c)
    if abs(value) > vm.VMAX:
        return None
    program = [*vm.two("a",a),*vm.two("b",b),(op1,"a","b"),*vm.two("b",c),(op2,"a","b")]
    lay = f.d.ts.get("vm").lay
    actual, trace = vm.run(lay, program, max_steps=200)
    if actual != value:
        raise ValueError("VM expression oracle mismatch")
    return Case(f"vm.expression.{op1}.{op2}",
                f"Use a traced VM to compute {op2}({op1}({a}, {b}), {c}).",
                f"The result is {value}.", [Call("vm",lay.program(program),"tokens",trace)],
                dict(a=a,b=b,c=c,op1=op1,op2=op2))


def references(value):
    if isinstance(value, dict):
        return {value["ref"]}
    if isinstance(value, list):
        return set().union(*(references(x) for x in value))
    return set()


def ancestors(task):
    needed={task["result"]}
    for node in reversed(task["nodes"]):
        if node["id"] in needed:
            needed.update(references(node["args"]))
    return [node for node in task["nodes"] if node["id"] in needed]


def reuse_nodes(nodes, result):
    mapping={}; prior={}; out=[]
    def rewrite(x):
        if isinstance(x,dict):
            return F.ref(mapping.get(x["ref"],x["ref"]))
        if isinstance(x,list):
            return [rewrite(y) for y in x]
        return x
    for node in nodes:
        args=rewrite(node["args"])
        key=F.fingerprint([node["skill"],node["op"],args])
        if key in prior:
            mapping[node["id"]]=prior[key]
        else:
            prior[key]=node["id"]
            out.append({**node,"args":args})
    return out,mapping.get(result,result)


def path_cost(nodes,calls):
    depth={}
    for node in nodes:
        depth[node["id"]]=1+max((depth[k] for k in references(node["args"])),default=0)
    echo=len(calls)-len(nodes)
    return dict(model_tokens=sum(len(c.tokens) for c in calls),tool_calls=len(calls),
                dependency_critical_path=max(depth.values(),default=0)+echo)


def graph_case(f,task,echo):
    expected=F.evaluate(task)[task["result"]]
    required={n["skill"] for n in ancestors(task)}
    if echo:
        required.add("echo")
    dce=ancestors(task)
    reused,result=reuse_nodes(dce,task["result"])
    variants=[("full",task["nodes"],task["result"]),("prune_unused",dce,task["result"]),
              ("reuse_identical",reused,result)]
    choices=[]; seen=set()
    for name,nodes,result in variants:
        semantic=F.fingerprint([nodes,result])
        if semantic in seen:
            continue
        seen.add(semantic)
        rewritten={**task,"nodes":nodes,"result":result}
        evaluated=F.evaluate(rewritten)
        if evaluated[result]!=expected or not (required-{"echo"}).issubset({n["skill"] for n in nodes}):
            continue
        calls=[]
        for node in nodes:
            args=F.resolve(node["args"],evaluated)
            c=f.calc(node["op"],*args) if node["skill"]=="calc" else f.sort(node["op"],*args)
            calls.extend(c.calls)
        if echo:
            final=next(n for n in nodes if n["id"]==result)
            # Echo can only read the most recent calculator result.
            if nodes[-1]["id"]!=result or final["skill"]!="calc":
                continue
            calls.append(f.calc(final["op"],*F.resolve(final["args"],evaluated),echo=True).calls[-1])
        if len(calls)>4:
            continue
        cost=path_cost(nodes,calls)
        choices.append((tuple(cost.values()),name,nodes,calls,cost))
    if not choices:
        return None
    _,name,nodes,calls,cost=min(choices,key=lambda row:row[0])
    text="; ".join(f"{n['id']} = {n['skill']}.{n['op']}({F.canonical(n['args'])})" for n in task["nodes"])
    question="Evaluate this task graph, reusing results where possible: "+text+f". Return {task['result']}."
    if echo:
        question += " Copy the final arithmetic result once."
    case=Case("fuzzer."+task["pattern"],question,f"The result is {expected}.",calls,dict(task=task,echo=echo))
    case.optimization=dict(chosen=name,cost=cost,valid_candidates=len(choices),
        scope="exact minimum among full/pruned/identical-reuse DAG variants with same result and required capabilities",
        proof_status="bounded-enumeration",required_capabilities=sorted(required),
        alternatives=[dict(strategy=key,cost=value) for _,key,_,_,value in choices if key!=name])
    return case


def graph_candidate(f,rng):
    task = F.candidate(rng)
    if task["pattern"] in ("single","division_error"):
        return None
    for node in task["nodes"]:
        if node["skill"]=="calc":
            node["args"]=[int(rng.integers(1,120)) if type(x) is int else x for x in node["args"]]
        elif node["args"] and isinstance(node["args"][0],list):
            node["args"][0]=[int(rng.integers(0,1000)) for _ in node["args"][0]]
    if F.split_of(task)!= "train":
        return None
    # Inject repeated sibling work into a fraction of real fork-join tasks so
    # the teacher can reuse that result without removing a required operation.
    if task["pattern"]=="fork_join" and int(rng.integers(4))==0:
        first,second=task["nodes"][:2]
        second.update(op=first["op"],args=first["args"].copy())
    # Recheck the family after changing an operation in the proposed task.
    if F.split_of(task)!="train":
        return None
    echo=len(task["nodes"])>=3 and task["nodes"][-1]["skill"]=="calc"
    try:
        return graph_case(f,task,echo)
    except (ValueError,TypeError):
        return None


def candidate(f,rng,kind,i):
    a,b,c=map(int,rng.integers(1,100000,3))
    if kind in ("calc","echo"):
        op=("add","sub","mul","div")[i%4]
        if op=="div":
            a,b=(a%7000)*(b%7000+1),b%7000+1
            if i%20==3:
                a+=1
        return f.calc(op,a,b,echo=kind=="echo")
    if kind=="sort":
        op=("sort","desc","uniq","rev","min","max","kth","count")[i%8]
        xs=rng.integers(0,1000,int(rng.integers(2,33))).tolist()
        if i%3==0:
            xs[-1]=xs[0]
        arg=int(rng.integers(1,len(xs)+1)) if op=="kth" else xs[i%len(xs)] if op=="count" else None
        return f.sort(op,xs,arg)
    if kind=="spell":
        op=("spell","rev","len","count","at")[i%5]
        word="".join(chr(97+int(j)) for j in rng.integers(0,26,int(rng.integers(3,9))))
        arg=choice(rng,word) if op=="count" and i%2 else chr(97+(a%26)) if op=="count" else 1+(b%len(word)) if op=="at" else None
        return f.spell(op,word,arg)
    if kind=="big":
        op=("add","sub","mul","cmp","div")[i%5]
        aa=a if op=="mul" else a*100000+c
        return f.big(op,aa,b if i%29 else 0)
    if kind=="vm":
        if i%9==0:
            return f.machine("gcd",(a%99+1,b%99+1))
        if i%9==1:
            return vm_case(f,choice(rng,("min","max","mod","product")),(a%99+1,b%99+1))
        return machine_expression(f,rng)
    if kind=="fs":
        return f.filesystem(f"note/{a}-{b}-é",f"value {c}, item {a+b}: <|fs_end|>",
                            ("read","list","missing","delete_list","delete_only","delete")[i%6])
    if kind=="json":
        return f.json("array",[choice(rng,(True,False,None)) for _ in range(4+(i//2)%8)]) if i%2==0 else f.json("object",f"field_{a}_{b}")
    if kind=="sha":
        return f.sha(rng.integers(0,256,1+i%55,dtype=np.uint8).tobytes())
    if kind=="dictionary":
        key=f.enc(f"qz{a:05x}")
        if len(key)>8 or tuple(key) in f.dictionary_keys:
            return None
        missing=f.dictionary(key)
        if i%3:
            return missing
        found=f.dictionary(*choice(rng,f.train_dictionary))
        return Case("dictionary.compare_known_and_missing",
                    found.question+" Also check whether the dictionary has the exact key "+repr(f.tokenizer.decode(key))+".",
                    found.answer+" The second key is absent.",[*found.calls,*missing.calls],
                    dict(known=found.arguments["key"],missing=key),found.entity_ids)
    if kind=="composition":
        return graph_candidate(f,rng)
    raise ValueError("unknown skill fuzzer profile")


def graph_info(case):
    if "task" in case.arguments:
        t=case.arguments["task"]
        return F.family(t),F.coverage(t,"direct")
    # Native profile splits variable operands by their canonical tuples, with
    # sealed dictionary entities and original fuzzer families separately held out.
    shape=[c.kind for c in case.calls]
    family=F.fingerprint([case.family,shape])
    return family,[f"operation:{case.family}",f"length:{len(shape)}",*[f"capability:{k}" for k in sorted(set(shape))]]


def build(package,catalog,parents,legacy,exclusions,out,*,seed=20261114,limit=None):
    f,binding=dataset_context(package,catalog)
    prior_docs,prior_args,prior_leaves=parent_exclusions(parents)
    old=legacy_exclusions(legacy,f)
    old_families=set(old["families"])
    old_leaves=set(old["leaves"])
    forbidden=set(exclusions.read_text().splitlines())|prior_docs
    forbidden_questions=set(old["questions"])
    rng=np.random.default_rng(seed)
    seen_tasks=set();seen_docs=set();used_leaves=set()
    coverage=Counter();stats={};rejections=Counter();offset=0
    out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    with (out/"train.bin").open("wb") as tokens, (out/"train.mask.bin").open("wb") as mask_file, (out/"train.jsonl").open("w") as rows:
        for kind,goal in QUOTAS.items():
            if limit is not None:
                goal=min(goal,limit)
            accepted=0; counts=Counter()
            for i in range(goal*24):
                case=candidate(f,rng,kind,i)
                if case is None:
                    rejections["ineligible_candidate"]+=1
                    continue
                family,tags=graph_info(case)
                if family in old_families or case.question in forbidden_questions:
                    rejections["sealed_fuzzer_holdout"]+=1
                    continue
                args=F.fingerprint(dict(family=case.family,arguments=case.arguments))
                if args in seen_tasks or args in prior_args:
                    rejections["duplicate_arguments"]+=1
                    continue
                leaves=leaf_arguments(case,f)
                if any(leaf in old_leaves for leaf in leaves):
                    rejections["sealed_fuzzer_leaf"]+=1
                    continue
                fresh=[leaf for leaf,call in zip(leaves,case.calls,strict=True)
                       if call.kind not in ("echo",) and
                       not (case.entity_ids and call.kind=="dictionary" and call.expected[-1]==f.d.ts.get("dictionary").lay.DONE)]
                if not fresh or any(leaf in prior_leaves or leaf in used_leaves for leaf in fresh):
                    rejections["duplicate_or_heldout_leaf"]+=1
                    continue
                trace=case.trace(f.d,f.tokenizer)
                ids,mask=trace.ids,trace.mask
                result=trace.finish()
                doc=document_sha256(ids,"chat-v1-bos")
                if THINK in ids or doc in forbidden or doc in seen_docs:
                    rejections["heldout_or_duplicate_document"]+=1
                    continue
                seen_tasks.add(args);seen_docs.add(doc);used_leaves.update(fresh)
                np.asarray(ids,dtype="<u4").tofile(tokens)
                np.asarray(mask,dtype="u1").tofile(mask_file)
                row=dict(id=args,split="train",family=case.family,fuzzer_family=family,prompt=case.question,
                         expected=case.answer,task=case.arguments,coverage=tags,document_sha256=doc,
                         span=[offset,offset+len(ids)],calls=result["calls"],entity_ids=list(case.entity_ids),
                         leaf_sha256=leaves,reference="native-source-isolated-trace",phase="K0",
                         optimization=getattr(case,"optimization",dict(chosen="direct-reference",valid_candidates=1,
                             proof_status="single-prescribed-path",scope="exact emitted reference route",
                             cost=dict(model_tokens=sum(len(c.tokens) for c in case.calls),
                                       tool_calls=len(case.calls),dependency_critical_path=len(case.calls)))),
                         counts={k:result[k] for k in ("tokens","supervised_tokens","supervised_invocation_tokens",
                                                       "supervised_answer_tokens","forced_tokens")})
                rows.write(F.canonical(row)+"\n")
                offset+=len(ids);counts.update(row["counts"]);coverage.update(tags)
                accepted+=1
                if accepted%1000==0 or accepted==goal:
                    tokens.flush();mask_file.flush();rows.flush()
                    print(json.dumps(dict(group=kind,accepted=accepted,total_docs=len(seen_tasks),tokens=offset,
                                          elapsed=round(time.monotonic()-started,2))),flush=True)
                if accepted==goal:
                    break
            if accepted!=goal:
                raise ValueError(f"fuzzer could only produce {accepted}/{goal} unique {kind} tasks")
            stats[kind]=dict(documents=accepted,**counts)
    data.write_meta(out,dict(dtype="uint32",V=f.d.V,framing="chat-v1-bos",token_files=["train.bin"]))
    manifest=data.validate_dataset(out,f.d.V,padding=np.load(package/"padding.npy"),splits=("train",),provenance=dict(
        kind="expanded-pr289-native-fuzzer-curriculum",seed=seed,package_binding_sha256=PACKAGE,
        runtime_manifest_sha256=binding["bundle_manifest_sha256"],tokenizer_sha256=binding["tokenizer_sha256"],
        sources=dict(prior_manifests=PARENT_PINS,legacy=old["files"],whole_document_exclusions=sha(exclusions)),
        stats=stats,coverage=dict(coverage),rejections=dict(rejections),train_jsonl_sha256=sha(out/"train.jsonl"),
        profile="ordinary K0 reference-verified token tapes with original policy/forced masks",
        evidence="PR289 task family/split and semantic oracle plus local source-isolated token replay",
        producer_sha256=sha(__file__)))
    (out/"SEALED.sha256").write_text(sha(out/"manifest.json")+"\n")
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("package","catalog","old","fresh","legacy","exclusions","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--limit",type=int)
    p.add_argument("--seed",type=int,default=20261114)
    a=p.parse_args()
    m=build(a.package,a.catalog,(a.old,a.fresh),a.legacy,a.exclusions,a.out,seed=a.seed,limit=a.limit)
    print(json.dumps(m["splits"],sort_keys=True),flush=True)


if __name__=="__main__":
    main()
