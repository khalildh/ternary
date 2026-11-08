"""Verified PR289 calc/sort policy data at the real full-toolset vocabulary.

Offline only. The original calc/sort-only verifier guard remains unchanged.
This integration certifies active exported graphs and separately checks the full
source-isolated oracle, passive activation boundary and every grammar mask.
It does not claim compiled execution of passive components or GPU certification.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
from tokenizers import Tokenizer

from . import data as D, task_fuzz as F, tools as TL, jsonmask as JM
from .flow import readers
from .native_dataset import describe
from .sft import template


class CompositionVerifier:
    """Execute the actual sparse trit composition artifact on token batches."""
    def __init__(self,path,V,tools):
        from .native import export_composition
        self.path=Path(path)
        self.a=np.load(self.path)
        a=self.a
        if a[0] not in (1,2) or a[3] or a[5] or a[6] or a[19]!=V+2+len(tools):
            raise ValueError("composition artifact shape/features differ")
        self.inputs=a[a[16]:a[16]+a[17]].astype(np.intp)
        out=a[a[18]:a[18]+a[19]].astype(np.intp)
        self.outputs=np.r_[out[:2],out[V+2:]]
        self.constants=a[a[12]:a[12]+2*a[13]].reshape(-1,2)
        ops=a[a[10]:a[10]+6*a[4]].reshape(-1,6)
        self.layers=[]
        for d in range(1,int(a[2])+1):
            batch=ops[ops[:,0]==d]
            left,gate=[],[]
            for i,row in enumerate(batch):
                for dest,ptr,n in ((left,row[2],row[3]),(gate,row[4],row[5])):
                    dest.extend((i,int(w),int(c)) for w,c in a[ptr:ptr+2*n].reshape(-1,2))
            if any(len(terms) and not np.isin(terms[:,2],[-1,0,1]).all() for terms in (np.array(left,np.int64).reshape(-1,3),np.array(gate,np.int64).reshape(-1,3))):
                raise ValueError("composition coefficient is not a trit")
            self.layers.append((batch[:,1].astype(np.intp),np.array(left,np.int64).reshape(-1,3),
                                np.array(gate,np.int64).reshape(-1,3)))
        # Force/ID/routing outputs must be independent of mask and notfire inputs.
        # Those passive masks are checked separately by their complete references.
        dependent=set(int(w) for w in self.outputs)
        for out,left,gate in reversed(self.layers):
            for i,w in enumerate(out):
                if int(w) in dependent:
                    dependent.update(int(wi) for _,wi,_ in left[left[:,0]==i])
                    dependent.update(int(wi) for _,wi,_ in gate[gate[:,0]==i])
        ignored=set();offset=0
        for t in tools:
            nb=(V-1).bit_length()
            n=nb+2+(t.classes().shape[1]+1 if TL.mode(t)=="mask" else 0)
            ignored.update(int(w) for w in self.inputs[offset+nb+1:offset+n])
            offset+=n
        if offset!=len(self.inputs) or dependent & ignored:
            raise ValueError("force/routing outputs depend on unchecked mask fields")
        self.sha256=hashlib.sha256(self.path.read_bytes()).hexdigest()

    def run(self,inputs):
        a=self.a
        if len(inputs)!=len(self.inputs):raise AssertionError("composition input count differs")
        x=np.zeros((int(a[1]),inputs.shape[1]),np.int64)
        x[self.inputs]=inputs
        for w,c in self.constants:x[w]=c
        for out,left,gate in self.layers:
            l=np.zeros((len(out),inputs.shape[1]),np.int64);g=np.zeros_like(l)
            for terms,target in ((left,l),(gate,g)):
                if len(terms):np.add.at(target,terms[:,0],terms[:,2,None]*x[terms[:,1]])
            x[out]=l*np.maximum(g,0)
        return x[self.outputs]


class FullToolsetVerifier(F.CompiledVerifier):
    def __init__(self, ts, step, composition=None, vectorized=True):
        if composition is None:
            raise ValueError("full-toolset verification requires the compiled composition artifact")
        self.full = ts
        self.allowed_controls = {i for t in ts.tools if t.kind in ("calc", "sort")
                                 for i in range(t.lo, t.lo+t.S)}
        active = TL.Toolset(ts.v0, [t for t in ts.tools if t.kind in ("calc", "sort")],
                            V=ts.V, padding=ts.padding)
        super().__init__(active, None, step=step)
        for tool in self.ts.tools:
            self.identity[tool.kind]["__materialized_feature_weights_sha256__"] = hashlib.sha256(tool.net.ftable.tobytes()).hexdigest()
        self.metadata_hash = F.fingerprint(ts.meta())
        self.vectorized = vectorized
        self.composition = CompositionVerifier(composition,ts.V,ts.tools) if composition else None

    def verify(self, writer):
        if writer.ts.meta() != self.full.meta():
            raise AssertionError("full-toolset oracle metadata differs")
        guard = F.WitnessWriter(self.full)
        masks = [(t, JM.Spec(t.lay) if t.kind == "json" else t.mask_spec())
                 for t in self.full.tools if TL.mode(t) == "mask"]
        previous = {t.kind: None for t,_ in masks}
        history={t.kind:[] for t in self.ts.tools}
        expected_owners=[]
        for pos,(token,trained) in enumerate(zip(writer.ids,writer.mask)):
            if not 0 <= token < self.full.V:
                raise AssertionError("token outside full checkpoint vocabulary")
            if token >= self.full.v0 and token not in self.allowed_controls:
                raise AssertionError(f"passive component control token at {pos}")
            owner = guard.owner if guard.nxt is not None else None
            for t in self.ts.tools:
                if owner is None or readers(owner,t.kind):history[t.kind].append(pos)
            if trained and owner is not None:
                raise AssertionError("forced token marked as supervised model action")
            if trained:
                if self.full.M[token] != 0:
                    raise AssertionError(f"reserved token supervised at {pos}")
                for t,_ in masks:
                    allowed = previous[t.kind]
                    if allowed is not None and not set(np.flatnonzero(self.full.Mk[t.kind][token])) <= allowed:
                        raise AssertionError(f"full-toolset mask {t.kind} rejects model token at {pos}")
            guard.feed(token, bool(trained))
            if guard.nxt is not None and guard.owner not in ("calc","sort"):
                raise AssertionError(f"passive component {guard.owner} forced a token")
            expected_owners.append(guard.owner if guard.nxt is not None else None)
            for t,spec in masks:
                value = spec.feed(token) if owner is None or readers(owner,t.kind) else None
                if isinstance(value, tuple):
                    denied,_ = value
                    value = set(range(self.full.Mk[t.kind].shape[1])) - denied
                previous[t.kind] = value
        if guard.ids != writer.ids or guard.mask != writer.mask or guard.expected != writer.expected:
            raise AssertionError("full composite oracle witness differs")
        if not self.vectorized:
            result = super().verify(writer)
        else:
            result = self.verify_batched(writer,history,expected_owners)
        return {**result, "full_toolset_oracle": True, "full_toolset_metadata_sha256": self.metadata_hash,
                "full_toolset_components": [t.kind for t in self.full.tools],
                "compiled_components": [t.kind for t in self.ts.tools],
                "passive_activation_guard": True, "full_mask_reference_guard": True,
                "passive_compiled_graphs_replayed": False, "gpu_certified": False}

    def verify_batched(self,writer,history,expected_owners):
        n=len(writer.ids)
        physical={}
        for t in self.ts.tools:
            positions=np.array(history[t.kind],np.intp)
            r=t.net.forward(np.asarray(writer.ids,np.int64)[positions])
            code,fire,nf=r['code'],r['fire'],r['notfire']
            silent=fire==0;active=fire==1
            if (not np.isin(fire,[0,1]).all() or np.any(code[silent]) or np.any(nf[silent]!=t.net.nb)
                    or np.any(nf[active]) or np.any(np.abs(code[active])!=1)):
                raise AssertionError(f"{t.kind}: invalid batched code/fire/silence")
            fields=np.zeros((t.net.nb+2,n),np.int64)
            fields[:t.net.nb,positions]=code.T
            fields[t.net.nb,positions]=fire
            fields[t.net.nb+1,positions]=nf
            physical[t.kind]=fields
        chosen=[]
        for pos,expected in enumerate(writer.expected):
            owner=next((t for t in self.ts.tools if physical[t.kind][t.net.nb,pos]),None)
            got=owner.net.decode_code(physical[owner.kind][:owner.net.nb,pos]) if owner else None
            if got!=expected or (owner.kind if owner else None)!=expected_owners[pos]:
                raise AssertionError(f"compiled/reference mismatch at {pos}: {got} != {expected}")
            chosen.append(owner.kind if owner else None)
        if self.composition:
            fields=[]
            for t in self.full.tools:
                if t.kind in physical:fields.append(physical[t.kind])
                else:
                    width=self.full.nb+2+(self.full.Mk[t.kind].shape[1]+1 if TL.mode(t)=='mask' else 0)
                    fields.append(np.zeros((width,n),np.int64))
            output=self.composition.run(np.concatenate(fields))
            for pos,owner in enumerate(chosen):
                expected_force=int(owner is not None)
                token=writer.expected[pos] if owner else 0
                expected_routes=[int(owner is None or readers(owner,t.kind)) for t in self.full.tools]
                if output[:,pos].tolist()!=[expected_force,token,*expected_routes]:
                    raise AssertionError(f"compiled arbitration/routing mismatch at {pos}")
        return dict(backend="compiled-net:numpy-int64-batched-source-histories",positions=n,
                    all_next_tokens_equal=True,all_raw_code_fire_silence_checked=True,
                    compiled_arbitration_routing_checked=self.composition is not None,
                    composition_sha256=self.composition.sha256 if self.composition else None,
                    circuit_sha256=F.fingerprint(self.identity),token_sha256=F.fingerprint(writer.ids))


def build(step, out, *, documents=24, seed=20261108, split_seed=0, composition=None, split_counts=None):
    step,out=Path(step),Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("output must be new or empty")
    out.mkdir(parents=True,exist_ok=True)
    ts=describe(step)
    tj=step/"tokenizer.json"
    tok=Tokenizer.from_file(str(tj))
    encode=lambda text:tok.encode(text,add_special_tokens=False).ids
    verifier=FullToolsetVerifier(ts,step,composition=composition)
    stats,families,task_ids,documents_out={}, {},set(),{}
    started=time.monotonic()
    for split in F.SPLITS:
        wanted=(split_counts or {}).get(split,documents)
        docs,cov,seconds=[],Counter(),0.0
        with (out/f"{split}.jsonl").open("w") as stream:
            for case in F.generate(wanted*4,split,seed=seed,split_seed=split_seed):
                if case["mode"]=="delegated":
                    continue  # Structured delegated witnesses are never token SFT.
                if case["id"] in task_ids:
                    raise AssertionError("task leakage")
                task_ids.add(case["id"])
                if families.setdefault(case["family"],split)!=split:
                    raise AssertionError("family leakage")
                t=time.monotonic()
                try:
                    result=F.execute(case,ts,encode,verifier,chat=template(tok))
                except (AssertionError,ValueError) as exc:
                    (out/"failure.json").write_text(json.dumps(dict(case=case,error=str(exc)),indent=2)+"\n")
                    raise
                seconds+=time.monotonic()-t
                doc=result.pop("document")
                docs.append(doc);cov.update(case["coverage"])
                result.update(skill_document=doc,document_in_sft=True,document_sha256=F.fingerprint(doc))
                stream.write(F.canonical(result)+"\n");stream.flush()
                if len(docs)>=wanted:break
        if len(docs)<wanted:raise ValueError("not enough nondelegated examples")
        documents_out[split]=docs
        stats[split]=dict(documents=len(docs),tokens=sum(len(d['ids'])+1 for d in docs),
                          supervised_tokens=sum(sum(d['mask']) for d in docs),coverage=dict(cov),
                          verification_seconds=round(seconds,3))
        print(split,stats[split],flush=True)
    identity=dict(version=1,kind="pr289-full-vocabulary-verified-task-graphs",seed=seed,split_seed=split_seed,
                  vocabulary=ts.V,tokenizer_sha256=hashlib.sha256(tj.read_bytes()).hexdigest(),
                  full_toolset=ts.meta(),circuit_files_sha256=verifier.identity,
                  split_policy="PR289 family hash: topology+operations+reference positions; fixed split seed",
                  families=families,stats=stats,actor_sft_exported=False,delegated_documents_exported=False,
                  compiled_components=["calc","sort"],passive_component_scope="full oracle+activation+reference masks",
                  passive_compiled_graphs_replayed=False,gpu_certified=False,toy_byte_codec=False,
                  source_pr="https://github.com/khalildh/ternary/pull/289",source_pr_commit="6ae8283",
                  generation_seconds=round(time.monotonic()-started,3),
                  generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  checkpoint_schema_sha256={name:hashlib.sha256((step/name).read_bytes()).hexdigest()
                      for name in ("cfg.npy","tools.json","padding.npy","actor_v2.json","native_preparation.json")
                      if (step/name).exists()},
                  composition_sha256=verifier.composition.sha256,
                  episodes_sha256={split:hashlib.sha256((out/f"{split}.jsonl").read_bytes()).hexdigest() for split in F.SPLITS})
    for directory,names in ((out/"sft",("train","valid")),(out/"heldout",("test",))):
        directory.mkdir()
        shutil.copy2(tj,directory/"tokenizer.json")
        for split in names:
            name="eval" if split=="test" else split
            ids,mask,offsets=[],[],[]
            for doc in documents_out[split]:
                offsets.append([len(ids),len(doc['ids'])]);ids.extend(doc['ids']+[0]);mask.extend(doc['mask']+[0])
            D.write_tokens(directory/f"{name}.bin",ids,vocabulary=ts.V)
            np.asarray(mask,np.uint8).tofile(directory/f"{name}.mask.bin")
            (directory/f"{name}.documents.json").write_text(F.canonical(offsets)+"\n")
        D.write_meta(directory,identity)
        D.validate_dataset(directory,ts.V,padding=ts.padding,splits=("eval",) if names==("test",) else names,
                           provenance={k:identity[k] for k in ("kind","source_pr_commit","split_policy","compiled_components","passive_component_scope","gpu_certified")})
    identity["corpus_manifests_sha256"]={d:hashlib.sha256((out/d/"manifest.json").read_bytes()).hexdigest()
                                         for d in ("sft","heldout")}
    (out/"manifest.json").write_text(json.dumps(identity,indent=2)+"\n")
    return identity


def _build_shard(job):
    step,out,train,valid,test,seed,split_seed,composition=job
    return str(out),build(step,out,seed=seed,split_seed=split_seed,composition=composition,
                         split_counts={"train":train,"valid":valid,"test":test})


def scale(step,out,composition,*,shards=4,train_documents=1200,heldout_documents=50,
          workers=4,seed=20261108,split_seed=0):
    """Bounded CPU verification shards; merge only distinct certified direct docs."""
    from concurrent.futures import ProcessPoolExecutor,as_completed
    step,out,composition=Path(step),Path(out),Path(composition)
    if out.exists() and any(out.iterdir()):raise FileExistsError("scale output must be empty")
    out.mkdir(parents=True,exist_ok=True)
    jobs=[(step,out/f"shards/{i:03d}",train_documents,heldout_documents,heldout_documents,
           seed+10000*i,split_seed,composition) for i in range(shards)]
    manifests={}
    with ProcessPoolExecutor(max_workers=min(workers,shards)) as pool:
        for future in as_completed([pool.submit(_build_shard,job) for job in jobs]):
            directory,manifest=future.result();manifests[directory]=manifest
            print("verified shard",directory,manifest["stats"],flush=True)
    ts=describe(step);families={};seen_tasks=set();seen_docs=set();stats={};documents={}
    for split in F.SPLITS:
        docs=[];cov=Counter();duplicates=0
        with (out/f"{split}.jsonl").open("w") as target:
            for directory in sorted(manifests):
                with (Path(directory)/f"{split}.jsonl").open() as source:
                    for line in source:
                        item=json.loads(line)
                        if item['mode']=='delegated' or not item['document_in_sft']:
                            raise AssertionError("delegated witness reached direct SFT merge")
                        if F.split_of(item['task'],split_seed)!=split:
                            raise AssertionError("graph family split differs")
                        if families.setdefault(item['family'],split)!=split:raise AssertionError("family leakage")
                        doc=item['skill_document'];dh=F.fingerprint(doc)
                        if item['id'] in seen_tasks or dh in seen_docs:
                            duplicates+=1;continue
                        seen_tasks.add(item['id']);seen_docs.add(dh)
                        docs.append(doc);cov.update(item['coverage']);target.write(line)
        documents[split]=docs
        stats[split]=dict(documents=len(docs),tokens=sum(len(d['ids'])+1 for d in docs),
                          supervised_tokens=sum(sum(d['mask']) for d in docs),
                          duplicate_candidates_removed=duplicates,coverage=dict(cov))
    identity={**next(iter(manifests.values())),"seed":seed,"families":families,"stats":stats,
              "shards":{k:hashlib.sha256((Path(k)/'manifest.json').read_bytes()).hexdigest() for k in sorted(manifests)},
              "workers":workers,"scope":"distinct certified direct/no-tool PR289 task graphs at full vocabulary"}
    for directory,names in ((out/'sft',('train','valid')),(out/'heldout',('test',))):
        directory.mkdir();shutil.copy2(step/'tokenizer.json',directory/'tokenizer.json')
        for split in names:
            name='eval' if split=='test' else split;ids=[];mask=[];offsets=[]
            for d in documents[split]:
                offsets.append([len(ids),len(d['ids'])]);ids.extend(d['ids']+[0]);mask.extend(d['mask']+[0])
            D.write_tokens(directory/f'{name}.bin',ids,vocabulary=ts.V)
            np.asarray(mask,np.uint8).tofile(directory/f'{name}.mask.bin')
            (directory/f'{name}.documents.json').write_text(F.canonical(offsets)+'\n')
        D.write_meta(directory,identity)
        D.validate_dataset(directory,ts.V,padding=ts.padding,splits=('eval',) if names==('test',) else names,
                           provenance={k:identity[k] for k in ('kind','source_pr_commit','split_policy','compiled_components','passive_component_scope','gpu_certified')})
    identity['episodes_sha256']={split:hashlib.sha256((out/f"{split}.jsonl").read_bytes()).hexdigest() for split in F.SPLITS}
    identity['corpus_manifests_sha256']={d:hashlib.sha256((out/d/'manifest.json').read_bytes()).hexdigest() for d in ('sft','heldout')}
    (out/'manifest.json').write_text(json.dumps(identity,indent=2)+'\n')
    print('MERGED VERIFIED CORPUS',stats,flush=True)
    return identity


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--documents-per-split",type=int,default=24)
    p.add_argument("--shards",type=int,default=0)
    p.add_argument("--train-documents",type=int,default=1200)
    p.add_argument("--heldout-documents",type=int,default=50)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--composition",type=Path,required=True)
    p.add_argument("--seed",type=int,default=20261108);p.add_argument("--split-seed",type=int,default=0)
    a=p.parse_args()
    if a.shards:
        scale(a.step,a.out,a.composition,shards=a.shards,train_documents=a.train_documents,
              heldout_documents=a.heldout_documents,workers=a.workers,seed=a.seed,split_seed=a.split_seed)
    else:
        build(a.step,a.out,documents=a.documents_per_split,seed=a.seed,split_seed=a.split_seed,composition=a.composition)


if __name__=="__main__":main()
