"""Select/concatenate already-proved native cases without losing their provenance."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .native import file_sha256
from .workflow_curriculum import program_signature


def package_pins(package):
    return {name+'_manifest_sha256':file_sha256(Path(package)/sub/'manifest.json')
            for name,sub in [('session','session'),('binding','binding_v2'),('calls','calls')]}


def load_source(directory,proofs,package,split):
    directory=Path(directory).resolve();source=directory/'cases.json';meta_path=directory/'manifest.json'
    meta=json.loads(meta_path.read_text());cases=json.loads(source.read_text());digest=file_sha256(source)
    if meta['split']!=split or meta['cases_sha256']!=digest or meta['cases']!=len(cases) or not cases:
        raise ValueError('source split/count/identity differs')
    pins=package_pins(package);rows={};evidence=[]
    checkpoint=Path(meta['checkpoint'])
    vocabulary={name:file_sha256(checkpoint/name) for name in ('tools.json','tokenizer.json')}
    for path in map(Path,proofs):
        proof=json.loads(path.read_text())
        if (not proof['compiled_verified'] or proof['cases_sha256']!=digest or
            proof['source_manifest_sha256']!=file_sha256(meta_path) or proof['source_total_cases']!=len(cases) or
            any(proof[k]!=v for k,v in pins.items()) or proof['model_selected'] or proof['gpu_executed']):
            raise ValueError('source proof identity/completion/device differs')
        for row in proof['cases']:
            i=row['source_index']
            if type(i) is not int or i in rows or not 0<=i<len(cases) or not row['passed'] or row['id']!=cases[i]['id']:
                raise ValueError('duplicate/failed/mismatched proof case')
            if not row['artifact_verified'] or not row['call_ledger_verified']:
                raise ValueError('source proof lacks component/ledger verification')
            if len(row['calls'])!=len(cases[i]['native_program']) or any(c['status']!=1 for c in row['calls']):
                raise ValueError('source proof requested calls differ')
            rows[i]=(row,len(evidence))
        evidence.append(dict(path=str(path.resolve()),sha256=file_sha256(path)))
    if set(rows)!=set(range(len(cases))):raise ValueError('source proof coverage incomplete')
    return meta,cases,rows,dict(directory=str(directory),cases_sha256=digest,
        manifest_sha256=file_sha256(meta_path),cases=len(cases),proofs=evidence,
        checkpoint=str(checkpoint),vocabulary_sha256=vocabulary)


def build_union(sources,out,*,split,package,max_positions=2048,event_budget=1024,stress_out=None):
    """Inputs are {directory, proofs}; preserve records, remap only proof indices.

    Filtering checks teacher length against the event budget and requires
    prompt plus that budget to be strictly below the runtime position limit.
    This never runs a model, re-verifies a circuit, or counts padding as context.
    """
    if split not in ('train','development') or type(max_positions) is not int or max_positions<1 or type(event_budget) is not int or event_budget<1 or not sources:
        raise ValueError('explicit supported split, sources and positive position limit required')
    out=Path(out).resolve();stress=Path(stress_out).resolve() if stress_out else None
    if out.exists() or (stress and (stress.exists() or stress==out)):raise ValueError('fresh distinct output directories required')
    selected=[];excluded=[];inventory=[];signatures=set();checkpoint=None;vocabulary=None
    for source_index,spec in enumerate(sources):
        meta,cases,rows,pin=load_source(spec['directory'],spec['proofs'],package,split)
        if vocabulary is not None and pin['vocabulary_sha256']!=vocabulary:raise ValueError('source vocabulary identity differs')
        vocabulary=pin['vocabulary_sha256']
        if checkpoint is None:checkpoint=meta['checkpoint']
        inventory.append(pin)
        for i,case in enumerate(cases):
            sig=program_signature(case['native_program'])
            if sig in signatures:raise ValueError('duplicate complete requested program across union sources')
            signatures.add(sig)
            row,proof_index=rows[i]
            origin=dict(source=source_index,source_index=i,source_id=case['id'],proof=proof_index)
            item=(case,row,origin)
            fits=len(case['teacher'])<=event_budget and len(case['prompt'])+event_budget<max_positions
            (selected if fits else excluded).append(item)
    if not selected:raise ValueError('no cases within context limit')
    if excluded and stress is None:raise ValueError('excluded proved cases require an explicit stress output')
    pins=package_pins(package)
    def publish(directory,items,kind):
        directory.mkdir(parents=True,exist_ok=False)
        def dump(name,value):
            (directory/name).write_text(json.dumps(value,indent=2)+'\n')
        cases=[x[0] for x in items];origins=[x[2] for x in items]
        dump('cases.json',cases);dump('origins.json',origins)
        meta=dict(version=1,split=kind,package=str(Path(package).resolve()),checkpoint=checkpoint,
            cases=len(cases),cases_sha256=file_sha256(directory/'cases.json'),
            vocabulary_sha256=vocabulary,checkpoint_weights_used=False,
            origins_sha256=file_sha256(directory/'origins.json'),sources=inventory,
            call_counts=dict(sorted(Counter(len(c['native_program']) for c in cases).items())),
            families=dict(sorted(Counter(c['family'] for c in cases).items())),
            max_events=max(len(c['teacher']) for c in cases),
            max_actual_positions=max(len(c['prompt'])+len(c['teacher']) for c in cases),
            selection_limit=max_positions,event_budget=event_budget,
            selection='teacher <= event budget and prompt + event budget < runtime position limit',
            selection_side='above limit, separate stress only' if kind=='stress' else 'within limit',
            compiled_verified=True,policy_success_measured=False,
            provenance='Original case objects retained; proof rows remapped with explicit source indices. No new circuit/model run.',
            implementation_sha256=file_sha256(Path(__file__)),**pins)
        dump('manifest.json',meta)
        proof=dict(version=1,cases_sha256=meta['cases_sha256'],source_manifest_sha256=file_sha256(directory/'manifest.json'),
            source_total_cases=len(cases),compiled_verified=True,model_selected=False,gpu_executed=False,
            aggregation='selected previously compiled proofs; no circuit rerun',sources=inventory,
            origins_sha256=meta['origins_sha256'],implementation_sha256=meta['implementation_sha256'],
            cases=[dict(row,source_index=i,origin=origin) for i,(_,row,origin) in enumerate(items)],**pins)
        dump('proof.json',proof)
        return dict(directory=str(directory),cases=len(cases),cases_sha256=meta['cases_sha256'],
                    proof_sha256=file_sha256(directory/'proof.json'),max_actual_positions=meta['max_actual_positions'])
    result=dict(selected=publish(out,selected,split),excluded_cases=len(excluded))
    if excluded:result['stress']=publish(stress,excluded,'stress')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sources',help='JSON list of directory/proofs objects')
    p.add_argument('out');p.add_argument('--split',choices=['train','development'],required=True)
    p.add_argument('--package',required=True);p.add_argument('--max-positions',type=int,default=2048)
    p.add_argument('--event-budget',type=int,default=1024);p.add_argument('--stress-out');a=p.parse_args()
    print(json.dumps(build_union(json.loads(Path(a.sources).read_text()),a.out,split=a.split,package=a.package,
                                max_positions=a.max_positions,event_budget=a.event_budget,stress_out=a.stress_out),indent=2))
