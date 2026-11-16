"""Pin exact requested-program separation and separate gold-proof status."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tfs.native import file_sha256
from tfs.workflow_curriculum import program_signature


def audit(datasets,output,proofs=()):
    output=Path(output)
    if output.exists():raise ValueError('fresh audit output required')
    proof_by_cases={}
    for path in map(Path,proofs):
        proof=json.loads(path.read_text())
        if proof['cases_sha256'] in proof_by_cases:raise ValueError('duplicate proof source')
        proof_by_cases[proof['cases_sha256']]=(path,proof)
    inventories=[];summaries=[]
    for directory in map(Path,datasets):
        path=directory/'cases.json' if directory.is_dir() else directory
        cases=json.loads(path.read_text());identity=file_sha256(path)
        counts=Counter(program_signature(c.get('native_program',c.get('program'))) for c in cases)
        if sum(counts.values())!=len(counts):raise ValueError(f'duplicate complete program: {path}')
        signatures=set(counts);inventories.append(signatures)
        summary=dict(path=str(path),sha256=identity,cases=len(cases),unique_programs=len(signatures),
            call_counts=dict(sorted(Counter(len(c.get('native_program',c.get('program'))) for c in cases).items())),
            families=dict(sorted(Counter(c.get('family','unlabeled') for c in cases).items())),
            compiled_verified=False,model_selected=False)
        if identity in proof_by_cases:
            proof_path,proof=proof_by_cases[identity]
            rows=proof['cases']
            if not proof['compiled_verified'] or len(rows)!=len(cases) or sorted(r['source_index'] for r in rows)!=list(range(len(cases))):
                raise ValueError('incomplete gold proof')
            for row in rows:
                case=cases[row['source_index']]
                if not row['passed'] or row['id']!=case['id'] or len(row['calls'])!=len(case['native_program']):
                    raise ValueError('gold proof case differs')
                if not row['artifact_verified'] or not row['call_ledger_verified'] or any(c['status']!=1 for c in row['calls']):
                    raise ValueError('gold proof lacks successful compiled calls')
            if proof['model_selected'] or proof['gpu_executed']:raise ValueError('expected CPU gold proof only')
            summary.update(compiled_verified=True,proof=str(proof_path),proof_sha256=file_sha256(proof_path),
                successful_calls=sum(len(r['calls']) for r in rows),max_tokens=max(r['tokens'] for r in rows),
                proof_source_sha256=proof['source_sha256'],
                provenance_correction=proof.get('provenance_correction'))
        summaries.append(summary)
    overlaps=[]
    for i in range(len(inventories)):
        for j in range(i):
            overlaps.append(dict(left=j,right=i,complete_program_overlap=len(inventories[i]&inventories[j])))
    result=dict(version=1,datasets=summaries,pairwise=overlaps,
        all_complete_programs_disjoint=not any(r['complete_program_overlap'] for r in overlaps),
        signature_scope='complete ordered capability/operation/expanded request-token signatures; no individual-argument, arbitrary-subchain or tokenizer-equivalence claim',
        source_sha256={name:file_sha256(Path(__file__).resolve().parents[1]/name) for name in
                       ('scripts/stage1_audit_workflow_splits.py','tfs/workflow_curriculum.py')},
        gpu_executed=False,model_executed=False)
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output');p.add_argument('datasets',nargs='+')
    p.add_argument('--proofs',nargs='*',default=[]);a=p.parse_args()
    result=audit(a.datasets,a.output,a.proofs)
    print(json.dumps({k:v for k,v in result.items() if k!='datasets'},indent=2))
