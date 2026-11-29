"""Archive learned instruction-reader/request-generation actor results."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
from .actor_long_chains import checkpoint_hash
from . import actor_mid_data as D


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[];reports=[]
    for directory in a.runs:
        r=json.loads((directory/'report.json').read_text());reports.append(r)
        rows.extend(json.loads(line) for line in (directory/'episodes.jsonl').read_text().splitlines())
        (a.out/(directory.name+'.json')).write_text(json.dumps(r,indent=2)+'\n')
    assert all(r['request_mode']=='neural_payload_reader' and r['checkpoints_unchanged'] for r in reports)
    assert len({r['request_checkpoint_sha256'] for r in reports})==1
    assert len({r['child_checkpoint_sha256'] for r in reports})==1
    seen=set();cases={};groups={}
    for r in rows:
        key=(r['requested_calls'],r['index']);condition=(r['seed'],r['reset_interval'])
        assert (*condition,*key) not in seen;seen.add((*condition,*key))
        signature=json.dumps([r['case'],r['expected_nodes']],sort_keys=True)
        assert cases.setdefault(key,signature)==signature
        groups.setdefault(condition,set()).add(key)
        assert r['neural_requests']
    assert all(keys==set(cases) for keys in groups.values())
    baseline_path=Path('docs/results/latent_actor_chains/episodes.jsonl.gz')
    baseline={}
    for line in gzip.decompress(baseline_path.read_bytes()).splitlines():
        r=json.loads(line);baseline[r['seed'],r['reset_interval'],r['requested_calls'],r['index']]=r
    parity_fields=('actual_requests','events','filesystem','answer','selected_nodes','latent_hashes','tokens','halted')
    parity={name:0 for name in parity_fields};parity['generated_root_frames']=0
    for r in rows:
        old=baseline[r['seed'],r['reset_interval'],r['requested_calls'],r['index']]
        for name in parity_fields:parity[name]+=r[name]==old[name]
        frames=[*[ [D.ASK,*request,D.GO] for request in old['actual_requests']],
                [D.PUBLISH,*old['answer'],D.RET]]
        parity['generated_root_frames']+=r['root_generations']==frames
    with gzip.GzipFile(str(a.out/'episodes.jsonl.gz'),'wb',mtime=0) as f:
        f.write(('\n'.join(json.dumps(r) for r in rows)+'\n').encode())
    table=[]
    for length in (2,4,5,7,8,12,16):
        row={'calls':length}
        for interval,name in ((1,'discrete'),(2,'hybrid')):
            group=[r for r in rows if r['requested_calls']==length and r['reset_interval']==interval]
            row[name]=dict(examples=len(group),complete=sum(r['complete_chain'] for r in group),
                all_fields_correct=sum(r['all_fields_correct'] for r in group),
                ordered_requests=sum(r['correct_ordered_requests'] for r in group))
        table.append(row)
    stages=[]
    for name,data,trained in (
        ('neural-request','neural-request-data','neural-request-trained-s0'),
        ('neural-payload','neural-payload-data','neural-payload-trained-s0')):
        log=Path('build')/(name+'-training.log');history=[]
        for line in log.read_text().splitlines():
            m=re.fullmatch(r'step (\d+) loss (\S+) supervised (\d+) seconds (\S+) shared 1 cpu',line)
            if m:history.append(dict(step=int(m[1]),loss=float(m[2]),supervised=int(m[3]),seconds=float(m[4])))
        assert history[-1]['step']==6000
        manifest=json.loads((Path('build')/data/'manifest.json').read_text())
        stage=dict(name=name,manifest=manifest,history=history,
            checkpoint_sha256=checkpoint_hash(Path('build')/trained/'step_06000'))
        stages.append(stage);(a.out/(name+'-training.log')).write_bytes(log.read_bytes())
    for source in ('neural-request-probe.json','neural-payload-probe.json',
                   'neural-payload-before-training-probe.json',
                   'neural-payload-retrieval.json','neural-request-controls.json',
                   'neural-request-final-tests.log','neural-request-parity.log'):
        raw=(Path('build')/source).read_bytes()
        data=json.loads(raw) if source.endswith('.json') else None
        if isinstance(data,dict) and 'rows' in data:
            with gzip.GzipFile(str(a.out/(source+'.gz')),'wb',mtime=0) as f:f.write(raw)
            header={k:v for k,v in data.items() if k!='rows'}
            header.update(records_file=source+'.gz',records_count=len(data['rows']))
            (a.out/source).write_text(json.dumps(header,indent=2)+'\n')
        else:(a.out/source).write_bytes(raw)
    sources=['tfs/neural_request_head.py','tfs/neural_request_controls.py',
             'tfs/latent_actor_chains.py','triadic/query_loop.py','examples/shared_actor_train.tern',
             'tests/test_neural_request_head.py','tests/test_latent_actor_chains.py']
    result=dict(table=table,episodes=len(rows),seeds=sorted({r['seed'] for r in rows}),
        errors=dict(Counter(r['error'] for r in rows if r['error'])),
        state_preservation_checks=sum(r['explicit_state_checks'] for r in rows),
        forbidden_attention=sum(r['forbidden_attention'] for r in rows),
        successful_neural_skill_calls=sum(r['requested_calls'] for r in rows if r['complete_chain']),
        successful_operations=dict(Counter(f"{s['skill']}:{s['op']}" for r in rows
            if r['complete_chain'] for s in r['case']['steps'])),
        checkpoints_unchanged=all(r['checkpoints_unchanged'] for r in reports),
        fixed_serializer_baseline_parity=dict(examples=len(rows),matching=parity),
        training_stages=stages,training_updates=sum(s['history'][-1]['step'] for s in stages),
        supervised_training_tokens=sum(s['history'][-1]['supervised'] for s in stages),
        source_sha256={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in sources})
    (a.out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Neural instruction reads and request generation','','| Calls | Discrete every step | Hybrid every 2 |',
           '|---|---:|---:|']
    for r in table:
        lines.append(f"| {r['calls']} | {r['discrete']['complete']}/{r['discrete']['examples']} | "
                     f"{r['hybrid']['complete']}/{r['hybrid']['examples']} |")
    lines += ['','Each denominator repeats 64 cases across three frozen transition seeds.',
              'One trained request decoder and one frozen child decoder are shared across conditions.',
              'See [protocol, failed first trial, and controls](../../neural_actor_requests.md).']
    (a.out/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('training_stages','source_sha256')},indent=2))


if __name__=='__main__':main()
