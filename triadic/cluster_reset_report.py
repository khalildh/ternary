"""Archive stronger clustering, including failed scaling variants and timings."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import statistics


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    records=[];manifest={}
    for seed in range(3):
        path=a.runs/f's{seed}.json';r=json.loads(path.read_text());assert r['seed']==seed
        for name,sha in r['sources'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha
        assert len(r['trials'])==64
        for t in r['trials']:assert t['validation']['examples']==192
        for v in r['results'].values():
            for row in v.values():assert row['examples']==384 and 0<=row['complete']<=384
        for family in ('lloyd','emeans'):
            assert r['results'][family+'_raw_sse']==r['results'][family+'_raw_sse_linear']
        records.append(r);manifest[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    a.out.mkdir(parents=True,exist_ok=True)
    for seed in range(3):shutil.copyfile(a.runs/f's{seed}.json',a.out/f's{seed}.json')
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    lines=['# Stronger eight-state clustering','',
        'All methods use eight states. Complete held-out-codec trajectories pooled across three seeds (1,152 cases per interval). Selection occurs before odd-parity evaluation.','',
        '| Method | Reset 1 | Reset 2 | Reset 4 |','| --- | ---: | ---: | ---: |']
    for name in records[0]['results']:
        lines.append('| '+name+' | '+' | '.join(f"{sum(r['results'][name][str(i)]['complete'] for r in records)}/1152" for i in (1,2,4))+' |')
    lines+=['','## CPU and memory measurements','',
        'Rows show each seed separately to expose timing variation. Codec timings are medians of 11 interleaved rounds, each averaging 100 calls. Full-loop timings are medians of seven interleaved executions of 384 twelve-step trajectories with resets every two steps. Codec array bytes exclude Python objects and the common model; traced peaks include temporary allocations for one batch-384 codec call, not whole-process RSS.','',
        '| Codec | Seed | Array bytes | Peak traced bytes | Batch 1 µs | Batch 384 µs | Full loop ms |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name in ('behavior','lloyd_raw_sse_linear','emeans_raw_sse_linear'):
        for r in records:
            b=r['benchmark'][name]
            lines.append(f"| {name} | {r['seed']} | {b['array_bytes']} | {b['peak_traced_bytes']['384']} | {statistics.median(b['codec_ns']['1'])/1000:.2f} | {statistics.median(b['codec_ns']['384'])/1000:.2f} | {statistics.median(b['forward_ns'])/1e6:.2f} |")
    lines+=['','## Search cost','',
        'Clustering times include all 16 restarts and their task-validation executions, even though the SSE-selected winner does not use task validation. Behavior fitting includes teacher probes and classifier fitting. These are actual workflow costs, not matched optimization budgets.','',
        '| Seed | Behavior fit ms | Raw Lloyd search + validation ms | Raw e-means search + validation ms |',
        '| --- | ---: | ---: | ---: |']
    for r in records:
        t=r['timings'];lines.append(f"| {r['seed']} | {t['behavior_fit_ns']/1e6:.2f} | {t['lloyd_raw_search_ns']/1e6:.2f} | {t['emeans_raw_search_ns']/1e6:.2f} |")
    lines+=['','[Protocol, e-means adaptation and interpretation](../../cluster_reset_comparison.md). Raw records retain every candidate, both selection rules, failed standardized variants, exact source/checkpoint hashes and every timing round.','']
    (a.out/'README.md').write_text('\n'.join(lines));print('\n'.join(lines))

if __name__=='__main__':main()
