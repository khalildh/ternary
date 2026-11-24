"""Archive native experiment measurements; no model inference/training in Python."""
from pathlib import Path
import hashlib
import json
import re
import shutil
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'experiments/tryte_hnet/results_alignment_20261116'
NAMES=['embedding','enc','wq','wk','down','up','residual','dec','head']


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def guard(path):
    result=json.loads((path/'execution.json').read_text())
    err=(path/'stderr.log').read_text()
    for name,pattern in [('maximum_resident_set_size_bytes',r'(\d+)\s+maximum resident set size'),
                         ('peak_memory_footprint_bytes',r'(\d+)\s+peak memory footprint')]:
        m=re.search(pattern,err)
        if m:result[name]=int(m[1])
    return result


def archive_guard(source,name):
    destination=OUT/name;destination.mkdir(parents=True,exist_ok=True)
    for filename in ['execution.json','command.json','stdout.log','stderr.log']:
        shutil.copyfile(source/filename,destination/filename)
    return guard(source)


def metrics(rows):
    byte_count=int(rows[:,4].sum());symbols=int(rows[:,3].sum());chunks=int(rows[:,8 if rows.shape[1]>8 else 3].sum())
    return dict(documents=len(rows),supervised_bytes=byte_count,byte_nll=float(rows[:,5].sum()),
                bits_per_byte=float(rows[:,5].sum()/max(byte_count,1)/np.log(2)),
                control_nll=float(rows[:,6].sum()),seconds=float(rows[:,7].sum()),
                input_symbols=symbols,selected_chunks=chunks,symbols_per_chunk=symbols/max(chunks,1),
                supervised_symbols=int(rows[:,9].sum()) if rows.shape[1]>9 else None)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    original=np.load(ROOT/'runs/paired-language512-v1/baseline-language/documents.npy')
    summary={'scope':'128 scheduled language windows,127 applied updates per control; no skill adaptation yet',
             'hardware':'Apple M4 Pro,24GiB unified memory',
             'data_source':'pinned language-train-v3/language-valid-v2; graph-valid-v2',
             'original_language':metrics(original),
             'original_trunk_positions':9402,
             'parameter_count':{'frozen_trunk':88787712,'width128_outer':465152,'total':89252864},
             'controls':{}}
    for mode in ['learned','fixed','no-trunk']:
        blocks=list((ROOT/'runs'/f'aligned128-{mode}-language-v4').glob(f'{mode}-*/documents.npy'))
        if mode=='learned':
            blocks += [ROOT/'runs/aligned128-learned-language-v3'/f'learned-{end:04}'/'documents.npy' for end in [32,64]]
        train=np.concatenate([np.load(p) for p in blocks])
        train=train[np.argsort(train[:,16])]
        np.testing.assert_array_equal(train[:,16],np.arange(128))
        result={'training':metrics(train),'evaluations':{},'training_blocks':[]}
        result['training']['scheduled_windows']=len(train)
        result['training']['applied_updates']=int((train[:,9]>0).sum())
        result['training']['skipped_global_iterations']=train[train[:,9]==0,16].astype(int).tolist()
        (OUT/(mode+'-training-rows.json')).write_text(json.dumps(train.tolist())+'\n')
        for p in sorted(blocks):
            g=archive_guard(p.parent.parent/(p.parent.name+'-guard'),mode+'-'+p.parent.name)
            result['training_blocks'].append(dict(output=str(p.parent),guard=g))
        for split in ['dev','historical-test','graph-teacher-forced']:
            p=ROOT/'runs'/f'aligned128-{mode}-score-v4'/split
            rows=np.load(p/'documents.npy');value=metrics(rows)
            value.update(correct_teacher_forced_symbols=int(rows[:,10].sum()),
                         supervised_framed_events=int(rows[:,11].sum()),exact_teacher_forced_events=int(rows[:,12].sum()))
            if split=='historical-test':
                np.testing.assert_array_equal(rows[:,:3],original[:,:3])
                np.testing.assert_array_equal(rows[:,4],original[:,4])
                value['trunk_positions_relative_original']=value['selected_chunks']/9402
            value['guard']=archive_guard(p.parent/(split+'-guard'),mode+'-'+split)
            result['evaluations'][split]=value
            (OUT/(mode+'-'+split+'-rows.json')).write_text(json.dumps(rows.tolist())+'\n')
        checkpoint=ROOT/'runs'/f'aligned128-{mode}-language-v4'/f'{mode}-0128'
        result['checkpoint']={'path':str(checkpoint),'arrays':{name:{'sha256':digest(checkpoint/(name+'.npy')),
                              'file_bytes':(checkpoint/(name+'.npy')).stat().st_size} for name in NAMES+['architecture']}}
        summary['controls'][mode]=result
    unigram=np.load(ROOT/'runs/unigram128-v1/documents.npy')
    summary['unigram128']={'supervised_bytes':int(unigram[:,0].sum()),
                           'bits_per_byte':float(unigram[:,1].sum()/unigram[:,0].sum()/np.log(2)),
                           'supervised_training_symbols':146892}
    shutil.copyfile(ROOT/'runs/unigram128-v1/counts.npy',OUT/'unigram128-counts.npy')
    summary['workflow_smoke']={}
    for model in ['baseline','hnet']:
        p=ROOT/'runs/aligned128-workflow-smoke-v2'/model
        rows=np.load(p/'cases.npy')
        summary['workflow_smoke'][model]={'case_rows':rows.tolist(),
             'guard':archive_guard(p.parent/(model+'-guard'),'workflow-'+model),
             'scope':'One arithmetic/VM held-out case; integration evidence, not general task accuracy'}
        for filename in ['cases.npy','trace_0.npy','symbols_0.npy','ledger_0.npy']:
            shutil.copyfile(p/filename,OUT/('workflow-'+model+'-'+filename))
    mapping=json.loads((ROOT/'runs/aligned-mapping-v1/manifest.json').read_text())
    summary['mapping']={name:mapping[name] for name in ['mapping','mapping_exact_arrays','mapping_growth']}
    for name in ['mapping-256','mapping-16','mapping-16-growth']:
        archive_guard(ROOT/'runs/aligned-mapping-v1'/(name+'-guard'),name)
    for tag,path in [('abort-default64','aligned128-learned-language-v1/learned-0064-guard'),
                     ('abort-default8','aligned128-learned-language-v2/learned-0008-guard'),
                     ('abort-empty-window','aligned128-learned-language-v3/learned-0096-guard')]:
        archive_guard(ROOT/'runs'/path,tag)
    summary['limits']=['Historical32-document test already inspected; dev8 separate.',
        'All three controls underperform the same128-window unigram and original M5c.',
        'No skill-adapted aligned model yet; graph teacher-forced scores are not task accuracy.',
        'Dense scoring RSS is not optimized serving RSS; workflow smoke includes current circuits/private contexts.',
        'Device allocation sampled on persistent-window creation is not an exact physical GPU peak.',
        'No-trunk driver still loads unused trunk arrays/context metadata; its memory is not a minimal deployment.',
        'Supplied-action native skill conformance uses Metal despite TERN_DEVICE=cpu; corrected separately.']
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({mode:result['evaluations']['historical-test']['bits_per_byte']
                      for mode,result in summary['controls'].items()},indent=2))


if __name__=='__main__':main()
