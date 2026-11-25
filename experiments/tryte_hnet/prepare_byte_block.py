"""Audit byte data and pin a concrete first lease without running a model."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.tryte_hnet.prepare_mixed import pieces,sha


def language_audit(directory,tokenizer):
    ids=np.load(directory/'legacy_ids.npy');mask=np.load(directory/'legacy_mask.npy')
    offsets=np.load(directory/'legacy_offsets.npy');docs=np.load(directory/'documents.npy')
    symbols=np.load(directory/'symbols.npy');labels=np.load(directory/'labels.npy');flags=np.load(directory/'byte_flags.npy')
    controls=np.load(directory/'controls.npy');table=pieces(tokenizer)
    for row in docs:
        b,e,lo,hi=map(int,row[:4]);expected=[];weights=[];bytes_flags=[];lengths=[]
        for i in range(b,e):
            token=int(ids[i]);control=bool(controls[token])
            value=[257,259+token%256,259+(token//256)%256,259+token//65536,258] if control else list(table[token])
            expected.extend(value);weights.extend(value if mask[i] and token!=0 else [-1]*len(value))
            bytes_flags.extend([int(not control)]*len(value));lengths.append(len(value))
        np.testing.assert_array_equal(symbols[lo:hi],expected)
        np.testing.assert_array_equal(labels[lo:hi],weights)
        np.testing.assert_array_equal(flags[lo:hi],bytes_flags)
        np.testing.assert_array_equal(offsets[b:e+1],lo+np.cumsum([0,*lengths]))
    return dict(documents=len(docs),symbols=len(symbols),supervised_bytes=int(np.count_nonzero((labels>=0)&(flags!=0))),
                every_piece_label_flag_offset_checked=True)


def main():
    root=ROOT.parents[2]
    base=root/'runs/tools-unified-m5c/step_05860'
    package=root/'build/stage1/session2_current24_20261116'
    language=ROOT/'runs/language-train-v4';valid=ROOT/'runs/language-valid-v3'
    mixed=ROOT/'runs/mixed-joint-data-v3/train-mixed'
    initial=ROOT/'runs/aligned128-learned-language-v4/learned-0128'
    assert np.load(initial/'architecture.npy').tolist()==[2,1,0,1,128,128,1]
    audits={name:language_audit(directory,base/'tokenizer.json') for name,directory in [('train',language),('valid',valid)]}
    old=np.load(ROOT/'runs/language-train-v3/legacy_ids.npy')
    np.testing.assert_array_equal(np.load(language/'legacy_ids.npy')[:len(old)],old)
    paths=[]
    for directory in (initial,language,valid,mixed,base):
        paths.extend(p for p in directory.iterdir() if p.is_file() and p.suffix in ('.npy','.json','.txt'))
    for filename in ('cfg.npy','rope.npy','ropeint.npy','rope_glob.npy','window.npy','qlevels.npy','codegate.npy'):
        if (base.parent/filename).exists():paths.append(base.parent/filename)
    for directory in ('session','calls4','calls8','binding_v2'):
        folder=package/directory;paths.append(folder/'manifest.json')
        meta=json.loads((folder/'manifest.json').read_text())
        # Existing manifest schemas use artifacts for every runtime dependency.
        for relative in meta.get('artifacts',{}):paths.append(folder/relative)
    for name in ('binding_tape.npy','binding_v2_actual.npy','binding_v2_actual.npy.ledger.npy',
                 'fs_session_tape.npy','fs_session_safe_actual.npy','fs_session_safe_actual.npy.ledger.npy'):
        paths.append(package/name)
    for name in ('tryte_mixed_runtime_probe','tryte_hnet_aligned_adapt','tryte_hnet_aligned_score','tryte_hnet_baseline_offset'):
        paths.append(ROOT/'build'/name)
    paths.extend(ROOT/'examples'/name for name in ('tryte_mixed_runtime_probe.tern','tryte_mixed.tern',
        'tryte_hnet_aligned_adapt.tern','tryte_hnet_mixed_workflow.tern','skill_workflow_events.tern'))
    paths.extend((Path(__file__),ROOT/'experiments/tryte_hnet/run_byte_block.py'))
    plan=dict(format='byte-joint-block-v1',phase='language',mode='learned',initial=str(initial),offset=128,updates=512,
        base=str(base),package=str(package),language=str(language),language_valid=str(valid),mixed=str(mixed),
        transition_gate=True,replay_period=2,learning_rate=.03,max_symbols=2048,trainable_parameters=465152,
        frozen_trunk_parameters=88787712,language_audit=audits,
        plan_after_first_lease='After512 language warmup updates,4096 mixed updates with1:1 language replay; next byte lease includes skills, with matched controls in later exclusive GPU blocks',
        model_selection='fixed budgets and development documents32:64; untouched language+graph final64:128 reserved until selection',
        milestones=['beat same-window unigram','valid exact native frames','actual model-selected calls/results/stopping'],
        limitation='budget is adaptation research, not matched original pretraining; initial127-update failure is not an architecture-limit proof',
        expected_first_lease_seconds=600,expected_training_seconds='350-450 for512 windows; measured block timing controls continuation',
        guards=dict(process_group_rss_mib=4096,minimum_system_free_percent=25,metal_heap_window_mib=16),
        input_sha256={str(p):sha(p) for p in sorted(set(paths))})
    out=ROOT/'experiments/tryte_hnet/joint_block_plan_20261116.json'
    out.write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps(dict(plan=str(out),plan_sha256=sha(out),language_audit=audits,inputs=len(plan['input_sha256']))),flush=True)


if __name__=='__main__':main()
