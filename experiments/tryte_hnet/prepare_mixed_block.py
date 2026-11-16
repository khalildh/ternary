"""Pin the first mixed block from the closed warmup, without a GPU launch."""
import json
from pathlib import Path
import numpy as np
from experiments.tryte_hnet.run_byte_block import ROOT,sha


def main():
    old=ROOT/'experiments/tryte_hnet/joint_block_plan_20261116.json'
    plan=json.loads(old.read_text());run=ROOT/'runs/byte-warmup640-20261116'
    summary=json.loads((run/'summary.json').read_text());initial=Path(summary['final_outer'])
    assert summary['status']=='completed_requested_updates' and summary['next_iteration']==640
    assert np.load(initial/'architecture.npy').tolist()==[2,1,0,1,128,640,1]
    valid=ROOT/'runs/mixed-joint-data-v3/valid-mixed'
    plan.update(format='byte-joint-block-v2',phase='mixed',initial=str(initial),offset=640,updates=384,
        transition_gate=False,unigram_initial=str(initial/'unigram_counts.npy'),mixed_valid=str(valid),
        workflow_offset=34,workflow_budget=96,
        expected_first_lease_seconds=600,expected_training_seconds='~250-400; durable32-window blocks and200s final-score reserve',
        schedule_detail='Global RNG640:1024 retained; period2 selects language320:512 and mixed320:512. Language repeats intentionally for retention; these skills are new.',
        workflow_scope='One fixed development prompt34 before/after; gold57 native events fits96. Actual generated calls, no assistant prefill. Not an all-tools or high-accuracy panel.',
        historical_plan_sha256=sha(old),warmup_summary_sha256=sha(run/'summary.json'))
    paths=[*initial.glob('*.npy'),*valid.glob('*.npy'),*valid.glob('*.json'),*valid.glob('*.txt'),
        ROOT/'build/tryte_hnet_mixed_workflow_end4',Path(__file__),
        ROOT/'experiments/tryte_hnet/run_mixed_block.py',ROOT/'experiments/tryte_hnet/mixed_metrics.py',
        run/'summary.json']
    package=Path(plan['package']);calls=package/'calls'
    paths.append(calls/'manifest.json')
    paths.extend(calls/relative for relative in json.loads((calls/'manifest.json').read_text())['artifacts'])
    for path in paths:plan['input_sha256'][str(path.resolve())]=sha(path)
    # Pin every source used by the executable paths, including event/force gates.
    for path in (ROOT/'examples').rglob('*.tern'):plan['input_sha256'][str(path)]=sha(path)
    out=ROOT/'experiments/tryte_hnet/mixed_block_plan_20261116.json'
    out.write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps(dict(plan=str(out),sha256=sha(out),inputs=len(plan['input_sha256']))))


if __name__=='__main__':main()
