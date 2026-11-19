from pathlib import Path

import pytest

from tfs.graph_rl import prune_inference_snapshots, resumable_records


def snapshot(root, iteration, durable):
    path = root / f'step_{iteration:04d}'
    path.mkdir(parents=True)
    (path / ('optimizer.npy' if durable else 'inference_only.txt')).write_text('fixture')
    return dict(iteration=iteration, checkpoint=str(path), resumable=durable)


def test_pruning_keeps_durable_and_current_suffix_and_training_evidence(tmp_path):
    records = [snapshot(tmp_path, i, i % 3 == 0) for i in range(1, 5)]
    tape = tmp_path / 'batch_0001'; tape.mkdir(); (tape / 'rollouts.json').write_text('{}')
    prune_inference_snapshots(tmp_path, records)
    assert [Path(r['checkpoint']).exists() for r in records] == [False, False, True, True]
    assert (tape / 'rollouts.json').exists()
    assert resumable_records(records)[-1]['iteration'] == 3
    prune_inference_snapshots(tmp_path, records)  # repeat does not delete a durable snapshot
    assert Path(records[2]['checkpoint']).exists()


def test_pruning_fails_closed_for_external_or_unmarked_paths(tmp_path):
    run = tmp_path / 'run'; run.mkdir()
    external = snapshot(tmp_path / 'other', 1, False)
    durable = snapshot(run, 3, True)
    with pytest.raises(ValueError, match='outside'):
        prune_inference_snapshots(run, [external, durable])
    assert Path(external['checkpoint']).exists()
    unmarked = snapshot(run, 2, True); unmarked['resumable'] = False
    with pytest.raises(ValueError, match='unmarked'):
        prune_inference_snapshots(run, [unmarked, durable])
    assert Path(unmarked['checkpoint']).exists()


def test_pruning_recovers_when_deletion_precedes_progress_update(tmp_path):
    import copy
    records = [snapshot(tmp_path, 1, False), snapshot(tmp_path, 2, True)]
    stale_progress = copy.deepcopy(records)
    prune_inference_snapshots(tmp_path, records)
    prune_inference_snapshots(tmp_path, stale_progress)
    assert stale_progress[0]['checkpoint_pruned']
    assert Path(stale_progress[1]['checkpoint']).exists()
