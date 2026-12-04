"""Host campaign admission and whole-context scheduling; no learned-policy claim."""
import copy
import json

import numpy as np
import pytest

from crowd import agent_package as P
from scripts.webgpu_train.campaign_round import bound_curriculum, dataset, live, check_config
from test_agent_package import package, record, select, native_tools  # noqa: F401


def curriculum(manifest):
    records = []
    for family in ("language.replay", "actor.delegate.depth1", "actor.delegate.depth2", "numeric"):
        for index in range(2):
            key = family + str(index)
            r = record(manifest, "train", key, key)
            r["family"] = family
            r["token_ids"][1] = 1 + index
            if index:
                for k in ("token_ids", "loss_mask", "origins"): r[k] = r[k][:-2]
            records.append(r)
    for index in range(2):
        r = record(manifest, "valid", "valid" + str(index), "valid" + str(index))
        r["family"] = "language.replay"; records.append(r)
    return select(manifest, records)


def test_curriculum_rebind_preserves_proofs_and_balances_actual_native_windows(package, native_tools, tmp_path):
    _, source = package
    current = copy.deepcopy(source)
    current["package_id"] = "b" * 64
    current["files"]["learned.npy"]["sha256"] = "c" * 64
    data = curriculum(source)
    first = bound_curriculum(source, current, data, 0)
    second = bound_curriculum(source, current, data, 1)
    rows = [x["record"] for x in first["examples"] if x["record"]["split"] == "train"]
    assert len(rows) == 6 and sum(r["family"] == "language.replay" for r in rows) == 3
    assert all(rows[i]["family"] == "language.replay" for i in range(1, len(rows), 2))
    assert rows[0]["teacher_record_sha256"] != second["examples"][0]["record"]["teacher_record_sha256"]
    assert all(r["teacher_source_package_id"] == source["package_id"] for r in rows)
    target = tmp_path / "balanced"
    steps, seq = dataset(native_tools["tool"], first, target, 1)
    tokens = np.fromfile(target / "train.bin", "<u4").reshape(steps, seq + 1)
    masks = np.fromfile(target / "train.mask.bin", np.uint8).reshape(steps, seq + 1)
    for i, row in enumerate(rows):
        n = len(row["token_ids"])
        assert tokens[i, :n].tolist() == row["token_ids"]
        assert masks[i, :n].tolist() == row["loss_mask"]
        assert not masks[i, n:].any() and not tokens[i, n:].any()
    assert np.load(target / "starts.npy").tolist() == [i * (seq + 1) for i in range(steps)]


@pytest.mark.parametrize("change", ["protected", "capabilities", "source"])
def test_rebinding_cannot_change_tool_authority(package, change):
    _, source = package
    current = copy.deepcopy(source); data = curriculum(source)
    if change == "protected": current["files"]["tokenizer.json"]["sha256"] = "b" * 64
    elif change == "capabilities": current["capabilities"]["skills"] = ["different"]
    else: data["package_id"] = "b" * 64
    with pytest.raises(ValueError): bound_curriculum(source, current, data, 0)


def test_missing_process_identity_is_not_a_live_process(tmp_path):
    path = tmp_path / "pid.json"
    path.write_text(json.dumps(dict(pid=9999999, identity=None)))
    assert not live(path)


def test_browser_profile_is_part_of_campaign_authority(tmp_path, monkeypatch):
    config = dict(format="tern-volunteer-campaign-v1", inputs={})
    config["campaign_id"] = P.digest(config)
    (tmp_path / "campaign.json").write_text(json.dumps(config))
    (tmp_path / "judge-dependencies.json").write_text("{}")
    monkeypatch.setattr("scripts.webgpu_train.campaign_round.verify_dependencies", lambda *args: None)
    assert check_config(tmp_path, config["campaign_id"]) == config
    original = config["campaign_id"]
    config["browser_profile"] = "portable-paged"
    (tmp_path / "campaign.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="external pin"):
        check_config(tmp_path, original)
    config["campaign_id"] = P.digest({k:v for k,v in config.items() if k != "campaign_id"})
    (tmp_path / "campaign.json").write_text(json.dumps(config))
    assert check_config(tmp_path, config["campaign_id"])["browser_profile"] == "portable-paged"
    config["browser_profile"] = "unknown"
    config["campaign_id"] = P.digest({k:v for k,v in config.items() if k != "campaign_id"})
    (tmp_path / "campaign.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="unsupported campaign browser profile"):
        check_config(tmp_path, config["campaign_id"])


def test_long_round_keeps_masks_and_uses_fresh_consecutive_examples(package):
    _, source = package
    records=[]
    for family in ('actor.delegate.depth1','actor.delegate.depth2','numeric','language.replay'):
        for index in range(128):
            identity=f'{family}-{index}'
            r=record(source,'train',identity,identity);r['family']=family;records.append(r)
    r=record(source,'valid','validation','validation');r['family']='language.replay';records.append(r)
    data=select(source,records)
    first=bound_curriculum(source,source,data,0,16)
    second=bound_curriculum(source,source,data,1,16)
    training=lambda c:[x['record'] for x in c['examples'] if x['record']['split']=='train']
    a,b=training(first),training(second)
    assert len(a)==96 and sum(r['family']=='language.replay' for r in a)==48
    assert {r['teacher_record_sha256'] for r in a}.isdisjoint({r['teacher_record_sha256'] for r in b})
    originals={P.digest(r):r for r in records}
    for r in a+b:
        old=originals[r['teacher_record_sha256']]
        assert old['split']=='train'
        assert all(r[k]==old[k] for k in ('token_ids','loss_mask','origins'))
    assert len([x for x in first['examples'] if x['record']['split']=='valid'])==1


@pytest.mark.parametrize('budget',[0,-1,65,True,1.5])
def test_invalid_training_budget_is_rejected_before_rebinding(package,budget):
    _,m=package
    with pytest.raises(ValueError,match='training budget'):
        bound_curriculum(m,m,curriculum(m),0,budget)


@pytest.mark.parametrize('arm_name', ['short', 'long', 'extended'])
def test_launch_experiment_selection_matches_production_round(package, arm_name):
    from scripts.webgpu_train.launch_tuning import ARMS, selected_records
    _, model = package
    data = curriculum(model)
    arm = next(a for a in ARMS if a['name'] == arm_name)
    budget = arm['examples_per_family']
    for index in (0, 2, 17):
        experiment = selected_records(data, arm, index * budget)
        production = bound_curriculum(model, model, data, index, budget)
        rows = [x['record'] for x in production['examples'] if x['record']['split'] == 'train']
        assert [r['teacher_record_sha256'] for r in rows] == [P.digest(x['record']) for x in experiment]
        assert all(r[k] == x['record'][k] for r, x in zip(rows, experiment)
                   for k in ('token_ids', 'loss_mask', 'origins'))
