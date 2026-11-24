"""Exercise release operations with small mixed state and a replay-process stand-in."""
from concurrent.futures import ThreadPoolExecutor

import pytest

from crowd import agent_mixed_browser as Browser
from crowd import agent_mixed_release as Release
from crowd import agent_mixed_package as Source
from crowd import agent_package as Package
from test_agent_mixed_browser import fixture_result, staged
from test_agent_mixed_jobs import job_case, inputs, mixed, checkpoint, state, pinned  # noqa: F401


def test_verified_replay_is_portable_and_can_be_selected_and_rolled_back(job_case, tmp_path, monkeypatch):
    source, data, trainer, parent, opts, native = job_case
    store = tmp_path / "releases"
    store.mkdir()
    source_id = parent["package_id"]
    source = source.rename(store / source_id)
    Release.initialize(store, source_id)
    old_reader = Release.active_package(store)
    job, artifacts, trusted = staged((source, data, trainer, parent, opts, native), tmp_path)
    donor, replay = tmp_path / "donor", tmp_path / "replay"
    fixture_result(donor, source, data, native, browser=True)
    submission = dict(format=Browser.UPDATE_FORMAT, browser_job_sha256=job["browser_job_sha256"],
        native_job_sha256=native["job_sha256"], source_package_id=source_id,
        artifact_inventory_sha256=job["artifact_inventory_sha256"],
        submitted_inventory_sha256=Package.digest(Package._files(donor)), browser_profile_verified=False,
        donor_admission=False)

    def execute(contract, parent_path, dataset, out, **options):
        assert options["device"] == "cpu" and options["trainer"] == trainer
        fixture_result(out, parent_path, dataset, contract, browser=False)
        return out, {"fixture": True}

    monkeypatch.setattr(Browser.Native, "execute_native", execute)
    receipt = Release.verify_and_stage(store, job, data, artifacts, donor, replay,
                                      submission=submission, trainer=trainer, **trusted)
    assert Release.active_package(store) == old_reader
    candidate_id = receipt["candidate_package_id"]
    candidate = store / candidate_id
    manifest = Source.check_source_package(candidate, candidate_id)
    assert manifest["continuation"]["global_steps"] == 7
    assert manifest["continuation"]["latent_u_steps"] == 3
    assert manifest["explicit_asset_paths"] == parent["explicit_asset_paths"]
    assert (candidate / "E.tst.npy").read_bytes() == (replay / "E.tst.npy").read_bytes()
    assert (candidate / "schedule.mapping.json").read_bytes() == (replay / "schedule.mapping.json").read_bytes()
    for name in ("tools.json", "component/fixed.npy", "runtime/actor.bin", "tokenizer.json"):
        assert (candidate / name).read_bytes() == (source / name).read_bytes()
    assert not (candidate / "native_bundle.json").exists()

    evaluation = dict(approved=True, source_package_id=source_id, candidate_package_id=candidate_id,
                      evaluation_pins=parent["evaluation_pins"], staging_sha256=receipt["staging_sha256"])
    with pytest.raises(ValueError, match="pinned, approved"):
        Release.promote(store, evaluation | {"approved": False},
                        expected_evaluation_sha256=Package.digest(evaluation | {"approved": False}))
    with pytest.raises(ValueError, match="pinned, approved"):
        Release.promote(store, evaluation, expected_evaluation_sha256="0" * 64)
    missing = evaluation | {"staging_sha256": "0" * 64}
    with pytest.raises(ValueError, match="verified staging"):
        Release.promote(store, missing, expected_evaluation_sha256=Package.digest(missing))
    assert Release.active_package(store) == old_reader

    def promote():
        try:
            return Release.promote(store, evaluation, expected_evaluation_sha256=Package.digest(evaluation))
        except ValueError as error:
            assert str(error) == "mixed promotion evaluation is stale"
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.submit(promote), pool.submit(promote)
        assert {first.result(), second.result()} == {candidate_id, None}
    assert Release.active_package(store) == candidate
    assert Source.check_source_package(old_reader, source_id) == parent
    with pytest.raises(ValueError, match="rollback is stale"):
        Release.rollback(store, expected_current_id=source_id)
    assert Release.rollback(store, expected_current_id=candidate_id) == source_id
    assert Release.active_package(store) == old_reader
    assert Source.check_source_package(candidate, candidate_id) == manifest
