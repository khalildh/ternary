"""Archive bytes and replacement failures, not live model behavior evidence."""
from pathlib import Path

import pytest

from crowd import agent_package as P
from crowd import agent_joint_archive as A
from crowd import agent_joint_package as J
from crowd import agent_joint_replay as R
from test_agent_joint_replay import result_case  # noqa: F401
from test_agent_joint_jobs import job_case  # noqa: F401
from test_agent_joint_package import inputs  # noqa: F401
from test_agent_joint_contract import checkpoint  # noqa: F401
from test_agent_latent_state import state  # noqa: F401


@pytest.fixture
def archives(result_case,tmp_path):
    (source,data,_,parent,_,job),donor,replay=result_case
    saved=tmp_path / "saved"
    A.snapshot(source,saved,expected_id=parent["package_id"])
    candidate_dir=tmp_path / "current"
    candidate,_=R.materialize_candidate(job,source,data,donor,replay,candidate_dir,
        expected_job_sha256=job["job_sha256"],current_package_id=parent["package_id"],opted_in=True)
    return source,saved,candidate_dir,parent,candidate


def test_complete_archive_rollback_preserves_manifest_optimizer_and_fixed_assets(archives):
    source,saved,current,parent,candidate=archives
    before=P._files(saved)
    assert P._files(current)!=before
    restored,receipt=A.restore(saved,current,expected_id=parent["package_id"],
        expected_current_id=candidate["package_id"],quiesced=True)
    assert restored==parent and P._files(current)==P._files(source)==P._files(saved)==before
    assert receipt["exact_archive_restoration"] and not receipt["live_serving_switch"]
    assert not receipt["quality_promotion"] and receipt["qualification"]=="unqualified-source-snapshot"


@pytest.mark.parametrize("failure",["saved-corrupt","stale-current","no-current-pin","not-quiesced","snapshot-budget"])
def test_preflight_failure_never_changes_current_archive(archives,failure,tmp_path):
    _,saved,current,parent,candidate=archives
    before=P._files(current)
    options=dict(expected_id=parent["package_id"],expected_current_id=candidate["package_id"],quiesced=True)
    if failure=="saved-corrupt":(saved / "E.tset.txt").write_bytes(b"bad")
    elif failure=="stale-current":options["expected_current_id"]="f"*64
    elif failure=="no-current-pin":options["expected_current_id"]=None
    elif failure=="not-quiesced":options["quiesced"]=False
    else:options["max_package_bytes"]=1
    with pytest.raises(ValueError):A.restore(saved,current,**options)
    assert P._files(current)==before


def test_failed_install_rename_puts_previous_archive_back(archives,monkeypatch):
    _,saved,current,parent,candidate=archives
    before=P._files(current);rename=Path.rename
    def fail_staged(path,target):
        if path.name=="restored":raise OSError("injected install rename failure")
        return rename(path,target)
    monkeypatch.setattr(Path,"rename",fail_staged)
    with pytest.raises(OSError,match="injected"):
        A.restore(saved,current,expected_id=parent["package_id"],
            expected_current_id=candidate["package_id"],quiesced=True)
    assert P._files(current)==before


def test_failed_install_and_failed_recovery_retains_previous_archive(archives,monkeypatch):
    _,saved,current,parent,candidate=archives
    before=P._files(current);rename=Path.rename
    def fail_staged_and_recovery(path,target):
        if path.name in ("restored","previous"):raise OSError("injected rename failure")
        return rename(path,target)
    monkeypatch.setattr(Path,"rename",fail_staged_and_recovery)
    with pytest.raises(RuntimeError,match="previous package retained at"):
        A.restore(saved,current,expected_id=parent["package_id"],
            expected_current_id=candidate["package_id"],quiesced=True)
    assert not current.exists()
    retained=list(current.parent.glob("joint-restore-*/previous"))
    assert len(retained)==1 and P._files(retained[0])==before


def test_fresh_restore_and_snapshot_symlink_refusal(archives,tmp_path):
    _,saved,_,parent,_=archives
    fresh=tmp_path / "fresh"
    restored,_=A.restore(saved,fresh,expected_id=parent["package_id"],quiesced=True)
    assert restored==parent and P._files(fresh)==P._files(saved)
    link=tmp_path / "link";link.symlink_to(tmp_path / "not-here")
    with pytest.raises(ValueError):A.snapshot(saved,link,expected_id=parent["package_id"])


def test_snapshot_copy_failure_removes_only_its_owned_partial_output(archives,tmp_path,monkeypatch):
    _,saved,_,parent,_=archives
    before=P._files(saved);out=tmp_path / "partial"
    def fail_copy(source,destination,**kwargs):
        (destination / "partial-file").write_bytes(b"incomplete")
        raise OSError("injected copy failure")
    monkeypatch.setattr(A.shutil,"copytree",fail_copy)
    with pytest.raises(OSError,match="injected"):
        A.snapshot(saved,out,expected_id=parent["package_id"])
    assert not out.exists() and P._files(saved)==before
