"""Publish a replayed mixed checkpoint and select it after an independent quality gate."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import shutil
import tempfile

from crowd import agent_joint_package as Joint
from crowd import agent_mixed_browser as Browser
from crowd import agent_mixed_contract as Mixed
from crowd import agent_mixed_package as Source
from crowd import agent_package as Package

SELECTION = "active.json"
JOB_METADATA = {
    "schedule.json", "schedule.pin", "schedule.mapping.json", "schedule.mapping.pin",
    "dataset.profile.json", "dataset.profile.pin", "policy.json",
}


def _version(store, package_id):
    Mixed._pin(package_id)
    path = Path(store) / package_id
    Package._require(path.is_dir() and not path.is_symlink(), "mixed release version is missing")
    return path


@contextmanager
def _locked(store):
    with (store / ".release.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _selection(store):
    raw = (store / SELECTION).read_bytes()
    state = Mixed._object(raw)
    Mixed._require_keys(state, {"current", "previous"}, "invalid mixed release selection")
    Mixed._pin(state["current"])
    if state["previous"] is not None:
        Mixed._pin(state["previous"])
    return state


def _write(path, record):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".release-", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(Package.canonical(record) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def initialize(store, package_id, *, max_package_bytes=64 << 20):
    """Select an existing verified version in an operator-owned release store."""
    store = Path(store)
    with _locked(store):
        Package._require(not (store / SELECTION).exists(), "mixed release is already initialized")
        Source.check_source_package(_version(store, package_id), package_id, max_package_bytes=max_package_bytes)
        _write(store / SELECTION, dict(current=package_id, previous=None))


def active_package(store):
    """Resolve one immutable version for the lifetime of a reader or decoder."""
    store = Path(store)
    return _version(store, _selection(store)["current"])


def verify_and_stage(store, job, inputs, artifacts, donor, replay_out, **verification):
    """Run protected replay and install a portable candidate without selecting it."""
    store = Path(store)
    source_id = verification["current_package_id"]
    source = active_package(store)
    Package._require(source.name == source_id, "mixed browser job is stale")
    for external in (inputs, artifacts, donor, replay_out):
        Package._disjoint(store, external)
    replay, receipt = Browser.verify_with_native(job, source, inputs, artifacts, donor, replay_out, **verification)
    limit = job["native_job"]["max_package_bytes"]
    parent = Source.check_source_package(source, source_id, max_package_bytes=limit)
    Joint._size_bound([replay], limit)
    replay_files = Package._files(replay)
    Package._require(Package.digest(replay_files) == receipt["replay_inventory_sha256"],
                     "mixed replay changed before packaging")
    roles = Joint._roles(Mixed.describe_checkpoint(replay))
    updates = {name for name, role in roles.items() if role != "protected"} | JOB_METADATA
    assets = {name: source / name for name in parent["explicit_asset_paths"]}
    source_files = {
        name: {key: entry[key] for key in ("size", "sha256")}
        for name, entry in parent["files"].items()
        if not any(name == asset or name.startswith(asset + "/") for asset in assets)
    }
    source_files.update({name: replay_files[name] for name in updates})
    Package._require(sum(entry["size"] for entry in source_files.values()) <= limit,
                     "mixed candidate exceeds package byte budget")
    with tempfile.TemporaryDirectory(dir=store, prefix=".stage-") as directory:
        raw, candidate = Path(directory) / "raw", Path(directory) / "candidate"
        for name in source_files:
            destination = raw / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile((replay if name in updates else source) / name, destination)
        manifest = Source.create_source_package(
            raw, candidate, expected_source_inventory_sha256=Package.digest(source_files),
            protected_source_files=Mixed.describe_checkpoint(raw)["unclassified_source_files"],
            capabilities=parent["capabilities"], replay_pins=parent["replay_pins"],
            evaluation_pins=parent["evaluation_pins"], protected_assets=assets,
            max_source_bytes=limit, max_package_bytes=limit,
        )
        Package._require(manifest["continuation"] == receipt["continuation"],
                         "mixed candidate continuation differs from replay")
        candidate_id = manifest["package_id"]
        staged = dict(source_package_id=source_id, candidate_package_id=candidate_id,
                      browser_job_sha256=receipt["browser_job_sha256"],
                      exact_state_inventory_sha256=receipt["exact_state_inventory_sha256"])
        with _locked(store):
            target = store / candidate_id
            if target.exists() or target.is_symlink():
                Source.check_source_package(_version(store, candidate_id), candidate_id, max_package_bytes=limit)
            else:
                candidate.rename(target)
            _write(store / f"{candidate_id}.replay.json", staged)
    return receipt | {"candidate_package_id": candidate_id, "staging_sha256": Package.digest(staged)}


def promote(store, evaluation, *, expected_evaluation_sha256, max_package_bytes=64 << 20):
    """Select a staged version using the operator's externally pinned judge receipt."""
    store = Path(store)
    Package._require(Package.digest(evaluation) == expected_evaluation_sha256 and evaluation.get("approved") is True,
                     "mixed promotion requires a pinned, approved evaluation")
    with _locked(store):
        current = _selection(store)["current"]
        candidate = evaluation["candidate_package_id"]
        Package._require(evaluation.get("source_package_id") == current and candidate != current,
                         "mixed promotion evaluation is stale")
        target = _version(store, candidate)
        record = store / f"{candidate}.replay.json"
        Package._require(record.is_file(), "mixed candidate has no verified staging record")
        staged = Mixed._object(record.read_bytes())
        Package._require(staged.get("source_package_id") == current and staged.get("candidate_package_id") == candidate
                         and Package.digest(staged) == evaluation.get("staging_sha256"),
                         "mixed promotion evaluation differs from verified staging")
        parent = Source.check_source_package(_version(store, current), current, max_package_bytes=max_package_bytes)
        manifest = Source.check_source_package(target, candidate, max_package_bytes=max_package_bytes)
        Package._require(evaluation.get("evaluation_pins") == parent["evaluation_pins"] == manifest["evaluation_pins"],
                         "mixed promotion evaluation pins differ")
        _write(store / SELECTION, dict(current=candidate, previous=current))
    return candidate


def rollback(store, *, expected_current_id, max_package_bytes=64 << 20):
    """Re-select the previous complete version if the selected version is still current."""
    store = Path(store)
    with _locked(store):
        state = _selection(store)
        previous = state["previous"]
        Package._require(state["current"] == expected_current_id and previous is not None,
                         "mixed rollback is stale or has no previous version")
        Source.check_source_package(_version(store, previous), previous, max_package_bytes=max_package_bytes)
        _write(store / SELECTION, dict(current=previous, previous=None))
    return previous
