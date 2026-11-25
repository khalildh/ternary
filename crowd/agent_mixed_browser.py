"""Browser staging and protected comparison for the mixed-v4 native job ABI."""
import copy
from pathlib import Path

import numpy as np

from crowd import agent_joint_contract as Joint
from crowd import agent_joint_package as Archive
from crowd import agent_mixed_contract as Mixed
from crowd import agent_mixed_data as Data
from crowd import agent_mixed_jobs as Native
from crowd import agent_mixed_package as Source
from crowd import agent_package as Package

FORMAT = "tern-agent-mixed-browser-mechanics-job-v1"
EXECUTOR = "wasm64-webgpu-mixed-v4-experimental-v1"
UPDATE_FORMAT = "tern-agent-mixed-browser-update-v1"
ARTIFACTS = {"latent_mixed_train.js", "latent_mixed_train.wasm", "kernels.wgsl"}
PROVENANCE = {"policy.json", "native_bundle.json"}
FIELDS = {
    "format", "executor_profile", "training_state_abi", "gradient_counter_profile", "native_job",
    "artifact_files", "artifact_inventory_sha256", "max_artifact_bytes", "qualification",
    "browser_execution_enabled", "donor_admission", "browser_job_sha256",
}


def _artifacts(directory, expected_sha256, byte_limit):
    Mixed._pin(expected_sha256)
    Archive._size_bound([directory], byte_limit)
    files = Package._files(directory)
    Package._require(set(files) == ARTIFACTS and all(item["size"] > 0 for item in files.values()),
                     "mixed browser glue, module and WGSL are required")
    Package._require(Package.digest(files) == expected_sha256, "mixed browser artifact bytes differ")
    return files


def _job_body(native_job, files, artifact_pin, byte_limit):
    return dict(format=FORMAT, executor_profile=EXECUTOR, training_state_abi=Mixed.ABI,
                gradient_counter_profile=Mixed.GRADIENT, native_job=copy.deepcopy(native_job),
                artifact_files=files, artifact_inventory_sha256=artifact_pin,
                max_artifact_bytes=byte_limit, qualification="unqualified-browser-mechanics",
                browser_execution_enabled=False, donor_admission=False)


def stage_job(native_job, source, inputs, artifacts, *, expected_native_job_sha256,
              current_package_id, expected_artifact_inventory_sha256, opted_in, max_artifact_bytes=64 << 20):
    """Bind an existing protected native job to an unqualified browser profile."""
    Native.validate_job(native_job, source, inputs, expected_job_sha256=expected_native_job_sha256,
                        current_package_id=current_package_id, opted_in=opted_in)
    files = _artifacts(Path(artifacts), expected_artifact_inventory_sha256, max_artifact_bytes)
    body = _job_body(native_job, files, expected_artifact_inventory_sha256, max_artifact_bytes)
    return body | {"browser_job_sha256": Package.digest(body)}


def _validate_job(job, source, inputs, artifacts, *, expected_browser_job_sha256,
                  expected_native_job_sha256, current_package_id, expected_artifact_inventory_sha256, opted_in):
    Package._require(opted_in is True, "explicit mixed browser opt-in required")
    Package._require(isinstance(job, dict) and set(job) == FIELDS, "mixed browser job fields differ")
    body = {key: value for key, value in job.items() if key != "browser_job_sha256"}
    Package._require(job["browser_job_sha256"] == expected_browser_job_sha256 == Package.digest(body),
                     "mixed browser job pin differs")
    files = _artifacts(artifacts, expected_artifact_inventory_sha256, job["max_artifact_bytes"])
    expected = _job_body(job["native_job"], files, expected_artifact_inventory_sha256, job["max_artifact_bytes"])
    Package._require(Package.canonical(body) == Package.canonical(expected), "mixed browser job scope differs")
    return Native.validate_job(job["native_job"], source, inputs, expected_job_sha256=expected_native_job_sha256,
                               current_package_id=current_package_id, opted_in=opted_in)


def _expected_continuation(logical, parent, steps):
    counts = dict(parent["class_steps"])
    position = parent["next_schedule_position"]
    cursors = list(parent["bucket_cursors"])
    actor_visits = 0
    for _ in range(steps):
        index = logical["order"][position]
        bucket = logical["buckets"][index]
        counts[bucket["class"]] += 1
        actor_visits += bucket["class"] == "actor_phase"
        cursors[index] = (cursors[index] + 1) % bucket["S"]
        position = (position + 1) % len(logical["order"])
    return dict(global_steps=parent["global_steps"] + steps, class_steps=counts,
                next_schedule_position=position, bucket_cursors=cursors,
                latent_offset=parent["latent_offset"], latent_u_steps=parent["latent_u_steps"] + actor_visits,
                embedding_u_steps=parent["embedding_u_steps"] + steps,
                seeds_i64_decimal=parent["seeds_i64_decimal"]), actor_visits


def _inspect_result(directory, source, inputs, native_job, package, *, browser):
    Archive._size_bound([directory], native_job["max_package_bytes"])
    files = Package._files(directory)
    description = Mixed.describe_checkpoint(directory)
    schedule_files = {
        "schedule.json": (inputs / Data.LOGICAL).read_bytes(),
        "schedule.mapping.json": (inputs / Data.MAPPING).read_bytes(),
        "dataset.profile.json": (inputs / Data.PROFILE).read_bytes(),
    }
    for name, raw in schedule_files.items():
        Package._require((directory / name).read_bytes() == raw, "mixed result changed job metadata: " + name)
    required = set(description["headers"]) | Mixed.STATIC_FILES | {"policy.json", "E.tset.txt"}
    required |= {"latent/" + name for name in Archive.LATENT_ROLES}
    protected = {name for name, entry in package["files"].items() if entry["role"] == "protected"}
    Package._require(required <= files.keys() <= required | protected | PROVENANCE,
                     "mixed result has missing or unexpected serialized members")
    for name in protected & files.keys():
        if name in schedule_files or name in {"schedule.mapping.pin", "policy.json"}:
            continue
        original = package["files"][name]
        if name in {"cfg.npy", "groups.npy", "padding.npy", "E.e.npy", "policy.seeds.npy",
                    "bucket.order.npy", "bucket.profiles.npy", "bucket.classes.npy", "latent/lat.e.npy", "latent/lat.g.npy"}:
            # The serializer regenerates these NPY headers. Preserve the parent
            # file at intake and compare its typed values with the emitted copy.
            left = np.load(source / name, allow_pickle=False, mmap_mode="r")
            right = np.load(directory / name, allow_pickle=False, mmap_mode="r")
            Package._require(left.dtype == right.dtype and np.array_equal(left, right),
                             "mixed result changed protected values: " + name)
        else:
            Package._require(files[name] == {key: original[key] for key in ("size", "sha256")},
                             "mixed result changed protected bytes: " + name)
    Package._require(Source._profile(directory, description) == package["profile"],
                     "mixed result changed the training profile")
    continuation = Source._continuation(directory, description)
    logical = Mixed.validate_logical(schedule_files["schedule.json"],
                                    expected_sha256=native_job["inputs"]["logical_schedule_sha256"])
    expected, actor_visits = _expected_continuation(logical, package["continuation"], native_job["steps"])
    Package._require(all(continuation[key] == value for key, value in expected.items()),
                     "mixed result counters or schedule cursors differ")
    Package._require(continuation["base_rule_domains"]["E"] == package["continuation"]["base_rule_domains"]["E"],
                     "mixed result changed unused embedding SRM")
    if actor_visits == 0:
        for member in Archive.LATENT_ROLES:
            name = "latent/" + member
            original = package["files"][name]
            Package._require(files[name] == {key: original[key] for key in ("size", "sha256")},
                             "K0 visits changed latent bytes: " + name)
    expected_source = "/mixed/source" if browser else str(source.resolve())
    policy = Mixed._object(Joint._text(directory / "policy.json"))
    expected_policy = dict(version=4, kind="experimental_mixed_policy", training_profile=Mixed.ABI,
                           optimizer_restart=False, source=expected_source,
                           source_inventory_sha256=native_job["source_state_inventory_sha256"],
                           benefit="unestablished")
    Package._require(Package.canonical(policy) == Package.canonical(expected_policy),
                     "mixed result policy identity differs")
    if "native_bundle.json" in files:
        bundle = Mixed._object(Joint._text(directory / "native_bundle.json"))
        Package._require(Package.canonical(bundle) == Package.canonical(dict(version=1, tool_weights=expected_source)),
                         "mixed result borrowing locator differs")
    return files, continuation


def _disjoint_paths(*paths):
    paths = tuple(map(Path, paths))
    for index, path in enumerate(paths):
        for other in paths[index + 1:]:
            Package._disjoint(path, other)
    return paths


def _compare(job, package, submitted, checked):
    submitted_files, counters = submitted
    checked_files, replay_counters = checked
    exact = {name: value for name, value in submitted_files.items() if name not in PROVENANCE}
    expected = {name: value for name, value in checked_files.items() if name not in PROVENANCE}
    Package._require(exact == expected and counters == replay_counters,
                     "mixed browser update differs from native replay bytes")
    return dict(browser_job_sha256=job["browser_job_sha256"], native_job_sha256=job["native_job"]["job_sha256"],
                source_package_id=package["package_id"], artifact_inventory_sha256=job["artifact_inventory_sha256"],
                submitted_inventory_sha256=Package.digest(submitted_files), replay_inventory_sha256=Package.digest(checked_files),
                exact_state_inventory_sha256=Package.digest(exact), exact_state_files=len(exact),
                evidence_class=job["native_job"]["receipt"]["evidence_class"], continuation=counters,
                native_replay_executed=False, browser_profile_verified=False, donor_admission=False)


def compare_update(job, source, inputs, artifacts, donor, replay, **trusted):
    """Check a proposed upload against an independently supplied replay directory."""
    source, inputs, artifacts, donor, replay = _disjoint_paths(source, inputs, artifacts, donor, replay)
    package = _validate_job(job, source, inputs, artifacts, **trusted)
    native_job = job["native_job"]
    submitted = _inspect_result(donor, source, inputs, native_job, package, browser=True)
    checked = _inspect_result(replay, source, inputs, native_job, package, browser=False)
    return _compare(job, package, submitted, checked)


def _check_submission(job, files, submission):
    expected = dict(format=UPDATE_FORMAT, browser_job_sha256=job["browser_job_sha256"],
        native_job_sha256=job["native_job"]["job_sha256"], source_package_id=job["native_job"]["source_package_id"],
        artifact_inventory_sha256=job["artifact_inventory_sha256"], submitted_inventory_sha256=Package.digest(files),
        browser_profile_verified=False, donor_admission=False)
    Package._require(Package.canonical(submission) == Package.canonical(expected),
                     "mixed browser submission identity or inventory differs")


def verify_with_native(job, source, inputs, artifacts, donor, replay_out, *, submission, trainer,
                       timeout=120, **trusted):
    """Run the pinned native job on an operator-owned CPU lease and compare.

    Source, data and received files must be immutable snapshots throughout the
    invocation. The receipt attests native replay execution and byte equality.
    Browser runtime qualification and donor admission are separate decisions.
    """
    source, inputs, artifacts, donor, replay_out = _disjoint_paths(source, inputs, artifacts, donor, replay_out)
    package = _validate_job(job, source, inputs, artifacts, **trusted)
    native_job = job["native_job"]
    submitted = _inspect_result(donor, source, inputs, native_job, package, browser=True)
    _check_submission(job, submitted[0], submission)
    replay, execution = Native.execute_native(native_job, source, inputs, replay_out, trainer=trainer,
        expected_job_sha256=trusted["expected_native_job_sha256"], current_package_id=trusted["current_package_id"],
        opted_in=trusted["opted_in"], device="cpu", timeout=timeout)
    Package._require(Package._files(donor) == submitted[0], "mixed browser upload changed during replay")
    checked = _inspect_result(replay, source, inputs, native_job, package, browser=False)
    receipt = _compare(job, package, submitted, checked)
    return replay, receipt | dict(native_replay_executed=True, native_execution=execution)
