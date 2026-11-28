"""Portable protected agent checkpoints at the crowd's host/process boundary.

This is packaging, validation and process orchestration, not a second trainer. Actual
training, format checking and lambda-space merging use crowd.llm_jobs' native tern
programs. Python is needed here for JSON, filesystem copies and process invocation.
The manifest is content addressed, not an authorization signature: callers must pin
its ID, trusted verifier receipts and judge pins outside the trainable package.
"""

import copy
import json
import re
import shutil
import tempfile
import time
from pathlib import Path, PurePosixPath

import numpy as np

from crowd import llm_jobs as J

FORMAT = "tern-agent-package-v1"
JOB_FORMAT = "tern-agent-job-v1"
NATIVE_STATE_ABI = "integer-hybrid-full-v1"
MANIFEST = "agent-package.json"
EVIDENCE = ("fixture", "native-replay", "browser-webgpu-native-replay")
SHA = re.compile(r"[0-9a-f]{64}\Z")
INTERFACE_FILES = set(J.RUN_FILES) | {
    "cfg.npy", "sched.npy", "padding.npy", "rot.npy", "descriptor_tokens.npy", "descriptor_spans.npy",
}


def canonical(value):
    def check(v):
        if isinstance(v, dict):
            _require(all(isinstance(k, str) for k in v), "JSON keys must be strings")
            for x in v.values():
                check(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                check(x)
        else:
            _require(v is None or type(v) in (str, bool) or type(v) is int and abs(v) <= 2**53 - 1,
                     "contract JSON requires browser-safe integers (no floats)")
    check(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def digest(value):
    return J.sha256_bytes(canonical(value))


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _relative(name):
    _require(isinstance(name, str) and name and "\\" not in name, "invalid relative asset name")
    p = PurePosixPath(name)
    _require(not p.is_absolute() and all(x not in ("", ".", "..") for x in name.split("/"))
             and not any(ord(c) < 33 for c in name), f"invalid relative asset name: {name!r}")
    return name


def _pins(pins):
    _require(isinstance(pins, dict) and pins, "nonempty externally pinned hashes required")
    _require(all(isinstance(k, str) and isinstance(v, str) and SHA.fullmatch(v)
                 for k, v in pins.items()), "pins must be SHA-256 hashes")


def _disjoint(a, b):
    a, b = Path(a).resolve(), Path(b).resolve()
    _require(a != b and a not in b.parents and b not in a.parents, "source and destination must be disjoint")


def _capability_assets(capabilities):
    """Constrain declared asset resolution, never vocabulary or historical text."""
    _require(not {"native_descriptor", "signed_advertisements", "package_id", "checkpoint_sha256"} & capabilities.keys(),
             "dynamic checkpoint/package advertisements must stay outside package capabilities")
    for key in ("external_actor_target_abi_sha256", "external_actor_abi_sha256"):
        value = capabilities.get(key)
        _require(value is None or isinstance(value, str) and SHA.fullmatch(value), "invalid external actor ABI hash")
    for name in capabilities.get("asset_paths", []):
        _relative(name)
    for name, pin in capabilities.get("asset_pins", {}).items():
        _relative(name)
        _require(isinstance(pin, str) and SHA.fullmatch(pin), "invalid capability asset hash")


def _mutable_name(name):
    _require("/" not in _relative(name) and name.endswith(".npy") and name not in INTERFACE_FILES,
             f"interface/config/circuit metadata cannot be mutable: {name}")


def _files(directory, *, package=False):
    directory = Path(directory)
    out = {}
    for p in sorted(directory.rglob("*")):
        _require(not p.is_symlink(), f"package contains a symlink: {p.name}")
        _require(p.is_file() or p.is_dir(), "nonregular asset in package/dataset/update")
        if p.is_file():
            name = _relative(p.relative_to(directory).as_posix())
            if not package or name != MANIFEST:
                out[name] = {"size": p.stat().st_size, "sha256": J.file_sha(p)}
    return out


def _write_manifest(directory, body):
    body = copy.deepcopy(body)
    body.pop("package_id", None)
    body["package_id"] = digest(body)
    J.write_new(Path(directory) / MANIFEST, canonical(body) + b"\n")
    return body


def _require_legacy_runtime(directory):
    """full-v1 has no current-state binding for the newer Session2 runtime."""
    directory = Path(directory)
    schema = directory / "tools.json"
    metadata = json.loads(schema.read_text()) if schema.is_file() else {}
    _require(not metadata.get("native_runtime")
             and not any((directory / name).exists() for name in ("native_binding.json", "BOUND.sha256")),
             "Session2/bound native checkpoints require a separately qualified bound training package; "
             "full-v1 cannot preserve or revalidate their runtime binding")


def create_package(checkpoint, out, *, learned, optimizer, capabilities, replay_pins, evaluation_pins,
                   protected_assets=None):
    """Copy a checkpoint and every fixed circuit into a self-contained package.

    All files default to protected. The caller explicitly names the learned and
    optimizer files; they must be flat native trainer files. Symlinked weights are
    copied, never linked. Run metadata is copied from STEP's parent when necessary.
    tools.json's borrowed circuit directories are materialized as relative dirs.
    protected_assets maps relative package destinations to explicit source files
    or dirs (e.g. exported artifacts and compiled result projections outside the
    checkpoint). These are always copied and protected. The trusted publisher,
    not a donor, chooses these roles and pins.
    """
    _require_legacy_runtime(checkpoint)
    return _create_package(checkpoint, out, learned=learned, optimizer=optimizer, capabilities=capabilities,
                           replay_pins=replay_pins, evaluation_pins=evaluation_pins,
                           protected_assets=protected_assets)


def _create_package(checkpoint, out, *, learned, optimizer, capabilities, replay_pins, evaluation_pins,
                    protected_assets=None, session_binding=None):
    """Shared file materialization; public entrypoints validate their own profile."""
    checkpoint, out = Path(checkpoint), Path(out)
    _require(not out.exists(), "package output already exists")
    _disjoint(checkpoint, out)
    _pins(replay_pins)
    _pins(evaluation_pins)
    _require(isinstance(capabilities, dict) and capabilities.get("abi_version"), "versioned actor ABI required")
    _capability_assets(capabilities)
    learned, optimizer = set(learned), set(optimizer)
    _require(learned and not learned & optimizer, "nonempty disjoint mutable roles required")
    for n in learned | optimizer:
        _mutable_name(n)
    out.mkdir(parents=True)
    try:
        # copytree follows symlinks, deliberately materializing borrowed circuit files.
        shutil.copytree(checkpoint, out, dirs_exist_ok=True)
        for n in set(J.RUN_FILES) | {"tokenizer.json", "sched.npy"}:
            if not (out / n).exists() and (checkpoint.parent / n).is_file():
                shutil.copyfile(checkpoint.parent / n, out / n)
        tj = out / "tools.json"
        _require(not (out / "native_bundle.json").exists() or tj.exists(), "borrowed native bundle lacks tool schema")
        if tj.exists():
            from tfs.tools import weight_source
            tools = json.loads(tj.read_text())
            weights = weight_source(checkpoint, tools)
            # Native trainer saves the actor schema but does not duplicate the
            # discovery token tables on every checkpoint. Recover those fixed
            # tables from the same resolved source, without loading any tensors.
            if not (out / "actor_descriptors").exists() and (weights / "actor_descriptors").is_dir():
                shutil.copytree(weights / "actor_descriptors", out / "actor_descriptors")
            for i, tool in enumerate(tools["tools"]):
                name = tool["dir"]
                # Even a source absolute path is consumed now, never shipped to peers.
                source = Path(name) if Path(name).is_absolute() else weights / _relative(name)
                dest = f"circuits/{i}" if Path(name).is_absolute() else name
                if Path(name).is_absolute():
                    _require(not (out / dest).exists(), "external circuit destination collides with checkpoint")
                    shutil.copytree(source, out / dest)
                elif weights != checkpoint.resolve():
                    if (out / dest).exists():
                        shutil.rmtree(out / dest)
                    shutil.copytree(source, out / dest)
                elif not (out / dest).exists():
                    shutil.copytree(source, out / dest)
                tool["dir"] = dest
            tj.write_bytes(canonical(tools) + b"\n")
        # The circuits are now local. Keeping the runtime borrowing pointer would
        # cause Toolset.load to resolve the old machine's source again.
        (out / "native_bundle.json").unlink(missing_ok=True)
        for dest, source in (protected_assets or {}).items():
            _relative(dest)
            _require(not any(n == dest or n.startswith(dest + "/") for n in learned | optimizer),
                     "explicit protected assets cannot be assigned mutable roles")
            _require(not (out / dest).exists(), "protected asset destination collision")
            source = Path(source)
            _disjoint(source, out)
            (out / dest).parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.copytree(source, out / dest)
            else:
                shutil.copyfile(source, out / dest)
        (out / MANIFEST).unlink(missing_ok=True)
        if session_binding is not None:
            from crowd import agent_session2 as S
            S.write_binding(out, session_binding)
        files = _files(out, package=True)
        _require(learned | optimizer <= files.keys(), "declared mutable file is missing")
        _require("tokenizer.json" in files and "cfg.npy" in files, "tokenizer and cfg must be packaged")
        for n, entry in files.items():
            entry["role"] = "learned" if n in learned else "optimizer" if n in optimizer else "protected"
        body = dict(format=FORMAT, training_state_abi=NATIVE_STATE_ABI, files=files,
                    vocab_size=int(np.load(out / "cfg.npy", allow_pickle=False)[0]), capabilities=capabilities,
                    replay_pins=replay_pins, evaluation_pins=evaluation_pins)
        if session_binding is not None:
            body.update(format=S.FORMAT, training_state_abi=S.STATE_ABI)
        result = _write_manifest(out, body)
        check_package(out, result["package_id"])
        return result
    except Exception:
        shutil.rmtree(out)
        raise


def check_package(directory, expected_id=None):
    """Validate every byte and role; expected_id must come from the trusted coordinator."""
    directory = Path(directory)
    _require(not (directory / MANIFEST).is_symlink(), "manifest is a symlink")
    m = json.loads((directory / MANIFEST).read_text())
    from crowd import agent_session2 as S
    bound = m.get("format") == S.FORMAT
    if not bound:
        _require_legacy_runtime(directory)
    body = {k: v for k, v in m.items() if k != "package_id"}
    _require(m.get("format") in (FORMAT, S.FORMAT) and m.get("package_id") == digest(body), "invalid package identity/format")
    _require(m.get("training_state_abi") == (S.STATE_ABI if bound else NATIVE_STATE_ABI), "unsupported training-state ABI")
    _require(expected_id is None or m["package_id"] == expected_id, "unexpected package ID")
    _pins(m["replay_pins"])
    _pins(m["evaluation_pins"])
    _require(m["capabilities"].get("abi_version"), "versioned actor ABI required")
    _capability_assets(m["capabilities"])
    actual = _files(directory, package=True)
    _require(actual.keys() == m["files"].keys(), "package file inventory changed")
    for n, entry in m["files"].items():
        _relative(n)
        _require(entry.get("role") in ("learned", "optimizer", "protected"), "invalid file role")
        _require({k: entry[k] for k in ("size", "sha256")} == actual[n], f"package file hash mismatch: {n}")
        if entry["role"] != "protected":
            _mutable_name(n)
    for n in ("tokenizer.json", "cfg.npy", "tools.json"):
        if n in m["files"]:
            _require(m["files"][n]["role"] == "protected", f"{n} must be protected")
    _require("tokenizer.json" in actual and "cfg.npy" in actual, "missing tokenizer/cfg")
    _require("native_bundle.json" not in actual, "portable package retains borrowed native bundle pointer")
    for path in m["capabilities"].get("asset_paths", []):
        assets = [n for n in actual if n == path or n.startswith(path + "/")]
        _require(assets and all(m["files"][n]["role"] == "protected" for n in assets),
                 "capability asset is missing or mutable")
    for path, pin in m["capabilities"].get("asset_pins", {}).items():
        entry = m["files"].get(path, {})
        _require(entry.get("role") == "protected" and entry.get("sha256") == pin,
                 f"capability protected asset pin mismatch: {path}")
    _require(m.get("vocab_size") == int(np.load(directory / "cfg.npy", allow_pickle=False)[0]), "vocabulary size mismatch")
    if (directory / "tools.json").exists():
        for t in json.loads((directory / "tools.json").read_text())["tools"]:
            d = _relative(t["dir"])
            assets = [n for n in actual if n.startswith(d + "/")]
            _require(assets and all(m["files"][n]["role"] == "protected" for n in assets),
                     "circuit assets must exist and be protected")
    if bound:
        S.validate_binding(directory, m)
    return m


def select_curriculum(records, receipts, package, *, verifier_pins, receipt_verifier=None, required_languages=()):
    """Select verified *materialized token conversations*, preserving source splits.

    Receipts are supplied by the trusted verifier, keyed by digest(record), not
    taken from an actor's claim or transport signature. receipt_verifier is the
    trusted caller's signature/log verification or deterministic replay callback;
    knowing a verifier's source hash alone cannot authenticate a receipt. No
    evidence class is promoted: a fixture receipt remains a fixture in the job.
    """
    _pins(verifier_pins)
    selected, run_splits, seen = [], {}, set()
    tokenizer = package["files"]["tokenizer.json"]["sha256"]
    abi = digest(package["capabilities"])
    for record in records:
        rid = digest(record)
        receipt = receipts.get(rid)
        _require(receipt is not None and receipt.get("record_sha256") == rid, "trace lacks a trusted receipt")
        _require(receipt.get("verifier_sha256") in verifier_pins.values(), "unpinned trace verifier")
        _require(callable(receipt_verifier) and receipt_verifier(record, receipt, package) is True,
                 "trace receipt has not been authenticated or replayed")
        _require(receipt.get("evidence_class") in EVIDENCE, "unknown evidence class")
        _require(record.get("package_id") == package["package_id"] and receipt.get("package_id") == package["package_id"],
                 "trace receipt is for another package/checkpoint")
        _require(record.get("tokenizer_sha256") == tokenizer and record.get("abi_sha256") == abi,
                 "trace tokenizer/actor ABI mismatch")
        ids, origins, mask = record.get("token_ids"), record.get("origins"), record.get("loss_mask")
        _require(isinstance(ids, list) and ids and isinstance(origins, list) and isinstance(mask, list)
                 and len(ids) == len(origins) == len(mask), "unmaterialized trace or token/mask length mismatch")
        _require(all(type(t) is int and 0 <= t < package["vocab_size"] for t in ids), "invalid token ID")
        _require(all(o in ("policy", "runtime", "prompt") for o in origins), "unknown token origin")
        _require(all(type(x) is int and x == int(o == "policy") for x, o in zip(mask, origins)),
                 "forced responses must be masked; policy actions must be supervised")
        _require(any(mask), "trace has no supervised policy action")
        _require(record.get("split") in ("train", "valid"), "missing split or heldout test trace in curriculum")
        _require(record.get("language") and record.get("run_id") and record.get("trace_id")
                 and isinstance(record.get("split_provenance_sha256"), str)
                 and SHA.fullmatch(record["split_provenance_sha256"]), "missing trace/split provenance")
        _require(record["trace_id"] not in seen, "duplicate trace")
        seen.add(record["trace_id"])
        split = run_splits.setdefault(record["run_id"], record["split"])
        _require(split == record["split"], "actor/run split leakage")
        selected.append({"record": copy.deepcopy(record), "receipt": copy.deepcopy(receipt)})
    _require(selected and any(x["record"]["split"] == "train" for x in selected), "empty training curriculum")
    for language in required_languages:
        for split in ("train", "valid"):
            _require(any(x["record"]["language"] == language and x["record"]["split"] == split
                         for x in selected), f"missing language retention replay: {language}/{split}")
    return dict(format="tern-agent-curriculum-v1", package_id=package["package_id"],
                vocab_size=package["vocab_size"], tokenizer_sha256=tokenizer, abi_sha256=abi, examples=selected)


def prepare_job_data(tool, curriculum, out, *, steps, seq, seed, whole_contexts=False):
    """Serialize selected SFT through the existing writer and native jobdata tool.

    Existing tfs.data writers preserve wide token IDs; crowd_llm_tool selects
    the windows and copies the masks. Heldout test conversations never enter a
    donor package. Only file serialization lives here, not a training algorithm.
    """
    from tfs.data import write_tokens
    out = Path(out)
    _require(not out.exists(), "job dataset output exists")
    docs = {"train": [], "valid": []}
    for x in curriculum["examples"]:
        r = x["record"]
        _require(r["split"] in docs, "heldout trace in donor data")
        docs[r["split"]].append((r["token_ids"], r["loss_mask"]))
    _require(all(docs.values()), "both training and retention validation replay required")
    try:
        with tempfile.TemporaryDirectory(prefix="agent-curriculum-") as temp:
            corpus = Path(temp) / "corpus"
            for split in ("train", "valid"):
                ids, mask, spans = [], [], []
                for tokens, loss in docs[split]:
                    spans.append([len(ids), len(tokens)])
                    ids.extend([*tokens, 0])
                    mask.extend([*loss, 0])
                write_tokens(corpus / f"{split}.bin", ids, vocabulary=curriculum["vocab_size"])
                np.asarray(mask, np.uint8).tofile(corpus / f"{split}.mask.bin")
                if whole_contexts:
                    np.save(corpus / f"{split}.spans.npy", np.asarray(spans, np.int64))
            if whole_contexts:
                J.run([tool, "jobcontexts", corpus / "train.bin", corpus / "train.spans.npy",
                       out, steps, seq, seed, corpus / "valid.bin", corpus / "valid.spans.npy"], threads=1)
                (out / "windows.txt").write_text(f"curriculum:{digest(curriculum)} whole-context-v1 {seed}\n")
            else:
                J.run([tool, "jobdata", corpus / "train.bin", out, steps, seq, seed,
                       corpus / "valid.bin", seq], threads=1)
        # jobdata records its input path; replace that path with its content ID so
        # the shipped data contains no dependency on the coordinator's temp dir.
        windows = (out / "windows.txt").read_text().split()
        windows[0] = "curriculum:" + digest(curriculum)
        (out / "windows.txt").write_text(" ".join(windows) + "\n")
        (out / "curriculum.json").write_bytes(canonical(curriculum) + b"\n")
    except Exception:
        if out.exists():
            shutil.rmtree(out)
        raise
    return digest(curriculum)


def _check_dataset(directory, steps, seq, vocab):
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text())
    _require(meta.get("dtype") == "uint32", "native job data must use uint32 tokens")
    starts = np.load(directory / "starts.npy", allow_pickle=False)
    _require(starts.dtype == np.dtype("int64") and starts.shape == (steps,)
             and np.array_equal(starts, np.arange(steps) * (seq + 1)), "invalid native job starts")
    for split, count in (("train", steps * (seq + 1)), ("valid", seq + 1)):
        raw = (directory / f"{split}.bin").read_bytes()
        _require(len(raw) == count * 4, f"invalid {split} token data size")
        ids = np.frombuffer(raw, "<u4")
        mask = np.fromfile(directory / f"{split}.mask.bin", np.uint8)
        _require(mask.size == count and np.isin(mask, [0, 1]).all(), f"invalid {split} force mask")
        _require(ids.max() < vocab, f"out of vocabulary {split} tokens")


def make_job(package_dir, dataset_dir, *, job_id, steps, seq, seed, expires_at, curriculum_sha256,
             opts=J.DEFAULT_OPTS, verification_schedule="inline", replay_device="cpu", upload_chunk_bytes=0):
    """A bounded full-weight native crowd job; no worker-supplied trainer arguments."""
    m = check_package(package_dir)
    _check_native_roles(package_dir, m)
    _require(type(steps) is int and steps > 0 and type(seq) is int and seq > 0, "invalid job budget")
    _require(steps * (seq + 1) <= 1048576, "job dataset budget exceeded")
    _require(type(seed) is int and isinstance(job_id, str) and job_id, "invalid job identity/seed")
    _require(verification_schedule in ("inline", "staged"), "unsupported verification schedule")
    _require(replay_device in ("cpu", "gpu"), "unsupported native replay device")
    _require(type(upload_chunk_bytes) is int and 0 <= upload_chunk_bytes <= 16 << 20, "invalid upload chunk budget")
    _require(type(expires_at) is int and expires_at > 0, "integer expiry required")
    _require(SHA.fullmatch(curriculum_sha256), "missing curriculum hash")
    files = _files(dataset_dir)
    _require({"train.bin", "valid.bin", "train.mask.bin", "valid.mask.bin", "starts.npy", "curriculum.json"}
             <= files.keys(), "masked native crowd dataset is incomplete")
    curriculum = json.loads((Path(dataset_dir) / "curriculum.json").read_text())
    _require(digest(curriculum) == curriculum_sha256 and curriculum["package_id"] == m["package_id"],
             "dataset curriculum/base mismatch")
    _require(all("/" not in n for n in files), "native job dataset must be flat")
    _check_dataset(dataset_dir, steps, seq, m["vocab_size"])
    # This allowlist is intentionally narrow. Options that alter paths, architecture,
    # masks, trainable state, or optimizer resume semantics belong in a new contract.
    allowed = {"etrit", "mixed", "dlen", "dblock", "mask_id", "lr", "egamma", "gamma",
               "attn", "attn_chunk", "layer_recompute"}
    seen_options = set()
    for option in opts.split():
        key, sep, value = option.partition("=")
        valid_value = value in ("stored", "recompute") if key == "attn" else bool(re.fullmatch(r"[0-9]+", value))
        _require(sep and key in allowed and valid_value, "unsafe/unpinned trainer option")
        _require(key not in seen_options, "duplicate trainer option")
        seen_options.add(key)
        if key == "etrit":
            _require(value in ("0", "1"), "unsupported embedding optimizer mode")
        if key == "layer_recompute":
            _require(value in ("0", "1"), "unsupported layer recomputation mode")
        if key == "attn_chunk":
            _require(int(value) <= 32768, "attention chunk exceeds trainer bound")
    etrit = "etrit=1" in opts.split()
    _require(etrit == ("E.tacc.npy" in m["files"]), "trit embedding optimizer ABI/options mismatch")
    from crowd import agent_session2 as S
    if m["format"] == S.FORMAT:
        _require("mixed=0" in opts.split(), "Session2 policy tapes require explicit autoregressive mixed=0")
    body = dict(format=JOB_FORMAT, training_state_abi=m["training_state_abi"], job_id=job_id, package_id=m["package_id"], dataset=files,
                dataset_sha256=digest(files), curriculum_sha256=curriculum_sha256,
                capabilities_sha256=digest(m["capabilities"]), replay_pins=m["replay_pins"],
                evaluation_pins=m["evaluation_pins"], steps=steps, seq=seq, seed=seed,
                expires_at=expires_at, opts=opts,
                allowed_files=sorted(n for n, e in m["files"].items() if e["role"] != "protected"))
    if verification_schedule == "staged":
        body["verification_schedule"] = "staged"
    if replay_device != "cpu":
        body["replay_device"] = replay_device
    if upload_chunk_bytes:
        body["upload_chunk_bytes"] = upload_chunk_bytes
    body["job_sha256"] = digest(body)
    return body


def validate_job(job, package_dir, dataset_dir, *, opted_in, expected_job_sha256, current_package_id, now=None):
    """Worker preflight. Consent, hashes and the current base are all mandatory."""
    _require(opted_in is True, "donor must explicitly opt in")
    body = {k: v for k, v in job.items() if k != "job_sha256"}
    _require(job.get("format") == JOB_FORMAT and digest(body) == expected_job_sha256 == job.get("job_sha256"),
             "job hash/format mismatch")
    m = check_package(package_dir, current_package_id)
    _require(job.get("training_state_abi") == m["training_state_abi"], "training-state ABI mismatch")
    _require(job.get("verification_schedule", "inline") in ("inline", "staged"), "unsupported verification schedule")
    _require(job.get("replay_device", "cpu") in ("cpu", "gpu"), "unsupported native replay device")
    chunk = job.get("upload_chunk_bytes", 0)
    _require(type(chunk) is int and 0 <= chunk <= 16 << 20, "invalid upload chunk budget")
    _check_native_roles(package_dir, m)
    _require(job["package_id"] == current_package_id, "stale package/base")
    _require((time.time() if now is None else now) < job["expires_at"], "expired job")
    _require(_files(dataset_dir) == job["dataset"] and digest(job["dataset"]) == job["dataset_sha256"],
             "dataset hash/format mismatch")
    _check_dataset(dataset_dir, job["steps"], job["seq"], m["vocab_size"])
    _require(job["capabilities_sha256"] == digest(m["capabilities"]) and job["replay_pins"] == m["replay_pins"]
             and job["evaluation_pins"] == m["evaluation_pins"], "protected capability/replay/judge pins changed")
    _require(job["allowed_files"] == sorted(n for n, e in m["files"].items() if e["role"] != "protected"),
             "mutable file allowlist changed")
    return m


def update_provenance(job, update_dir, *, worker_id, opted_in, evidence_class):
    """Upload receipt. Device claims alone never certify a WebGPU run."""
    _require(opted_in is True and worker_id and evidence_class in EVIDENCE, "invalid donor provenance")
    return dict(job_sha256=job["job_sha256"], package_id=job["package_id"],
                dataset_sha256=job["dataset_sha256"], worker_id=worker_id, opted_in=True,
                evidence_class=evidence_class, update_sha256=digest(_files(update_dir)))


def validate_update(job, package_dir, dataset_dir, update_dir, provenance, *, expected_job_sha256,
                    current_package_id, now=None):
    """Reject stale, corrupt, protected or differently shaped donor files before replay."""
    m = validate_job(job, package_dir, dataset_dir, opted_in=provenance.get("opted_in"),
                     expected_job_sha256=expected_job_sha256, current_package_id=current_package_id, now=now)
    _require(provenance.get("worker_id") and provenance.get("evidence_class") in EVIDENCE, "invalid provenance")
    for k in ("job_sha256", "package_id", "dataset_sha256"):
        _require(provenance.get(k) == job[k], f"update provenance mismatch: {k}")
    files = _files(update_dir)
    _require(set(files) == set(job["allowed_files"]), "upload must contain exactly allowed learned/optimizer state")
    _require(provenance.get("update_sha256") == digest(files), "corrupt update")
    for n in files:
        if n.endswith(".npy"):
            a = np.load(Path(package_dir) / n, mmap_mode="r", allow_pickle=False)
            b = np.load(Path(update_dir) / n, mmap_mode="r", allow_pickle=False)
            _require(a.dtype == b.dtype and a.shape == b.shape and a.dtype.kind in "iu", f"mutable format changed: {n}")
        else:
            _require(files[n] == {k: m["files"][n][k] for k in ("size", "sha256")},
                     "only numeric learned/optimizer state may change")
    return m


def _check_native_roles(directory, manifest):
    """The full-weight trainer must not train a publisher-protected hybrid tensor."""
    from grow import core as G
    from tern import intref_hybrid as H
    cfg = G.load_cfg(directory)
    from crowd import agent_session2 as S
    _require(manifest.get("training_state_abi") in (NATIVE_STATE_ABI, S.STATE_ABI), "unsupported native training-state ABI")
    _require(not any(n.startswith("latent/") for n in manifest["files"]),
             "latent parameter/optimizer state requires a separately versioned donor serializer")
    _require("lora.npy" not in manifest["files"],
             "LoRA state requires a separately versioned donor serializer; the trainer auto-detects adapters")
    parameters = {n + ".npy" for n in H.gain_names(cfg)}
    bases = list(H.gain_names(cfg))
    for n, _, _ in H.mat_names(cfg):
        parameters.update((n + ".npy", n + ".e.npy"))
        bases.append(n)
    optimizer = {n + suffix for n in bases for suffix in (".m.npy", ".ct.npy", ".r2hi.npy", ".r2lo.npy")}
    trit = {"E.tacc.npy", "E.tst.npy", "E.tr2hi.npy", "E.tr2lo.npy"}
    if trit & manifest["files"].keys():
        optimizer |= trit
    for n in parameters:
        _require(manifest["files"].get(n, {}).get("role") == "learned", f"full native trainer requires learned tensor: {n}")
    for n in optimizer:
        _require(manifest["files"].get(n, {}).get("role") == "optimizer", f"native optimizer state must be declared: {n}")
    for n, e in manifest["files"].items():
        if e["role"] != "protected":
            expected = parameters if e["role"] == "learned" else optimizer
            _require(n in expected, f"unsupported mutable state for {NATIVE_STATE_ABI}: {n}")


def verify_and_merge(job, package_dir, dataset_dir, update_dir, provenance, out, *, trainer, tool,
                     expected_job_sha256, current_package_id, now=None):
    """Unconditional deterministic native replay, then the existing lambda-space merger.

    This creates a candidate only. A pinned external judge must approve promotion.
    No browser execution is inferred from donor provenance or a native replay match.
    """
    m = validate_update(job, package_dir, dataset_dir, update_dir, provenance,
                        expected_job_sha256=expected_job_sha256, current_package_id=current_package_id, now=now)
    _check_native_roles(package_dir, m)
    out = Path(out)
    _require(not out.exists(), "candidate output exists")
    names = job["allowed_files"]
    _require(job["replay_pins"].get("trainer_sha256") == J.file_sha(trainer)
             and job["replay_pins"].get("tool_sha256") == J.file_sha(tool), "native replay executable pin mismatch")
    with tempfile.TemporaryDirectory(prefix="agent-replay-") as temp:
        temp = Path(temp)
        replay, _ = J.run_job(trainer, temp / "run", package_dir, dataset_dir, job["steps"], job["seq"],
                              job["seed"], job["opts"], threads=1, device=job.get("replay_device", "cpu"))
        replay_files = {n: dict(size=(replay / n).stat().st_size, sha256=J.file_sha(replay / n))
                        for n in names if (replay / n).is_file()}
        _require(replay_files == _files(update_dir) and digest(replay_files) == provenance["update_sha256"],
                 "native replay mismatch")
        # Donors send only mutable tensors. The native check also reads protected
        # serializer settings (E.tset.txt for ternary embeddings). The replay has
        # those settings from the pinned base and its mutable files just matched
        # the upload exactly; never accept settings supplied outside the allowlist.
        J.check(tool, names, package_dir, replay, job["steps"], temp / "names.txt")
        merged = temp / "merged"
        # mean in lambda/master space, reset momentum per crowd job; no trit averaging.
        J.merge(tool, merged, names, package_dir, [replay], momentum="zero", threads=1)
        shutil.copytree(package_dir, out)
        try:
            for n in names:
                shutil.copyfile(merged / n, out / n)
            body = copy.deepcopy(m)
            for n in names:
                body["files"][n].update(size=(out / n).stat().st_size, sha256=J.file_sha(out / n))
            result = _write_manifest(out, body)
            check_package(out, result["package_id"])
        except Exception:
            shutil.rmtree(out)
            raise
    return dict(package_id=result["package_id"], parent_package_id=m["package_id"],
                job_sha256=job["job_sha256"], update_sha256=provenance["update_sha256"],
                replay_files=replay_files, replay_sha256=digest(replay_files), native_replay_verified=True,
                verified_evidence_class="native-replay",
                donor_evidence_class=provenance["evidence_class"], promotion_approved=False,
                capability_revalidation_required=True)


def snapshot(package_dir, destination):
    """A complete, independently copied rollback point (including the manifest)."""
    m = check_package(package_dir)
    _disjoint(package_dir, destination)
    _require(not Path(destination).exists(), "snapshot exists")
    shutil.copytree(package_dir, destination)
    check_package(destination, m["package_id"])
    return m["package_id"]


def restore(saved, destination, *, expected_id):
    """Validate before replacing; restore all bytes, not just mutable model files."""
    check_package(saved, expected_id)
    destination = Path(destination)
    _disjoint(saved, destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="agent-restore-", dir=destination.parent) as t:
        temp = Path(t) / "package"
        shutil.copytree(saved, temp)
        check_package(temp, expected_id)
        old = Path(t) / "previous"
        if destination.exists():
            destination.rename(old)
        try:
            temp.rename(destination)
        except Exception:
            if old.exists():
                old.rename(destination)
            raise
    return check_package(destination, expected_id)


def validate_growth(source, candidate, tokens):
    """Validate an already-grown candidate before it may continue learning.

    Uses grow.core's integer forward and the independent incremental decoder. The
    exact claim covers these supplied probe tokens, plus byte preservation of all
    fixed assets/actor descriptors. It does not certify all inputs or a capacity
    benefit; matched-budget training and the external pinned judge remain required.
    """
    from grow import core as G
    from tern import intref_hybrid_decode as HD

    a, b = check_package(source), check_package(candidate)
    _require(not any(n.startswith("latent/") for n in a["files"] | b["files"]),
             "latent growth requires a separately versioned serializer and recurrence validation")
    _require("lora.npy" not in a["files"] | b["files"],
             "LoRA growth requires adapter-aware serialization and forward validation")
    for key in ("capabilities", "replay_pins", "evaluation_pins"):
        _require(a[key] == b[key], f"growth changed protected {key}")
    structural = {"cfg.npy", "window.npy"}
    protected_a = {n: e for n, e in a["files"].items() if e["role"] == "protected" and n not in structural}
    protected_b = {n: e for n, e in b["files"].items() if e["role"] == "protected" and n not in structural}
    _require(protected_a == protected_b, "growth lost or changed protected assets/schema/token IDs")
    ca, cb = G.load_cfg(source), G.load_cfg(candidate)
    _require(ca.V == cb.V and ca.D0 == cb.D0 and ca.DH == cb.DH and ca.KVQ == cb.KVQ
             and ca.CQ == cb.CQ and ca.DI == cb.DI and ca.NG == cb.NG,
             "growth changed vocabulary or model semantics")
    _require(cb.D >= ca.D and cb.NL >= ca.NL and cb.F >= ca.F and cb.H >= ca.H, "growth shrank capacity")
    _require((cb.D, cb.NL, cb.F, cb.H) != (ca.D, ca.NL, ca.F, ca.H), "growth candidate did not add capacity")
    _require(ca.B == cb.B and ca.T == cb.T, "growth changed batch/context interface")
    raw_a = np.load(Path(source) / "cfg.npy").reshape(-1)
    raw_b = np.load(Path(candidate) / "cfg.npy").reshape(-1)
    _require(np.array_equal(raw_a[G.KNOWN_CFG:], raw_b[G.KNOWN_CFG:]), "growth changed unknown cfg metadata")
    tokens = np.asarray(tokens)
    _require(tokens.ndim == 2 and tokens.size > 0 and tokens.dtype.kind in "iu"
             and tokens.min() >= 0 and tokens.max() < ca.V, "invalid growth probe tokens")
    words_a, groups_a = G.scores(source, tokens)
    words_b, groups_b = G.scores(candidate, tokens)
    expected = words_a.reshape(*tokens.shape, ca.V)
    _require(np.array_equal(expected, words_b.reshape(*tokens.shape, ca.V)),
             "growth changed initial integer logits")
    expected_groups = None
    if ca.NG:
        _require(groups_a is not None and groups_b is not None
                 and np.array_equal(groups_a, groups_b), "growth changed initial group scores")
        expected_groups = groups_a.reshape(*tokens.shape, ca.NG)
    for directory in (source, candidate):
        cfg, par = HD.load_params(str(directory), cfg=G.load_cfg(directory))
        dec = HD.Decoder(cfg, par, rows=tokens.shape[0], tmax=tokens.shape[1],
                         qlevels=HD.qlevels_of(directory), window=HD.window_of(directory))
        rows, group_rows = [], []
        for i in range(tokens.shape[1]):
            rows.append(dec.step(tokens[:, i]))
            if ca.NG:
                group_rows.append(dec.gl.copy())
        got = np.stack(rows, axis=1)
        _require(np.array_equal(expected, got), "growth decoder probe differs from integer forward")
        if ca.NG:
            _require(np.array_equal(expected_groups, np.stack(group_rows, axis=1)),
                     "growth decoder group scores differ from integer forward")
    return dict(source_package_id=a["package_id"], candidate_package_id=b["package_id"],
                probe_sha256=J.sha256_bytes(tokens.astype("<u4").tobytes()), probe_tokens=int(tokens.size),
                protected_assets_preserved=True, exact_initial_probe=True,
                grouped_scores_checked=bool(ca.NG), capacity_benefit_measured=False)
