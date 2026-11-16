"""Pinned ordinary-M5c Session2 rollout orchestration (no Python model math).

Raw full-vocabulary policy proposals are followed by native admission.
Denied proposals remain MODEL actions for the existing unmasked RL objective.
The native process executes independent attempts sequentially, sharing weights.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

import numpy as np

from tfs.native import file_sha256


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def identity(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        stream.write(json.dumps(value, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def validate_request(request, vocabulary):
    prompt = list(map(int, request["prompt"]))
    span = list(map(int, request["user_span"]))
    if not prompt or prompt[0] != 0 or len(prompt) > 8192:
        raise ValueError("explicit BOS prompt required, at most 8192 positions")
    if any(token < 0 or token >= vocabulary for token in prompt):
        raise ValueError("prompt token out of vocabulary")
    if len(span) != 2 or not 1 <= span[0] <= span[1] <= len(prompt):
        raise ValueError("user_span must be an explicit payload slice, excluding BOS")
    budget, seed, temp = (int(request[k]) for k in ("budget", "seed", "temp_q16"))
    if not 1 <= budget <= 8192 or not 0 <= temp <= 16 * 65536 or not 0 <= seed < 2**31:
        raise ValueError("budget, seed or Q16 temperature out of bounds")
    return dict(prompt=prompt, user_span=span, budget=budget, seed=seed, temp_q16=temp)


def verify_package(package, binding, pins):
    from tfs.session2 import verify_bundle
    from tfs.skill_bind_adapter import verify
    session = pins["session_manifest_sha256"]
    verify_bundle(package / "session", session)
    verify(binding, pins["binding_manifest_sha256"], session)
    path = package / "calls" / "manifest.json"
    if file_sha256(path) != pins["calls_manifest_sha256"]:
        raise ValueError("Calls manifest identity differs")
    calls = json.loads(path.read_text())
    if calls["session2_manifest_sha256"] != session:
        raise ValueError("Calls/Session2 identity differs")
    for name, digest in calls["artifacts"].items():
        dependency = (path.parent / name).resolve()
        if path.parent.resolve() not in dependency.parents or file_sha256(dependency) != digest:
            raise ValueError("Calls dependency identity differs: " + name)


def read_attempt(directory, request, vocabulary):
    """Validate native commit marker and return trainer-compatible provenance."""
    contract = np.load(directory / "policy_contract.npy", allow_pickle=False)
    if contract.shape != (2,) or contract.tolist() != [2, 1]:
        raise ValueError("native binary does not declare the full-vocabulary RL contract")
    status = np.load(directory / "status.npy", allow_pickle=False)
    decisions = np.load(directory / "decisions.npy", allow_pickle=False)
    trace = np.load(directory / "trace.npy", allow_pickle=False)
    ledger = np.load(directory / "ledger.npy", allow_pickle=False)
    if status.shape != (8,) or decisions.shape != (int(status[2]), 6) or trace.shape != (int(status[1]), 24):
        raise ValueError("incomplete native attempt")
    code = int(status[0])
    if code not in (0, 1, 3, 4, 5) or len(decisions) > request["budget"]:
        raise ValueError("invalid native status/budget")
    if not np.isin(decisions[:, 1:3], [0, 1]).all():
        raise ValueError("invalid source/admission provenance")
    admitted = decisions[:, 2].astype(bool)
    if not np.array_equal(decisions[admitted, :2], trace[:, :2]):
        raise ValueError("decision/native execution trace differs")
    if int(status[3]) != int((decisions[:, 1] == 0).sum()) or int(status[4]) != int((decisions[:, 1] == 1).sum()):
        raise ValueError("native provenance counters differ")
    if (~admitted).any() and (code != 3 or admitted[-1] or not admitted[:-1].all() or decisions[-1, 1] != 0):
        raise ValueError("rejected action must be the final unexecuted MODEL proposal")
    if code == 1 and (not len(trace) or decisions[-1, 0] != 4 or decisions[-1, 1] != 0
                      or not admitted.all() or trace[-1, 19] >= 0 or trace[-1, 18] != 0 or trace[-1, 22] != 0):
        raise ValueError("completion requires idle MODEL END4 without pending force")
    masks = []
    for i in range(int(status[7])):
        path = directory / f"mask_{i}.npy"
        mask = np.load(path, allow_pickle=False)
        # The compiled composition adds independent deny contributions. Its
        # admission predicate is nonzero, so overlapping restrictions can be 2
        # (or larger). Preserve the raw counts and their evidence hashes.
        # The native writer explicitly serializes int8; negative values would
        # indicate invalid counts or overflow, not an allowed token.
        if mask.shape != (vocabulary,) or mask.dtype != np.int8 or np.any(mask < 0):
            raise ValueError("invalid native deny mask")
        masks.append(mask)
    for token, role, accepted, mask_id, _, _ in decisions:
        if role == 0:
            if not 0 <= mask_id < len(masks):
                raise ValueError("MODEL decision missing actual native mask")
            denied = token < 0 or token >= vocabulary or masks[mask_id][token] != 0
            if bool(accepted) == bool(denied):
                raise ValueError("native admission disagrees with recorded mask")
        elif mask_id != -1 or not accepted:
            raise ValueError("forced events cannot be policy decisions")
    files = {p.name: file_sha256(p) for p in sorted(directory.glob("*.npy"))}
    return dict(prompt=request["prompt"], reply=decisions[:, 0].tolist(),
                written=(decisions[:, 1] == 0).tolist(), invalid=code in (3, 4, 5),
                stopped=code == 1, status=code, status_name={0:"budget",1:"completion",3:"native_denial",4:"cache_full",5:"history_capacity"}[code],
                policy_mode="raw_full_vocabulary", objective="unmasked_decoder_policy",
                constrained_sampling=False, decision_logprob=None,
                executed=admitted.tolist(), trace=str(directory / "trace.npy"),
                ledger=str(directory / "ledger.npy"), decisions=str(directory / "decisions.npy"),
                mask_files=[str(directory / f"mask_{i}.npy") for i in range(len(masks))],
                timing=np.load(directory / "timing.npy").tolist(), native_status=status.tolist(),
                output_sha256=files)


class NativeRollouts:
    def __init__(self, checkpoint, package, binding, binary, output, pins, *,
                 environment=None, timeout=900, runner=None):
        self.checkpoint, self.package, self.binding, self.binary, self.output = map(
            lambda p: Path(p).resolve(), (checkpoint, package, binding, binary, output))
        self.environment = {k: v for k, v in os.environ.items() if k.startswith("TERN_")} | dict(environment or {})
        self.timeout, self.runner = timeout, runner
        verify_package(self.package, self.binding, pins)
        self.binder_capacity = int(np.load(self.binding / "bind.npy", mmap_mode="r", allow_pickle=False)[8])
        for name in ("tokenizer", "tools"):
            if file_sha256(self.checkpoint / f"{name}.json") != pins[name + "_sha256"]:
                raise ValueError("model/package metadata differs: " + name)
        config = self.checkpoint / "cfg.npy"
        if not config.exists():
            config = self.checkpoint.parent / "cfg.npy"
        self.vocabulary = int(np.load(config, allow_pickle=False)[0])
        # Include every local checkpoint array plus inherited decoder options.
        files = {str(p): file_sha256(p) for p in sorted(self.checkpoint.glob("*.npy"))}
        for name in ("cfg", "rope", "ropeint", "rope_glob", "window", "qlevels", "codegate", "padding", "groups"):
            for parent in (self.checkpoint.parent, self.checkpoint):
                path = parent / f"{name}.npy"
                if path.exists():
                    files[str(path)] = file_sha256(path)
        self.context = dict(format="native-session2-rollouts-v2", checkpoint=files,
                            package_pins=json.loads(canonical(pins)), binary_sha256=file_sha256(self.binary),
                            policy_mode="raw_full_vocabulary", pbits=15,
                            environment=self.environment, driver="ordinary_m5c")
        self.output.mkdir(parents=True, exist_ok=True)

    def sample_group(self, prompt, user_span, budget, seeds, temp_q16=65536):
        return self.rollout([dict(prompt=prompt, user_span=user_span, budget=budget,
                                 seed=seed, temp_q16=temp_q16) for seed in seeds])

    def rollout(self, requests):
        requests = [validate_request(r, self.vocabulary) for r in requests]
        if not 1 <= len(requests) <= 256:
            raise ValueError("one to 256 attempts per invocation")
        if any(r["user_span"][1] - r["user_span"][0] + 3 > self.binder_capacity for r in requests):
            raise ValueError("user payload exceeds private binder history before generation")
        specification = dict(context=self.context, requests=requests)
        directory = self.output / identity(specification)
        directory.mkdir(exist_ok=True)
        manifest = directory / "request.json"
        if manifest.exists() and json.loads(manifest.read_text()) != specification:
            raise ValueError("resume identity differs")
        atomic_json(manifest, specification)
        pending, results = [], [None] * len(requests)
        for i, request in enumerate(requests):
            attempt = directory / f"attempt_{i}"
            complete = attempt / "result.json"
            if complete.exists():
                result = json.loads(complete.read_text())
                if any(file_sha256(attempt / name) != digest for name, digest in result["output_sha256"].items()):
                    raise ValueError("completed rollout payload changed")
                results[i] = result
            elif (attempt / "status.npy").exists():
                results[i] = read_attempt(attempt, request, self.vocabulary)
                atomic_json(complete, results[i])
            else:
                if attempt.exists():
                    attempt.rename(directory / f"partial_{i}_{time.time_ns()}")
                pending.append(i)
        if pending:
            # Replays only unfinished attempts; completed failures are durable too.
            flat, rows = [], []
            for i in pending:
                r = requests[i]
                start = len(flat)
                flat.extend(r["prompt"])
                rows.append([i, start, len(flat), *r["user_span"], r["seed"], r["temp_q16"], r["budget"]])
            input_dir = directory / f"invocation_{time.time_ns()}"
            input_dir.mkdir()
            np.save(input_dir / "prompts.npy", np.asarray(flat, np.int64))
            np.save(input_dir / "requests.npy", np.asarray(rows, np.int64))
            env = os.environ | self.environment
            gpu = env.get("TERN_DEVICE") == "gpu" and env.get("TERN_NO_GPU") != "1"
            command = list(map(str, [self.binary, self.checkpoint, input_dir, directory,
                                     self.package, self.binding, int(gpu)]))
            atomic_json(input_dir / "command.json", command)
            if self.runner is not None:
                self.runner(command, env, input_dir)
            else:
                with (input_dir / "stdout.log").open("wb") as stdout, (input_dir / "stderr.log").open("wb") as stderr:
                    process = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
                    try:
                        code = process.wait(timeout=self.timeout)
                    except BaseException:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                        raise
                    if code:
                        raise RuntimeError(f"native rollout exited {code}; completed attempts remain resumable: {input_dir}")
            for i in pending:
                attempt = directory / f"attempt_{i}"
                results[i] = read_attempt(attempt, requests[i], self.vocabulary)
                atomic_json(attempt / "result.json", results[i])
        return results
