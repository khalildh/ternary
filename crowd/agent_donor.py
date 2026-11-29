"""One protected consolidation round on the existing crowd HTTP/worker/trainer path.

Bounded host orchestration only. No automatic GPU work, no new trainer, and no
claim that a worker's device string proves browser execution. A pinned external
evaluator owns promotion decisions; native capability rebinding remains external.
"""

import argparse
import gzip
import importlib
import inspect
import json
import re
import secrets
import shutil
import threading
import time
import zlib
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

from crowd import agent_package as P
from crowd import llm as L
from crowd import llm_jobs as J


def evaluation_file_pin(path):
    path = Path(path)
    return P.digest(P._files(path)) if path.is_dir() else J.file_sha(path)


class AgentCoordinator:
    """Adapter to llm.make_handler and CrowdLLM.run, intentionally one round/job.

    evaluator(base, candidate, evaluation_pins) returns an external receipt with
    approved (bool), source_package_id, candidate_package_id, evaluation_pins.
    Its source, entrypoint, dependencies, config and heldout inputs are pinned.
    Dynamic signed checkpoint/package advertisements remain external: this
    adapter promotes local package state and never reuses an old advertisement.
    """

    protected_agent = True

    def __init__(self, package, dataset, directory, *, expected_package_id, trainer, tool,
                 evaluator, evaluator_path, evaluation_files, steps=1, seq=4, seed=3, opts="", ttl=1800,
                 web="", max_package_bytes=64 << 20, verification_schedule="inline", replay_device="cpu",
                 upload_chunk_bytes=0):
        P._require(verification_schedule in ("inline", "staged"), "unsupported verification schedule")
        self.verification_schedule = verification_schedule
        raw = json.loads((Path(package) / P.MANIFEST).read_text())
        P._require(sum(e["size"] for e in raw["files"].values()) <= max_package_bytes,
                   "package exceeds explicit resource budget")
        m = P.check_package(package, expected_package_id)
        required_judge_pins = {"judge_sha256", "judge_entrypoint_sha256", "judge_dependencies_sha256", "judge_config_sha256", "heldout_sha256"}
        P._require(required_judge_pins <= m["evaluation_pins"].keys(), "complete external evaluator/dependency/config/heldout pins required")
        P._require(J.file_sha(trainer) == m["replay_pins"].get("trainer_sha256") and
                   J.file_sha(tool) == m["replay_pins"].get("tool_sha256"), "native executable pins differ")
        self.evaluator_path = Path(evaluator_path)
        P._require(callable(evaluator) and J.file_sha(self.evaluator_path) == m["evaluation_pins"].get("judge_sha256"),
                   "external evaluator source pin differs")
        actual_source = inspect.getsourcefile(evaluator)
        P._require(actual_source and Path(actual_source).resolve() == self.evaluator_path.resolve(),
                   "evaluator callable is not from pinned source")
        P._require(m["evaluation_pins"]["judge_entrypoint_sha256"] ==
                   P.digest(dict(module=evaluator.__module__, qualname=evaluator.__qualname__)), "evaluator entrypoint pin differs")
        required_files = {"judge_dependencies_sha256", "judge_config_sha256", "heldout_sha256"}
        P._require(required_files <= evaluation_files.keys(), "external dependency/config/heldout paths required")
        self.evaluation_files = {k: Path(p) for k, p in evaluation_files.items()}
        self._check_evaluation_files(m["evaluation_pins"])
        self.dir = Path(directory)
        P._require(not self.dir.exists(), "round directory exists; use a new bounded round directory")
        self.dir.mkdir(parents=True)
        # Fixed circuits are never uploadable. Bound expanded updates by the
        # mutable inventory plus metadata, independently of the full package.
        self.max_expanded_upload = sum(e["size"] for e in m["files"].values()
                                       if e["role"] in ("learned", "optimizer")) + (8 << 20)
        compressed_limit = min(max_package_bytes * 2, 512 << 20, self.max_expanded_upload + (1 << 20))
        self.a = SimpleNamespace(mode="full", web=web, trust_proxy=False, max_upload=compressed_limit)
        self.current, self.saved = self.dir / "current", self.dir / "saved"
        P.snapshot(package, self.current)
        P.snapshot(package, self.saved)
        self.package_id = m["package_id"]
        self.manifest = m
        self.trainer, self.tool, self.evaluator = Path(trainer), Path(tool), evaluator
        self.lock = threading.RLock()
        self.assigned, self.done, self.busy, self.events = set(), False, False, []
        self.pending, self.pending_pin, self.verification_failure = False, None, None
        self.traffic = {k: 0 for k in ("state_full", "state_delta", "data", "base", "upload")}
        self.outcome, self.worker_claims = None, {}
        self.limits = {"job": L.RateLimit(120, 60), "upload": L.RateLimit(6, 60)}
        self.limits["chunk"] = L.RateLimit(120, 60)
        self.chunk_upload = None
        self.chunk_receipt = None
        if upload_chunk_bytes:
            from crowd.agent_upload import ChunkUpload
            self.chunk_upload = ChunkUpload(self.dir / "upload.part", chunk_bytes=upload_chunk_bytes,
                                            max_bytes=self.a.max_upload)
        self.jobs = self.dir / "jobs"
        self.jobs.mkdir()
        self.job_id = "protected-" + secrets.token_hex(12)
        self.data = self.jobs / self.job_id
        shutil.copytree(dataset, self.data)
        curriculum = json.loads((self.data / "curriculum.json").read_text())
        self.contract = P.make_job(self.current, self.data, job_id=self.job_id, steps=steps, seq=seq,
                                   seed=seed, expires_at=int(time.time()) + ttl,
                                   curriculum_sha256=P.digest(curriculum), opts=opts,
                                   verification_schedule=verification_schedule, replay_device=replay_device,
                                   upload_chunk_bytes=upload_chunk_bytes)
        (self.dir / "job.json").write_bytes(P.canonical(self.contract))
        self.names = self.contract["allowed_files"]
        self.state_names = sorted(p.name for p in self.saved.iterdir() if p.is_file())
        self.state_sha = J.manifest_sha(self.saved, self.state_names)
        (self.dir / "round_0.bundle.gz").write_bytes(gzip.compress(J.bundle(self.saved, self.state_names), 1))
        self.data_bundle = J.bundle(self.data)
        (self.jobs / (self.job_id + ".bundle")).write_bytes(self.data_bundle)
        self._event("ready", package_id=self.package_id, job_sha256=self.contract["job_sha256"])

    @classmethod
    def resume_staged(cls, directory, *, expected_job_sha256, expected_pending_sha256,
                      expected_package_id, trainer, tool, evaluator, evaluator_path, evaluation_files):
        """Reopen one operator-pinned handoff in a fresh process, without unpacking it again.

        The caller supplies pins recorded by the original trusted coordinator.
        No HTTP endpoint may select those pins or invoke this entry point.
        Native replay, mutable-file validation and the external judge remain mandatory.
        """
        self = cls.__new__(cls)
        self.dir = Path(directory)
        self.contract = json.loads((self.dir / "job.json").read_text())
        pending = json.loads((self.dir/'pending.json').read_text())
        P._require(P.digest(pending) == expected_pending_sha256, 'staged handoff pin changed')
        admitted_at = pending.get('admitted_at')
        P._require(admitted_at is None or type(admitted_at) is int and 0 < admitted_at < self.contract['expires_at'],
                   'invalid staged admission time')
        self.job_id = self.contract["job_id"]
        P._require(re.fullmatch(r"protected-[0-9a-f]{24}", self.job_id), "invalid staged job directory")
        self.saved, self.current = self.dir / "saved", self.dir / "current"
        self.data = self.dir / "jobs" / self.job_id
        self.manifest = P.validate_job(self.contract, self.saved, self.data, opted_in=True,
            expected_job_sha256=expected_job_sha256, current_package_id=expected_package_id, now=admitted_at)
        P._require(self.contract.get("verification_schedule") == "staged", "job is not staged")
        self.trainer, self.tool = Path(trainer), Path(tool)
        pins = self.manifest["evaluation_pins"]
        P._require(J.file_sha(self.trainer) == self.manifest["replay_pins"]["trainer_sha256"] and
                   J.file_sha(self.tool) == self.manifest["replay_pins"]["tool_sha256"], "native executable pins differ")
        self.evaluator, self.evaluator_path = evaluator, Path(evaluator_path)
        source = inspect.getsourcefile(evaluator)
        P._require(source and Path(source).resolve() == self.evaluator_path.resolve() and
                   J.file_sha(self.evaluator_path) == pins["judge_sha256"] and
                   P.digest(dict(module=evaluator.__module__, qualname=evaluator.__qualname__)) ==
                   pins["judge_entrypoint_sha256"], "staged evaluator differs")
        self.evaluation_files = {k: Path(p) for k, p in evaluation_files.items()}
        P._require({"judge_dependencies_sha256", "judge_config_sha256", "heldout_sha256"} <=
                   self.evaluation_files.keys(), "external evaluation inputs missing")
        self._check_evaluation_files(pins)
        P._require(P.SHA.fullmatch(expected_pending_sha256), "invalid staged handoff pin")
        self.pending_pin = expected_pending_sha256
        pending = self.dir / "pending.json"
        P._require(pending.stat().st_size <= 1 << 20 and
                   P.digest(json.loads(pending.read_text())) == self.pending_pin, "staged handoff pin changed")
        self.verification_schedule, self.package_id = "staged", expected_package_id
        self.pending, self.busy, self.done = True, False, False
        self.verification_failure, self.outcome = None, None
        self.lock = threading.RLock()
        self.max_expanded_upload = sum(e["size"] for e in self.manifest["files"].values()
                                      if e["role"] in ("learned", "optimizer")) + (8 << 20)
        self.a = SimpleNamespace(max_upload=min(512 << 20, self.max_expanded_upload + (1 << 20)))
        events = self.dir / "agent-events.jsonl"
        P._require(events.stat().st_size <= 16 << 20, "staged event log exceeds budget")
        self.events = [json.loads(line) for line in events.read_text().splitlines()]
        # A killed verifier may have left an incomplete candidate or judge logs.
        # They have no authority; only the guarded outcome can advance the journal.
        P.restore(self.saved, self.current, expected_id=expected_package_id)
        for name in ("candidate", "campaign-judge-base", "campaign-judge-candidate"):
            path = self.dir / name
            if path.exists(): shutil.rmtree(path)
        return self

    def _check_evaluation_files(self, pins):
        for key, path in self.evaluation_files.items():
            got = evaluation_file_pin(path)
            P._require(pins.get(key) == got, f"external evaluation input pin differs: {key}")

    def _event(self, kind, **fields):
        e = dict(kind=kind, sequence=len(self.events), **fields)
        self.events.append(e)
        with (self.dir / "agent-events.jsonl").open("a") as stream:
            stream.write(json.dumps(e, sort_keys=True) + "\n")

    def allow(self, kind, address):
        return self.limits[kind].take(address)

    def count(self, kind, count):
        with self.lock:
            self.traffic[kind] = self.traffic.get(kind, 0) + count

    def status(self):
        with self.lock:
            return dict(protected_agent=True, same_host_simulation=True, round=0, rounds=1,
                        done=self.done, merging=self.busy, mode="full", package_id=self.package_id,
                        verification_schedule=self.verification_schedule, verification_pending=self.pending,
                        verification_failure=self.verification_failure,
                        job_sha256=self.contract["job_sha256"], outcome=self.outcome,
                        events=self.events, traffic=self.traffic, browser_webgpu_certified=False,
                        settings={"lora": 0}, history=[],
                        jobs=[dict(id=self.job_id, assigned=sorted(self.assigned), results=int(self.done),
                                   accepted_by=next(iter(self.assigned), "") if self.done else "", verified=bool(self.outcome))],
                        workers={n: dict(jobs=int(self.done), verified=int(bool(self.outcome)), rejected=0,
                                         banned=False, device=c[0], adapter=c[1]) for n, c in self.worker_claims.items()})

    def agent_get(self, path):
        if path.startswith("/web/") and self.a.web:
            names = {"hybrid_int_train.js": ("browser_js_sha256", "text/javascript"),
                     "hybrid_int_train.wasm": ("browser_wasm_sha256", "application/wasm"),
                     "kernels.wgsl": ("browser_kernels_sha256", "text/plain")}
            name = path[len("/web/"):]
            if name not in names or not (Path(self.a.web) / name).is_file():
                return 404, b"unknown browser artifact", "text/plain"
            pin, mime = names[name]
            data = (Path(self.a.web) / name).read_bytes()
            if J.sha256_bytes(data) != self.manifest["replay_pins"].get(pin):
                return 409, b"browser artifact is missing its expected pin or changed", "text/plain"
            return 200, data, mime
        if path == "/api/llm/agent/job/" + self.job_id:
            return 200, P.canonical(self.contract), "application/json"
        prefix = "/llm/agent/package/" + self.manifest["package_id"] + "/"
        if path.startswith(prefix):
            name = unquote(path[len(prefix):])
            if name == P.MANIFEST or name in self.manifest["files"]:
                return 200, (self.saved / name).read_bytes(), "application/octet-stream"
            return 404, b"unknown pinned asset", "text/plain"
        return None

    def next_job(self, name, device="", adapter="", addr="", token="", *, opted_in=False):
        with self.lock:
            if opted_in is not True:
                return "done 1\nreason protected jobs require explicit compute donation consent\n"
            if self.done:
                return "done 1\n"
            if self.pending or self.verification_failure is not None:
                return "done 1\nreason staged update is awaiting or has finished operator verification\n"
            if J.free_memory_percent() < 25:
                return "wait 10000\n"
            if self.busy or self.assigned and name not in self.assigned:
                return "wait 1000\n"
            if time.time() >= self.contract["expires_at"]:
                return "done 1\nreason protected job expired\n"
            self.assigned.add(name)
            self.worker_claims[name] = (device, adapter)
            self._event("assigned", worker=name, device_claim=device, adapter_claim=adapter,
                        job_sha256=self.contract["job_sha256"], opted_in=True)
            j = self.contract
            args = ["train", "{run}"] + J.job_args("{state}", "{data}", j["steps"], j["seq"], j["seed"], j["opts"])
            return (f"job {self.job_id}\nround 0\nmode full\nstate 0\nstate_sha {self.state_sha}\n"
                    f"data /llm/data/{self.job_id}\ndata_sha {J.sha256_bytes(self.data_bundle)}\n"
                    f"steps {j['steps']}\nseq {j['seq']}\nargs {' '.join(args)}\n"
                    f"agent_contract /api/llm/agent/job/{self.job_id}\nagent_contract_sha {j['job_sha256']}\n"
                    f"agent_package_id {j['package_id']}\n"
                    f"agent_assets /llm/agent/package/{j['package_id']}/\n" +
                    (f"upload_ticket {self.chunk_upload.ticket}\n" if self.chunk_upload else ""))

    def chunk_submit(self, path, query, name, body):
        """HTTP transport only; final bytes enter the unchanged submit verifier."""
        with self.lock:
            if self.chunk_upload and self.chunk_receipt and path == "/api/llm/agent/finish":
                try:
                    self.chunk_upload.authenticate(query.get("ticket", [""])[0])
                    owner, digest, result = self.chunk_receipt
                    P._require(name == owner and body == b"finish" and query.get("sha256", [""])[0] == digest
                               and query.get("job", [""])[0] == self.job_id, "completed upload identity differs")
                    return result
                except ValueError as error:
                    return "rejected: " + str(error)
            if (not self.chunk_upload or name not in self.assigned or self.done or self.busy or self.pending
                    or self.verification_failure is not None or query.get("job", [""])[0] != self.job_id
                    or time.time() >= self.contract["expires_at"]):
                return "rejected: inactive or unassigned chunk upload"
            try:
                ticket = query.get("ticket", [""])[0]
                digest = query.get("sha256", [""])[0]
                if path == "/api/llm/agent/chunk":
                    count = self.chunk_upload.put(ticket, int(query.get("offset", ["-1"])[0]),
                                                  int(query.get("total", ["-1"])[0]), digest, body)
                    return "stored " + str(count)
                P._require(path == "/api/llm/agent/finish" and body == b"finish", "invalid upload finish")
                data = self.chunk_upload.finish(ticket, digest)
                result = self.submit(name, self.job_id, data)
                self.chunk_receipt = (name, digest, result)
                self.chunk_upload.clear()
                return result
            except (ValueError, OSError) as error:
                return "rejected: " + str(error)

    def submit(self, name, jid, body, ms=0, tok_s=0):
        with self.lock:
            if self.done or self.busy or self.pending or self.verification_failure is not None \
                    or jid != self.job_id or name not in self.assigned:
                return "rejected: stale or unassigned protected job"
            self.busy = True
        update, candidate = self.dir / "update", self.dir / "candidate"
        try:
            P._require(len(body) <= self.a.max_upload, "protected compressed upload exceeds budget")
            metadata = {}
            unpack = zlib.decompressobj(31)
            raw = unpack.decompress(body, self.max_expanded_upload + 1)
            P._require(len(raw) <= self.max_expanded_upload and unpack.eof and not unpack.unused_data,
                       "protected upload compressed size/format exceeds budget")
            names, manifest = L.apply_delta(raw, self.saved, update, metadata=metadata)
            P._require(sorted(names) == self.names and len(names) == len(set(names)), "protected upload inventory differs")
            P._require(manifest == J.manifest(update, names), "protected upload manifest differs")
            provenance = metadata.get("agent_provenance", {})
            P._require(provenance.get("worker_id") == name, "donor provenance worker differs")
            P._require(J.free_memory_percent() >= 25, "native verification waits for 25 percent free memory")
            self._event("received", worker=name, job_sha256=self.contract["job_sha256"],
                        update_sha256=provenance.get("update_sha256"), upload_sha256=J.sha256_bytes(body),
                        device_claim=provenance.get("device_claim"))
            if self.verification_schedule == "staged":
                # Cheap structural/hash checks only: no trainer, merger or judge.
                P.validate_update(self.contract, self.saved, self.data, update, provenance,
                                  expected_job_sha256=self.contract["job_sha256"],
                                  current_package_id=self.manifest["package_id"])
                pending = dict(format="tern-agent-staged-update-v1", job_sha256=self.contract["job_sha256"],
                               package_id=self.manifest["package_id"], provenance=provenance,
                               upload_sha256=J.sha256_bytes(body), admitted_at=int(time.time()))
                P._require(pending['admitted_at'] < self.contract['expires_at'], 'upload admission expired')
                with (self.dir / "staged-upload.bundle.gz").open("xb") as stream:
                    stream.write(body)
                with (self.dir / "pending.json").open("xb") as stream:
                    stream.write(P.canonical(pending))
                self.pending_pin = P.digest(pending)
                self.pending = True
                self._event("staged", job_sha256=self.contract["job_sha256"],
                            pending_sha256=self.pending_pin, update_sha256=provenance["update_sha256"],
                            upload_sha256=pending["upload_sha256"], native_replay_verified=False)
                return "staged (unverified)"
            return self._verify_and_decide(update, candidate, provenance, body)
        except Exception as error:
            self._reject(error)
            return "rejected: " + str(error)
        finally:
            self._cleanup(update, candidate)

    def _verify_and_decide(self, update, candidate, provenance, body):
        admitted_at = json.loads((self.dir/'pending.json').read_text()).get('admitted_at') if self.pending_pin else None
        result = P.verify_and_merge(self.contract, self.saved, self.data, update, provenance, candidate,
                                    trainer=self.trainer, tool=self.tool,
                                    expected_job_sha256=self.contract["job_sha256"],
                                    current_package_id=self.manifest["package_id"], now=admitted_at)
        self._event("native-replay-merged", **result)
        P._require(J.file_sha(self.evaluator_path) == self.manifest["evaluation_pins"].get("judge_sha256"),
                   "pinned external evaluator changed")
        self._check_evaluation_files(self.manifest["evaluation_pins"])
        evaluation = self.evaluator(self.saved, candidate, dict(self.manifest["evaluation_pins"]))
        P._require(type(evaluation.get("approved")) is bool
                   and evaluation.get("source_package_id") == self.manifest["package_id"]
                   and evaluation.get("candidate_package_id") == result["package_id"]
                   and evaluation.get("evaluation_pins") == self.manifest["evaluation_pins"],
                   "external evaluation receipt identity differs")
        # A scorer cannot modify its candidate, package pins or baseline.
        P.check_package(self.saved, self.manifest["package_id"])
        P.check_package(candidate, result["package_id"])
        self._check_evaluation_files(self.manifest["evaluation_pins"])
        P._require(J.file_sha(self.evaluator_path) == self.manifest["evaluation_pins"].get("judge_sha256"),
                   "external evaluator changed during evaluation")
        self._event("evaluated", receipt=evaluation)
        promoted = evaluation["approved"]
        if promoted:
            P.restore(candidate, self.current, expected_id=result["package_id"])
            self.package_id = result["package_id"]
            self._event("promoted", package_id=self.package_id)
        else:
            P.restore(self.saved, self.current, expected_id=self.manifest["package_id"])
            self._event("rolled-back", package_id=self.package_id,
                        reason="pinned-evaluation-rejected")
        # Exactly one accepted round: keep its original upload after the
        # native replay and judge, even when the judge selected rollback.
        # Rejected/unverified uploads cannot grow an unbounded archive.
        (self.dir / "accepted-upload.bundle.gz").write_bytes(body)
        self.outcome = dict(result, promoted=promoted, evaluation=evaluation,
                            promotion_approved=promoted,
                            advertisement_reissue_required=promoted, active_package_id=self.package_id,
                            upload_sha256=J.sha256_bytes(body))
        self.done = True
        return "accepted (verified; " + ("promoted" if promoted else "rolled back") + ")"

    def verify_staged(self):
        """Private operator entry point after Chrome exits and a lease is granted.

        Never exposed by the HTTP handler. A pending result is not verification;
        this runs the same native replay/merge/pinned judge path as inline mode.
        The embedding operator owns process/resource serialization and its guard.
        """
        with self.lock:
            P._require(self.verification_schedule == "staged" and self.pending and not self.busy
                       and not self.done, "no idle staged update to verify")
            P._require(J.free_memory_percent() >= 25, "native verification waits for 25 percent free memory")
            self.busy = True
        update, candidate = self.dir / "update", self.dir / "candidate"
        try:
            P._require((self.dir / "pending.json").stat().st_size <= 1 << 20,
                       "staged handoff exceeds budget")
            pending = json.loads((self.dir / "pending.json").read_text())
            P._require(P.digest(pending) == self.pending_pin and
                       pending["job_sha256"] == self.contract["job_sha256"] and
                       pending["package_id"] == self.manifest["package_id"], "staged handoff pin changed")
            upload = self.dir / "staged-upload.bundle.gz"
            P._require(upload.stat().st_size <= self.a.max_upload, "staged upload exceeds budget")
            body = upload.read_bytes()
            P._require(J.sha256_bytes(body) == pending["upload_sha256"], "staged upload changed")
            P._require(J.file_sha(self.evaluator_path) == self.manifest["evaluation_pins"].get("judge_sha256"),
                       "pinned external evaluator changed")
            self._check_evaluation_files(self.manifest["evaluation_pins"])
            result = self._verify_and_decide(update, candidate, pending["provenance"], body)
            self.pending = False
            return result
        except Exception as error:
            self.pending = False
            self.verification_failure = str(error)
            self._reject(error)
            return "rejected: " + str(error)
        finally:
            self._cleanup(update, candidate)

    def _reject(self, error):
        if self.verification_schedule == "staged" and self.pending_pin is not None:
            self.verification_failure = str(error)
        self.pending = False
        P.restore(self.saved, self.current, expected_id=self.manifest["package_id"])
        self.package_id = self.manifest["package_id"]
        self.outcome = None
        self._event("rejected", reason=str(error), package_id=self.manifest["package_id"])

    def _cleanup(self, update, candidate):
        # Invalid uploads may be retried; never reuse their reconstructed files.
        try:
            if update.exists() and not self.pending:
                shutil.rmtree(update)
            if candidate.exists() and not self.done:
                shutil.rmtree(candidate)
        finally:
            with self.lock:
                self.busy = False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", required=True)
    ap.add_argument("--package-id", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--trainer", required=True)
    ap.add_argument("--tool", required=True)
    ap.add_argument("--evaluator", required=True, help="external pinned MODULE:FUNC; no grader is created here")
    ap.add_argument("--judge-dependencies", required=True)
    ap.add_argument("--judge-config", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--web", default="")
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--seq", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--opts", default="")
    ap.add_argument("--ttl", type=int, default=1800)
    ap.add_argument("--replay-device", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--upload-chunk-mb", type=int, default=0)
    ap.add_argument("--max-package-mb", type=int, default=64)
    ap.add_argument("--port", type=int, default=8771)
    a = ap.parse_args(argv)
    module, fn = a.evaluator.split(":", 1)
    evaluator = getattr(importlib.import_module(module), fn)
    co = AgentCoordinator(a.package, a.data, a.dir, expected_package_id=a.package_id, trainer=a.trainer,
                          tool=a.tool, evaluator=evaluator, evaluator_path=inspect.getsourcefile(evaluator),
                          evaluation_files={"judge_dependencies_sha256": a.judge_dependencies,
                                            "judge_config_sha256": a.judge_config, "heldout_sha256": a.heldout},
                          web=a.web, steps=a.steps, seq=a.seq, seed=a.seed, opts=a.opts, ttl=a.ttl,
                          max_package_bytes=a.max_package_mb << 20, replay_device=a.replay_device,
                          upload_chunk_bytes=a.upload_chunk_mb << 20)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), L.make_handler(co))
    print(f"Same-host protected donor: http://127.0.0.1:{a.port}/train-agent (explicit opt-in)", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
