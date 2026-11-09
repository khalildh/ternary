"""External mechanical I/O for exact compiled skill RPC over existing TTL.

This is not a semantic scheduler. Callers supply an explicit skill and native
token sequence; the runner executes compiled composition weights. Learned
delegation requires a separate model-origin receipt and is not asserted here.
"""
import copy
import threading
import time
import os
import subprocess
import tempfile
import contextlib
import fcntl
from pathlib import Path
from . import msg_rt as MR
from . import native_capability as NC


class NativeRunner:
    """Native Tern subprocess boundary. Only the named immutable circuit loads.

    Explicit compiled launch requires Metal regardless of TERN_DEVICE. Creating
    an instance grants no GPU scheduling authorization; operators own that queue.
    """
    def __init__(self, binary, step, artifacts, descriptor, *, device="gpu", timeout=30, abi2_package=None, gpu_lock=None):
        if device != "gpu":
            raise ValueError("compiled GPU kernels have no CPU backend; use interpreter fixtures")
        if os.environ.get("TERN_NO_GPU") == "1":
            raise ValueError("native GPU execution is disabled")
        self.binary, self.step, self.artifacts = Path(binary).resolve(), Path(step), Path(artifacts)
        pinned_binary = descriptor["pins"].get("executable_sha256")
        if device == "gpu" and pinned_binary is None:
            raise ValueError("native GPU runner requires pinned executable")
        self.deployment = None
        self.gpu_lock = Path(gpu_lock) if gpu_lock is not None else None
        self.executions = []
        if descriptor.get("version") == 2:
            if abi2_package is None or self.gpu_lock is None:
                raise ValueError("ABI2 requires explicit package and shared GPU lock")
            from .native_abi2 import Deployment
            self.deployment = Deployment(descriptor, step, abi2_package, artifacts, self.binary)
            self.descriptor = copy.deepcopy(descriptor)
        else:
            if abi2_package is not None:
                raise ValueError("ABI2 opt-in requires version 2 descriptor")
            self.descriptor = copy.deepcopy(NC.verify_files(descriptor, step, artifacts,
                                                           binary=self.binary if pinned_binary else None))
        self.device, self.timeout = device, float(timeout)
        self.binary_sha256 = NC.file_hash(self.binary)
        self.backend = "native-tern-metal"
        if device == "gpu" and any(s["name"] not in descriptor["abi"].get("result_projections", {})
                                    for s in descriptor["skills"]):
            raise ValueError("native GPU service requires protected safe-result projections")

    @contextlib.contextmanager
    def _lease(self):
        if self.gpu_lock is None:
            yield
        else:
            with self.gpu_lock.open("a+b") as lease:
                fcntl.flock(lease, fcntl.LOCK_EX)
                try: yield
                finally: fcntl.flock(lease, fcntl.LOCK_UN)

    def close(self):
        if self.deployment is not None: self.deployment.close()

    def run(self, skill, tokens, max_output, *, admitted=False):
        import numpy as np
        if skill not in {s["name"] for s in self.descriptor["skills"]}:
            raise ValueError("skill not advertised")
        if self.deployment is not None:
            if admitted is not True:
                raise ValueError("ABI2 permission requires explicit authenticated admission")
            self.deployment.check()
        else:
            NC.verify_files(self.descriptor, self.step, self.artifacts,
                            binary=self.binary if "executable_sha256" in self.descriptor["pins"] else None)
        if NC.file_hash(self.binary) != self.binary_sha256:
            raise ValueError("native executable changed")
        _tokens(tokens, self.descriptor["abi"]["vocabulary"], self.descriptor["abi"]["capacity"])
        if type(max_output) is not int or max_output < 1 or len(tokens) + max_output + 1 > self.descriptor["abi"]["capacity"]:
            raise ValueError("native response exceeds context")
        with tempfile.TemporaryDirectory(prefix="native_ttl_") as temporary:
            prefix = Path(temporary)
            inp, out = prefix / "input.npy", prefix / "output.npy"
            np.save(inp, np.asarray(tokens, dtype=np.int64))
            projection = self.descriptor["abi"].get("result_projections", {}).get(skill)
            circuit = self.descriptor["abi"]["circuit_files"][skill]
            argv = [str(self.binary), str(self.artifacts / circuit), str(inp), str(out), str(max_output)]
            if projection:
                argv.append(str(self.artifacts / projection["file"]))
            if self.deployment is not None:
                argv[0] = str(self.deployment.operand("executable", "native_skill_rpc"))
                argv[1] = str(self.deployment.operand("package", circuit))
                argv[5] = str(self.deployment.operand("service", projection["file"]))
                argv += ["abi2-permission-v1", "1"]
            with self._lease():
                started = time.monotonic_ns()
                result = subprocess.run(argv, capture_output=True, text=True,
                                        timeout=self.timeout, env={**os.environ, "TERN_DEVICE": self.device})
                ended = time.monotonic_ns()
            self.executions.append(dict(skill=skill, start_ns=started, end_ns=ended, pid=os.getpid(),
                                        returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
            if result.returncode:
                raise RuntimeError("native compiled skill process failed")
            values = np.load(out, allow_pickle=False)
            status = np.load(str(out) + ".status.npy", allow_pickle=False)
            if values.dtype != np.int64 or values.ndim != 1 or status.shape != (2,) or status[1] != len(values):
                raise ValueError("native output ABI differs")
            response = {"tokens": values.tolist(), "cut": bool(status[0]), "backend": self.backend,
                        "binary_sha256": self.binary_sha256}
            if projection:
                data = np.load(str(out) + ".data.npy", allow_pickle=False)
                if data.dtype != np.int64 or data.ndim != 1:
                    raise ValueError("native projected output ABI differs")
                _tokens(data.tolist(), self.descriptor["abi"]["base_vocabulary"],
                         max_output * projection["width"], empty=True)
                if set(data.tolist()) & set(projection["specials"]):
                    raise ValueError("native projection emitted chat/control token")
                response["data_tokens"] = data.tolist()
            return response


class NativeService:
    def __init__(self, keys, me, allow, transport, descriptor, runner, *, max_output=128, max_input=512,
                 max_lifetime_ms=120000, seen=None, package_id=None):
        self.keys, self.me, self.tr = keys, int(me), transport
        self.table = keys.ids()
        self.id = self.table[self.me]
        self.allow = set(allow)
        if not self.allow <= set(self.table) or self.me in self.allow:
            raise ValueError("invalid pinned native peer indices")
        self.descriptor = copy.deepcopy(NC.verify_descriptor(descriptor))
        self.runner = runner
        if descriptor.get("version") == 2 and (not isinstance(runner, NativeRunner) or
                runner.deployment is None or runner.descriptor != self.descriptor):
            raise ValueError("ABI2 service runner differs from authenticated capability")
        self.package_id = package_id
        if package_id is not None:
            NC.bind_package(NC.attach_card({}, self.descriptor), package_id)
        self.max_output, self.max_input = int(max_output), int(max_input)
        self.max_lifetime_ms = int(max_lifetime_ms)
        if min(self.max_output, self.max_input, self.max_lifetime_ms) < 1:
            raise ValueError("positive native I/O limits required")
        self.seen = seen if seen is not None else MR.SeenSet()
        self._busy = threading.Lock()  # one GPU invocation per process; no semantic routing
        self._handle_lock = threading.Lock()
        self.card = None
        self.records = []
        self.replies = {}
        self.tickets = {}
        self.keys.fetch = self.tr.card
        if hasattr(self.tr, "attach"):
            self.tr.attach(self)

    def _record(self, record):
        self.records.append(record)
        del self.records[:-256]

    def card_body(self, name=None):
        endpoints = self.tr.endpoints() if hasattr(self.tr, "endpoints") else [{"binding": "local"}]
        body = self.keys.card_body(self.me, name or f"native-{self.me}", self.descriptor["abi_sha256"],
                                   self.descriptor["tokenizer_sha256"], ["ask"], endpoints,
                                   limits={"qmax": self.max_input, "max_answer": self.max_output,
                                           "max_active_tickets": 64, "max_ticket_requests": 4,
                                           "max_lifetime_ms": self.max_lifetime_ms})
        # TTL token enforcement is not identity/signing/transport enforcement.
        body["block"] = {"block_id": self.descriptor["abi_sha256"], "enforcement": "none"}
        body = NC.attach_card(body, self.descriptor)
        return NC.bind_package(body, self.package_id) if self.package_id is not None else body

    def publish_card(self, card):
        descriptor = NC.discover(card, [self.id])
        if descriptor != self.descriptor:
            raise ValueError("published card does not describe this native service")
        if NC.package_of(card, descriptor) != self.package_id:
            raise ValueError("published native package identity differs")
        previous = self.card or self.keys.cards.get(self.me)
        if previous and card["card_version"] <= previous["card_version"] and card != previous:
            raise ValueError("card_version not newer")
        self.keys._take_card(self.me, card)
        self.card = copy.deepcopy(card)
        self.tr.publish_card(card)

    def refresh_cards(self, force=False):
        for peer in self.allow:
            self.keys.refresh(peer, force=force)

    def request(self, peer_card, skill, tokens, *, max_output=128, lifetime_ms=120000,
                nonce=None, ticket_id=None, deadline_ms=None):
        descriptor = NC.discover(peer_card, [self.table[i] for i in self.allow])
        if skill not in {s["name"] for s in descriptor["skills"]}:
            raise ValueError("skill not advertised")
        if descriptor["tokenizer_sha256"] != self.descriptor["tokenizer_sha256"]:
            raise ValueError("native tokenizers differ; transcoding unsupported")
        _tokens(tokens, descriptor["abi"]["vocabulary"], self.max_input)
        limit = min(int(max_output), self.max_output, int(peer_card["limits"]["max_answer"]))
        if limit < 1:
            raise ValueError("positive response limit required")
        life = min(int(lifetime_ms), self.max_lifetime_ms, int(peer_card["limits"]["max_lifetime_ms"]))
        if life < 1:
            raise ValueError("positive request lifetime required")
        nonce = [MR.secrets.randbits(32) for _ in range(4)] if nonce is None else nonce
        _nonce(nonce)
        ticket_id = MR.secrets.randbits(32) if ticket_id is None else ticket_id
        if type(ticket_id) is not int or not 0 <= ticket_id < 2 ** 32:
            raise ValueError("logical ticket ID must be uint32")
        now = MR.now_ms()
        deadline_ms = now + life if deadline_ms is None else deadline_ms
        if type(deadline_ms) is not int or not now < deadline_ms <= now + self.max_lifetime_ms:
            raise ValueError("logical ticket deadline outside bounded lifetime")
        why = self.keys.update_card(peer_card)
        if why:
            raise ValueError(why)
        steps = len(tokens) + limit + 1
        if steps > descriptor["abi"]["capacity"]:
            raise ValueError("native circuit context limit exceeded")
        extension = {"version": 1, "capability_id": descriptor["descriptor_id"], "skill": skill,
                     "tokens": list(tokens), "max_output": limit, "max_steps": steps,
                     "vocabulary": descriptor["abi"]["vocabulary"]}
        extension["ticket"] = {"version": 1, "nonce": list(nonce), "ticket_id": ticket_id,
                               "deadline_ms": deadline_ms}
        extension["wire_protocol"] = "ttl/0.1"
        extension["payload_codec"] = "native-token-ids/v1"
        extension["target_package_id"] = NC.package_of(peer_card, descriptor)
        extension["source_package_id"] = self.package_id
        projection = descriptor["abi"].get("result_projections", {}).get(skill)
        extension["max_projection_steps"] = limit if projection else 0
        extension["data_abi"] = _data_abi(descriptor, skill)
        env = MR.envelope(self.id, peer_card["agent_id"], "ask", [], depth=1,
                         budget={"calls": 0, "tokens": steps + extension["max_projection_steps"]},
                         vocab=descriptor["tokenizer_sha256"],
                         lifetime_ms=min(life, deadline_ms - now), ext={NC.EXT: extension})
        env["exp"] = min(env["exp"], deadline_ms)
        env = self.keys.sign(env)
        if len(MR.canon(env)) > MR.MAX_ENVELOPE:
            raise ValueError("native envelope too large")
        self.tr.send(env)
        self._record({"event": "sent", "env": env})
        return env

    def retry(self, request):
        """New physical envelope, same exact logical intent and browser-safe nonce."""
        if request.get("from") != self.id or not self.keys.verify(request):
            raise ValueError("retry is not this agent's signed request")
        deadline = request["ext"][NC.EXT]["ticket"]["deadline_ms"]
        remaining = deadline - MR.now_ms()
        if remaining <= 0:
            raise TimeoutError("logical ticket deadline expired")
        fields = {k: copy.deepcopy(request[k]) for k in ("body", "depth", "budget", "text", "vocab", "ext")}
        env = MR.envelope(self.id, request["to"], "ask", lifetime_ms=remaining, **fields)
        env["exp"] = min(env["exp"], deadline)
        env = self.keys.sign(env)
        self.tr.send(env)
        self._record({"event": "retried", "env": env})
        return env

    def serve_once(self):
        env = self.tr.take(self.id, lambda e: e.get("kind") != "answer")
        if env is None:
            return False
        reply = self.handle(env)
        if reply is not None:
            self.tr.send(reply)
        return True

    def handle(self, env):
        # Mechanical admission/cache atomicity, not compiled actor scheduling.
        with self._handle_lock:
            return self._handle(env)

    def _handle(self, env):
        if not isinstance(env, dict) or not self.keys.verify(env):
            return None
        if not MR.FIELDS["id"](env.get("id")) or not isinstance(env.get("from"), str):
            return None
        self.replies = {k: v for k, v in self.replies.items() if v[1]["exp"] >= MR.now_ms()}
        self.tickets = {k: v for k, v in self.tickets.items() if v["expires"] >= MR.now_ms()}
        saved = self.replies.get(env.get("id"))
        if saved and saved[0] == MR.env_hash(env) and env.get("exp", 0) >= MR.now_ms():
            return copy.deepcopy(saved[1])
        why = self._refusal(env)
        extension = None
        cut = False
        reused = False
        ticket_key = intent_hash = None
        if why is None:
            ticket_key, intent_hash = _ticket_key(env), _intent_hash(env)
            previous = self.tickets.get(ticket_key)
            if previous:
                if previous["intent_sha256"] != intent_hash:
                    why = "replayed"
                elif len(previous["requests"]) >= 4:
                    why = "rate_limited"
                else:
                    extension, cut = copy.deepcopy(previous["result"]), previous["cut"]
                    extension["request_sha256"] = MR.env_hash(env)
                    reused = True
            elif len(self.tickets) >= 64:
                why = "rate_limited"
        if why is None and extension is None:
            request = env["ext"][NC.EXT]
            if not self._busy.acquire(blocking=False):
                why = "rate_limited"
            else:
                try:
                    if hasattr(self.runner, "run"):
                        if isinstance(self.runner, NativeRunner) and self.runner.deployment is not None:
                            result = self.runner.run(request["skill"], list(request["tokens"]), request["max_output"], admitted=True)
                        else:
                            result = self.runner.run(request["skill"], list(request["tokens"]), request["max_output"])
                    else:
                        result = self.runner(list(request["tokens"]), request["max_output"])
                        if result.get("backend") != "fixture-cpu":
                            raise ValueError("native claims require artifact-bound NativeRunner")
                    _tokens(result["tokens"], self.descriptor["abi"]["vocabulary"], request["max_output"], empty=True)
                    if result.get("backend") not in NC.BACKENDS or type(result.get("cut")) is not bool:
                        raise ValueError("invalid native runner result")
                    if result["backend"] == "native-tern-metal" and not isinstance(self.runner, NativeRunner):
                        raise ValueError("native claims require artifact-bound runner")
                    cut = result["cut"]
                    extension = {"version": 1, "capability_id": self.descriptor["descriptor_id"],
                                 "request_sha256": MR.env_hash(env),
                                 "package_id": self.package_id,
                                 "skill": request["skill"], "tokens": list(result["tokens"]),
                                 "backend": result["backend"], "learned_delegation": False}
                    if "data_tokens" in result:
                        if not isinstance(self.runner, NativeRunner):
                            raise ValueError("safe result requires protected projection runner")
                        extension["data_tokens"] = list(result["data_tokens"])
                    extension["used_steps"] = len(request["tokens"]) + len(result["tokens"]) + 1
                    extension["used_projection_steps"] = len(result["tokens"]) if "data_tokens" in result else 0
                except Exception:
                    why = "internal"
                finally:
                    self._busy.release()
        if why is None:
            extension["intent_sha256"] = intent_hash
            extension["ticket_layer"] = "typed-rpc-host-transport"
            extension["execution_reused"] = reused
        fields = {"error": why, "ext": {NC.EXT: {"version": 1, "request_sha256": MR.env_hash(env)}}} if why \
                 else {"ext": {NC.EXT: extension}}
        reply = self.keys.sign(MR.envelope(self.id, env["from"], "answer", [],
                         vocab=self.descriptor["tokenizer_sha256"], reply_to=env["id"],
                         status="fail" if why else "ok", cut=cut,
                         used={"calls": 0, "tokens": 0}, **fields))
        self._record({"event": "replied", "request_sha256": MR.env_hash(env), "env": reply})
        if why is None:
            self.replies[env["id"]] = (MR.env_hash(env), copy.deepcopy(reply))
            if ticket_key not in self.tickets:
                self.tickets[ticket_key] = {"intent_sha256": intent_hash, "result": copy.deepcopy(extension),
                    "cut": cut, "requests": [], "expires": env["ext"][NC.EXT]["ticket"]["deadline_ms"]}
            self.tickets[ticket_key]["requests"].append(env["id"])
        self.replies = {k: v for k, v in self.replies.items() if v[1]["exp"] >= MR.now_ms()}
        return reply

    def _refusal(self, env):
        if MR.check_fields(env):
            return "bad_body"
        if len(MR.canon(env)) > MR.MAX_ENVELOPE:
            return "limits"
        if env["ttl"] != MR.TTL:
            return "version_unsupported"
        if env["to"] != self.id:
            return "not_addressed"
        if env["from"] not in {self.table[i] for i in self.allow}:
            return "sender_not_accepted"
        now = MR.now_ms()
        if env["exp"] < now or env["ts"] > now + MR.SKEW_MS or env["exp"] - env["ts"] > self.max_lifetime_ms:
            return "stale"
        if env["id"] in self.seen:
            return "replayed"
        if env["kind"] != "ask" or env["body"] or env.get("text") is not None:
            return "bad_body"
        request = env.get("ext", {}).get(NC.EXT, {})
        if not isinstance(request, dict) or set(request) != {
                "version", "capability_id", "skill", "tokens", "max_output", "max_steps", "vocabulary",
                "max_projection_steps", "data_abi", "target_package_id", "source_package_id",
                "ticket", "wire_protocol", "payload_codec"}:
            return "bad_body"
        if type(request.get("version")) is not int or request["version"] != 1:
            return "version_unsupported"
        if request["wire_protocol"] != "ttl/0.1" or request["payload_codec"] != "native-token-ids/v1":
            return "version_unsupported"
        ticket = request["ticket"]
        try:
            if not isinstance(ticket, dict) or set(ticket) != {"version", "nonce", "ticket_id", "deadline_ms"}:
                return "bad_body"
            _nonce(ticket["nonce"])
            if type(ticket["ticket_id"]) is not int or not 0 <= ticket["ticket_id"] < 2 ** 32:
                return "bad_body"
            if type(ticket["version"]) is not int or ticket["version"] != 1:
                return "version_unsupported"
            deadline = ticket["deadline_ms"]
            if type(deadline) is not int or not now < deadline <= now + self.max_lifetime_ms or env["exp"] > deadline:
                return "stale"
        except ValueError:
            return "bad_body"
        if request.get("capability_id") != self.descriptor["descriptor_id"]:
            return "bad_body"
        if request.get("target_package_id") != self.package_id:
            return "bad_body"
        sender = self.keys.index_of[env["from"]]
        if request.get("source_package_id") is not None:
            self.keys.refresh(sender)
        source_card = self.keys.cards.get(sender)
        if source_card is not None:
            try:
                source_descriptor = NC.discover(source_card, [env["from"]])
                if NC.package_of(source_card, source_descriptor) != request.get("source_package_id"):
                    return "bad_body"
            except ValueError:
                return "bad_body"
        elif request.get("source_package_id") is not None:
            return "bad_body"
        if request.get("vocabulary") != self.descriptor["abi"]["vocabulary"]:
            return "bad_body"
        if not isinstance(request.get("skill"), str) or request["skill"] not in {s["name"] for s in self.descriptor["skills"]}:
            return "kind_not_accepted"
        try:
            _tokens(request.get("tokens"), self.descriptor["abi"]["vocabulary"], self.max_input)
            limit = request.get("max_output")
            if type(limit) is not int or not 1 <= limit <= self.max_output:
                return "limits"
        except ValueError:
            return "bad_body"
        if env["vocab"] != self.descriptor["tokenizer_sha256"] or env["depth"] != 1:
            return "bad_body"
        steps = len(request["tokens"]) + limit + 1
        if type(request.get("max_steps")) is not int or request["max_steps"] != steps or steps > self.descriptor["abi"]["capacity"]:
            return "limits"
        projection_steps = limit if request["skill"] in self.descriptor["abi"].get("result_projections", {}) else 0
        if type(request.get("max_projection_steps")) is not int or request["max_projection_steps"] != projection_steps or \
                request.get("data_abi") != _data_abi(self.descriptor, request["skill"]):
            return "bad_body"
        if env["budget"]["calls"] != 0 or env["budget"]["tokens"] < steps + projection_steps:
            return "budget_exhausted"
        if len(self.replies) >= 256:
            return "rate_limited"
        if not self.seen.add_new(env["id"], env["exp"]):
            return "replayed"
        return None

    def wait(self, request, *, timeout=120):
        deadline = min(request["exp"] / 1000, time.time() + timeout)
        while time.time() < deadline:
            reply = self.tr.take(self.id, lambda e: e.get("reply_to") == request["id"])
            if reply is None:
                time.sleep(0.005)
                continue
            if not self.keys.verify(reply) or MR.check_fields(reply):
                continue
            if reply["from"] != request["to"] or reply["to"] != self.id or reply["kind"] != "answer":
                continue
            if reply["exp"] < MR.now_ms() or reply["ts"] > MR.now_ms() + MR.SKEW_MS:
                continue
            result = reply.get("ext", {}).get(NC.EXT, {})
            if not isinstance(result, dict):
                continue
            if result.get("version") != 1 or result.get("request_sha256") != MR.env_hash(request):
                continue
            if reply["body"] or reply["text"] is not None or reply["vocab"] != request["vocab"]:
                continue
            if reply["status"] == "ok":
                original = request["ext"][NC.EXT]
                if result.get("version") != 1 or result.get("capability_id") != original["capability_id"] or \
                        result.get("package_id") != original["target_package_id"] or \
                        result.get("skill") != original["skill"] or result.get("learned_delegation") is not False or \
                        result.get("request_sha256") != MR.env_hash(request):
                    continue
                if result.get("intent_sha256") != _intent_hash(request) or \
                        result.get("ticket_layer") != "typed-rpc-host-transport" or \
                        type(result.get("execution_reused")) is not bool:
                    continue
                try:
                    _tokens(result.get("tokens"), original["vocabulary"], original["max_output"], empty=True)
                except ValueError:
                    continue
                if not isinstance(result.get("backend"), str) or result["backend"] not in NC.BACKENDS or \
                        result.get("used_steps") != len(original["tokens"]) + len(result["tokens"]) + 1:
                    continue
                data_abi = original["data_abi"]
                if data_abi:
                    try:
                        _tokens(result.get("data_tokens"), data_abi["base_vocabulary"],
                                 original["max_output"] * data_abi["width"], empty=True)
                    except ValueError:
                        continue
                    if set(result["data_tokens"]) & set(data_abi["specials"]) or \
                            type(result.get("used_projection_steps")) is not int or \
                            result["used_projection_steps"] != len(result["tokens"]):
                        continue
                elif "data_tokens" in result or type(result.get("used_projection_steps")) is not int or \
                        result["used_projection_steps"] != 0:
                    continue
            self._record({"event": "received", "env": reply})
            return reply
        raise TimeoutError("native TTL reply deadline expired")


def _tokens(tokens, vocabulary, limit, *, empty=False):
    if not isinstance(tokens, list) or not (0 if empty else 1) <= len(tokens) <= limit or \
            any(type(t) is not int or not 0 <= t < vocabulary for t in tokens):
        raise ValueError("native tokens outside bounded ABI")


def _nonce(value):
    if not isinstance(value, list) or len(value) != 4 or any(type(x) is not int or not 0 <= x < 2 ** 32 for x in value):
        raise ValueError("ticket nonce must be four browser-safe uint32 limbs")


def _ticket_key(env):
    ticket = env["ext"][NC.EXT]["ticket"]
    return NC.digest({"sender": env["from"], "nonce": ticket["nonce"], "ticket_id": ticket["ticket_id"]})


def _intent_hash(env):
    # No semantic fields are normalized away. Only the physical envelope changes.
    return NC.digest({k: env[k] for k in ("from", "to", "kind", "body", "text", "vocab", "depth", "budget", "ext")})


def _data_abi(descriptor, skill):
    projection = descriptor["abi"].get("result_projections", {}).get(skill)
    return {"format": projection["format"], "projection_sha256": projection["sha256"],
            "width": projection["width"], "specials": projection["specials"],
            "base_vocabulary": descriptor["abi"]["base_vocabulary"]} if projection else None


def quoted_page(reply, lay):
    """Opaque return boundary: never replay foreign special IDs into parsers."""
    if reply["status"] != "ok":
        return lay.fail(reply.get("error", "internal"))
    result = reply["ext"][NC.EXT]
    content = [lay.Q if t == lay.EOT else t for t in lay.content(result.get("data_tokens", result["tokens"]))]
    page = [lay.ACK, *content]
    if reply["cut"]:
        page.append(lay.CUT)
    return lay.quote(page)
