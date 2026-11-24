"""Same-host process/TLS lifecycle experiments, with evidence levels kept separate.

This is a Python process/test harness: tern has no process/TLS builtins. Fixture
arithmetic and routing below are development fixtures, never learned-agent evidence.
Production skill execution is delegated to tfs.native_ttl, not reimplemented here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import resource
import sys
import time
import traceback
from pathlib import Path

from . import msg_rt as MR

SCHEMA = "dev.ternary/lifecycle-network/v1"
QUESTION = "Sort [9,2,5], add the two smallest, multiply by 7"
REQUIRED_METRICS = ("exact_success", "calls", "model_tokens", "model_compute", "peak_memory_bytes",
                    "latency_seconds", "bytes", "retries", "failure_cost", "verification_seconds",
                    "donation_seconds")


def require_cpu_fixture():
    if os.environ.get("TERN_NO_GPU") != "1":
        raise RuntimeError("CPU lifecycle fixtures require TERN_NO_GPU=1")


def digest(value):
    return hashlib.sha256(MR.canon(value)).hexdigest()


def fixture_evidence(*, process_isolation=False, tls=False):
    """Claims fixed by this harness, never copied from a caller's fixture labels."""
    return {"fixture": True, "same_host": True, "physical_hosts": 1,
            "process_isolation": bool(process_isolation), "tls": bool(tls),
            "compiled_skill_rpc": False, "native_model_agent_service": False,
            "native_full_model_gpu": False, "learned_actions": False,
            "browser_webgpu": False, "verified_native_merge": False}


def require_evidence(receipt, *claims):
    """Fixture claim check only; this function cannot certify stronger evidence."""
    e = receipt.get("evidence", {})
    for claim in claims:
        if claim in ("native_full_model_gpu", "learned_actions", "browser_webgpu", "verified_native_merge",
                     "compiled_skill_rpc", "native_model_agent_service", "two_physical_hosts"):
            raise ValueError(f"unmet evidence gate: {claim}; fixture harness cannot certify this claim")
        if claim == "two_physical_hosts":
            ok = e.get("physical_hosts", 0) >= 2
        else:
            ok = e.get(claim) is True
        if not ok:
            raise ValueError(f"unmet evidence gate: {claim}")


def experiment_plan(cases=None, *, seed=7, calls=8, tokens=512):
    """Frozen inputs, exact judge and shared budgets for local/network measurements."""
    cases = cases or [{"question": QUESTION, "values": [9, 2, 5], "factor": 7, "answer": 49}]
    body = {"schema": SCHEMA, "seed": seed, "cases": cases, "budget": {"calls": calls, "tokens": tokens},
            "judge": "exact-integer-v1", "arms": ["single-agent-local-tools", "scripted-network-routing",
                                                   "learned-specialist-delegation"],
            "metrics": list(REQUIRED_METRICS)}
    return {**body, "plan_id": digest(body)}


def compare_trials(plan, local, network):
    """Only matched trials may be compared; nulls remain unmeasured, not free costs."""
    if digest({k: v for k, v in plan.items() if k != "plan_id"}) != plan.get("plan_id"):
        raise ValueError("experiment plan changed")
    for arm, trial in zip(plan["arms"], (local, network)):
        if trial.get("plan_id") != plan["plan_id"] or trial.get("arm") != arm:
            raise ValueError("unmatched trial")
        if set(REQUIRED_METRICS) - set(trial.get("metrics", {})):
            raise ValueError("missing metric (use null for unmeasured)")
    missing = [k for k in REQUIRED_METRICS if any(t["metrics"][k] is None for t in (local, network))]
    return {"plan_id": plan["plan_id"], "local": local, "network": network,
            "pending_arms": plan["arms"][2:],
            "unmeasured": missing, "specialization_improvement_established": False,
            "note": "Matched fixture costs do not establish learned specialization or frontier equivalence."}


def _rss_bytes():
    n = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(n if sys.platform == "darwin" else n * 1024)


def memory_accounting(peers):
    """Per-process high-water RSS is not aggregate host/GPU peak memory."""
    return {"peer_peak_rss_bytes": {str(k): v["peak_rss_bytes"] for k, v in peers.items()},
            "operator_peak_rss_bytes": _rss_bytes(),
            "sum_peer_peak_rss_bytes": sum(v["peak_rss_bytes"] for v in peers.values()),
            "aggregate_host_peak_bytes": None, "aggregate_gpu_peak_bytes": None,
            "scope": "sum of process high-water RSS; peaks may occur at different times, shared pages overlap"}


def verify_trace(cards, pairs, pinned_ids, *, pinned_card_hashes=None):
    """Verify signed request/reply links with operator-pinned public cards only.

    This verifies the TTL envelope transcript, not model-selected actions or a
    compiled decoder's token transcript (the latter still needs msg_rt.certify).
    """
    if {c.get("agent_id") for c in cards} != set(pinned_ids):
        raise ValueError("cards differ from pinned identities")
    if pinned_card_hashes is not None and {c["agent_id"]: digest(c) for c in cards} != pinned_card_hashes:
        raise ValueError("cards differ from pinned card hashes")
    keys = MR.Ed25519Keys.from_cards(cards)
    seen = {}
    for request, reply in pairs:
        for envelope in (request, reply):
            if MR.check_fields(envelope) is not None or not keys.verify_history(envelope):
                raise ValueError("invalid signed envelope")
            if not envelope["ts"] < envelope["exp"]:
                raise ValueError("invalid envelope validity window")
        if request["kind"] != "ask" or reply["kind"] != "answer":
            raise ValueError("not a request/reply pair")
        if (reply["reply_to"] != request["id"] or reply["from"] != request["to"] or
                reply["to"] != request["from"]):
            raise ValueError("reply does not match request")
        h = digest([request, reply])
        if request["id"] in seen and seen[request["id"]] != h:
            raise ValueError("conflicting replay in trace")
        seen[request["id"]] = h
    return {"verified_pairs": len(seen), "trace_id": digest(pairs),
            "scope": "signed TTL envelope links; no learned-action or native execution certification"}


def fixture_runner(tokens, max_output):
    """Bounded fixture instruction set: [0,*numbers] sort; [1,a,b] add; [2,a,b] multiply.

    These host-language operators must never be relabeled as compiled skills.
    """
    if (not tokens or len(tokens) > 17 or not all(type(x) is int and 0 <= x <= 65535 for x in tokens)):
        raise ValueError("invalid fixture tokens")
    if tokens[0] == 0 and len(tokens) >= 2:
        out = sorted(tokens[1:])
    elif tokens[0] in (1, 2) and len(tokens) == 3:
        out = [tokens[1] + tokens[2] if tokens[0] == 1 else tokens[1] * tokens[2]]
    else:
        raise ValueError("unknown fixture instruction")
    if any(x >= 2 ** 24 for x in out):
        raise ValueError("fixture result outside TTL token range")
    return {"tokens": out[:max_output], "cut": len(out) > max_output, "backend": "fixture-cpu"}


def fixture_descriptor(skills):
    from . import native_capability as NC
    abi = {"fixture_only": True, "vocabulary": 65536, "capacity": 1024,
           "tokens": "0 sort; 1 add; 2 multiply", "max_inputs": 17}
    pins = {"fixture_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    d = {"protocol": "native-skill", "version": 1, "engine": "compiled-skill-rpc",
         "learned_delegation": False, "abi": abi, "abi_sha256": NC.digest(abi), "pins": pins,
         "identity_sha256": NC.digest({"pins": pins, "abi": abi}),
         "tokenizer_sha256": digest("fixture-integer-tokens-no-tokenizer"), "files": {},
         "skills": [{"name": s, "certified": False, "evidence": []} for s in skills]}
    return {**d, "descriptor_id": NC.digest(d)}


class _FaultTransport:
    """Userspace loss/latency only; never changes host networking or TLS validation."""

    def __init__(self, transport):
        self.transport = transport
        self.drop_requests = self.drop_replies = self.dropped = 0
        self.delay_seconds = 0

    def __getattr__(self, name):
        return getattr(self.transport, name)

    def send(self, envelope):
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        field = "drop_replies" if envelope.get("kind") == "answer" else "drop_requests"
        if getattr(self, field):
            setattr(self, field, getattr(self, field) - 1)
            self.dropped += 1
            return
        self.transport.send(envelope)


def _peer_worker(connection, root, me, key_data, descriptor, package_id=None):
    """Operator-controlled fixture process; native model loading is not permitted here."""
    tr = None
    try:
        require_cpu_fixture()
        from . import native_ttl as NT
        from . import ttl_net as TN
        root = Path(root)
        keys = MR.Ed25519Keys(key_data["agents"])
        key_path = root / "runtime_keys.json"
        MR.save_keys(key_path, keys)
        os.chmod(key_path, 0o600)
        (root / "context.json").write_text(json.dumps({"turns": [], "fixture": True}))
        tr = _FaultTransport(TN.HttpTransport(wait=0.1, max_queue=8, per_sender=4))
        calls = []

        def runner(tokens, max_output):
            calls.append(list(tokens))
            return fixture_runner(tokens, max_output)

        service = NT.NativeService(keys, me, [i for i in keys.ids() if i != me], tr, descriptor, runner,
                                   seen=MR.SeenSet(root / "seen.jsonl"), package_id=package_id)
        connection.send({"pid": os.getpid(), "card_body": service.card_body(),
                         "private_signing_indices": [j for j, k in keys.ssk.items() if k],
                         "private_identity_indices": list(keys.sk)})
        _worker_commands(connection, service, tr, root, calls)
    except Exception:
        connection.send({"worker_error": traceback.format_exc()})
    finally:
        if tr is not None:
            tr.close()
        connection.close()


def _worker_commands(connection, service, tr, root, calls):
    while True:
        if not connection.poll(0.01):
            service.serve_once()
            continue
        command = connection.recv()
        op = command["op"]
        try:
            if op == "stop":
                return
            if op == "publish":
                service.publish_card(command["card"])
                for card in command["peers"]:
                    if card["agent_id"] != service.id:
                        why = service.keys.update_card(card)
                        if why:
                            raise ValueError(why)
                result = {"ok": True}
            elif op == "request":
                options = {k: command[k] for k in ("nonce", "ticket_id", "deadline_ms") if k in command}
                env = service.request(command["card"], command["skill"], command["tokens"],
                                      max_output=command.get("max_output", 128),
                                      lifetime_ms=command.get("lifetime_ms", 60000), **options)
                result = {"request": env}
            elif op == "wait":
                result = {"reply": service.wait(command["request"], timeout=command.get("timeout", 2))}
            elif op == "resend":
                tr.send(command["request"])
                result = {"ok": True}
            elif op == "logical_retry":
                result = {"request": service.retry(command["request"])}
            elif op == "fault":
                for k in ("drop_requests", "drop_replies", "delay_seconds"):
                    if k in command:
                        if command[k] < 0 or command[k] > (0.2 if k == "delay_seconds" else 8):
                            raise ValueError("fault outside bounded fixture limit")
                        setattr(tr, k, command[k])
                result = {"ok": True}
            elif op == "raw_post":
                status, body = tr.raw_post(command["peer"], MR.canon(command["envelope"]),
                                           {"Prefer": "wait=0.2"})
                result = {"status": status, "body": json.loads(body)}
            elif op == "sign":
                signed = service.keys.sign(command["envelope"])
                service.records.append({"event": "operator-fixture-summary", "env": signed})
                result = {"envelope": signed}
            elif op == "local_fixture":
                result = _local_fixture(service, command["tokens"])
            elif op == "stats":
                result = {"pid": os.getpid(), "peak_rss_bytes": _rss_bytes(), "calls": calls,
                          "transport": dict(tr.stats), "injected_drops": tr.dropped,
                          "records": service.records}
                (root / "records.json").write_text(json.dumps(service.records, indent=2))
                (root / "context.json").write_text(json.dumps({"fixture": True, "turns": service.records}))
            else:
                raise ValueError(f"unknown peer command: {op}")
            connection.send(result)
        except (ValueError, TimeoutError) as exc:
            connection.send({"error": type(exc).__name__, "message": str(exc)})


def _local_fixture(service, tokens):
    from . import native_capability as NC
    if ("calc" not in {s["name"] for s in service.descriptor["skills"]} or
            not tokens or tokens[0] not in (1, 2)):
        raise ValueError("local fixture requires advertised calc")
    ext = {"version": 1, "capability_id": service.descriptor["descriptor_id"],
           "skill": "calc", "tokens": tokens, "max_output": 1,
           "source_package_id": service.package_id, "target_package_id": service.package_id}
    request = service.keys.sign(MR.envelope(service.id, service.id, "ask", [], 1,
                               {"calls": 0, "tokens": 1}, vocab=service.descriptor["tokenizer_sha256"],
                               ext={NC.EXT: ext, SCHEMA: {"fixture_local": True, "question_sha256": digest(QUESTION)}}))
    output = service.runner(tokens, 1)
    reply = service.keys.sign(MR.envelope(service.id, service.id, "answer", [],
                             vocab=service.descriptor["tokenizer_sha256"], reply_to=request["id"],
                             status="ok", cut=output["cut"], used={"calls": 0, "tokens": 0},
                             ext={NC.EXT: {**ext, "tokens": output["tokens"], "backend": "fixture-cpu",
                                          "request_sha256": MR.env_hash(request),
                                          "package_id": service.package_id,
                                          "learned_delegation": False}}))
    service.records.extend([{"event": "local-fixture-request", "env": request},
                            {"event": "local-fixture-reply", "env": reply}])
    return {"request": request, "reply": reply}


class PeerProcess:
    """One bounded spawned peer with a private key file/context and a separate TLS endpoint.

    A Pipe carries operator commands only. All peer-to-peer requests use TTL/TLS.
    The worker is a top-level function for spawn: no inherited sockets or model state.
    """

    def __init__(self, root, me, key_data, descriptor, worker, *, package_id=None):
        self.root, self.me = Path(root), me
        self.root.mkdir(mode=0o700, parents=True, exist_ok=False)
        os.chmod(self.root, 0o700)
        context = mp.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=worker, args=(child, str(self.root), me, key_data, descriptor, package_id),
                                       name=f"ttl-peer-{me}", daemon=True)
        self.process.start()
        child.close()
        try:
            self.ready = self.receive()
        except Exception:
            self.close()
            raise

    def receive(self, timeout=20):
        if not self.connection.poll(timeout):
            self.close()
            raise TimeoutError(f"peer {self.me} timed out")
        result = self.connection.recv()
        if "worker_error" in result:
            raise RuntimeError(result["worker_error"])
        return result

    def command(self, op, **kwargs):
        self.connection.send({"op": op, **kwargs})
        return self.receive()

    def close(self):
        if self.process.is_alive():
            try:
                self.connection.send({"op": "stop"})
            except (BrokenPipeError, OSError):
                pass
            self.process.join(2)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(2)
        self.connection.close()


class FixtureNetwork:
    """Two independent fixture peers; the operator owns identity keys off-peer."""

    def __init__(self, root, *, descriptors=None, package_id=None):
        require_cpu_fixture()
        self.root, self.peers = Path(root), {}
        self.root.mkdir(mode=0o700, parents=True, exist_ok=False)
        os.chmod(self.root, 0o700)
        self.operator = MR.Ed25519Keys.generate(range(2), signing=True)
        descriptors = descriptors or [fixture_descriptor((s,)) for s in ("calc", "sort")]
        if len(descriptors) != 2:
            raise ValueError("fixture requires exactly two peer descriptors")
        for j in range(2):
            self.operator.ensure_cert(j, "k1")
        MR.save_keys(self.root / "operator_keys.json", self.operator)
        os.chmod(self.root / "operator_keys.json", 0o600)
        try:
            for j, skills in enumerate((("calc",), ("sort",))):
                self.peers[j] = PeerProcess(self.root / f"peer{j}", j,
                    self.operator.only(j, identity=False).data(), descriptors[j], _peer_worker, package_id=package_id)
            self.cards = [self.operator.sign_card(j, p.ready["card_body"]) for j, p in self.peers.items()]
            write_receipt(self.root / "cards.json", self.cards)
            for j, peer in self.peers.items():
                result = peer.command("publish", card=self.cards[j], peers=self.cards)
                if result != {"ok": True}:
                    raise ValueError(result)
        except Exception:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        for peer in self.peers.values():
            peer.close()

    def request(self, source, destination, skill, tokens, **kw):
        return self.peers[source].command("request", card=self.cards[destination], skill=skill, tokens=tokens, **kw)

    def call(self, source, destination, skill, tokens, **kw):
        sent = self.request(source, destination, skill, tokens, **kw)
        if "error" in sent:
            raise ValueError(sent)
        got = self.peers[source].command("wait", request=sent["request"])
        if "error" in got:
            raise ValueError(got)
        return sent["request"], got["reply"]

    def stats(self):
        return {j: p.command("stats") for j, p in self.peers.items()}


def run_fixture(root, *, package_id=None, descriptors=None):
    """Smallest scripted development scenario plus matched local fixture baseline."""
    from . import native_capability as NC
    plan = experiment_plan()
    start = time.perf_counter()
    sorted_values = fixture_runner([0, 9, 2, 5], 3)["tokens"]
    subtotal = fixture_runner([1, *sorted_values[:2]], 1)["tokens"][0]
    local_answer = fixture_runner([2, subtotal, 7], 1)["tokens"][0]
    local_secs = time.perf_counter() - start
    with FixtureNetwork(root, package_id=package_id, descriptors=descriptors) as net:
        start = time.perf_counter()
        sort_pair = net.call(0, 1, "sort", [0, 9, 2, 5], max_output=3)
        values = sort_pair[1]["ext"][NC.EXT]["tokens"]
        add = net.peers[0].command("local_fixture", tokens=[1, *values[:2]])
        subtotal = add["reply"]["ext"][NC.EXT]["tokens"][0]
        mul = net.peers[0].command("local_fixture", tokens=[2, subtotal, 7])
        answer = mul["reply"]["ext"][NC.EXT]["tokens"][0]
        network_secs = time.perf_counter() - start
        pairs = [sort_pair, (add["request"], add["reply"]), (mul["request"], mul["reply"])]
        start = time.perf_counter()
        verification = verify_trace(net.cards, pairs, net.operator.ids().values())
        verify_secs = time.perf_counter() - start
        stats = net.stats()
        bound = {"question_sha256": digest(QUESTION), "trace_id": verification["trace_id"],
                 "package_id": package_id,
                 "answer_sha256": digest(answer),
                 "peer_logs": {str(j): digest(s["records"]) for j, s in stats.items()},
                 "descriptors": [c["ext"][NC.EXT]["descriptor_id"] for c in net.cards], "fixture": True}
        summary = net.peers[0].command("sign", envelope=MR.envelope(net.cards[0]["agent_id"],
            net.cards[0]["agent_id"], "answer", [], reply_to=mul["request"]["id"], status="ok", cut=False,
            used={"calls": 0, "tokens": 0}, ext={SCHEMA: bound}))["envelope"]
        isolated = (len({p.ready["pid"] for p in net.peers.values()}) == 2 and
                    all(p.ready["pid"] != os.getpid() and p.ready["private_identity_indices"] == [] and
                        p.ready["private_signing_indices"] == [j] for j, p in net.peers.items()))
        app_bytes = sum(s["transport"]["bytes_out"] for s in stats.values())
        metrics = {"exact_success": answer == 49, "calls": 3, "model_tokens": 0, "model_compute": 0,
                   "peak_memory_bytes": None, "latency_seconds": network_secs, "bytes": app_bytes,
                   "retries": sum(s["transport"]["retries"] for s in stats.values()), "failure_cost": 0,
                   "verification_seconds": verify_secs, "donation_seconds": None}
        local = {"plan_id": plan["plan_id"], "arm": plan["arms"][0], "metrics":
                 {**metrics, "exact_success": local_answer == 49, "latency_seconds": local_secs,
                  "bytes": 0, "retries": 0, "verification_seconds": None}}
        network = {"plan_id": plan["plan_id"], "arm": plan["arms"][1], "metrics": metrics}
        receipt = {"schema": SCHEMA, "question": QUESTION, "answer": answer,
                   "evidence": fixture_evidence(process_isolation=isolated, tls=True), "cards": net.cards,
                   "pairs": pairs, "verification": verification, "peer_stats": stats,
                   "summary": summary,
                   "memory": memory_accounting(stats), "comparison": compare_trials(plan, local, network),
                   "execution": "scripted fixture router and CPU operators; no model/GPU/browser job executed",
                   "transport_scope": "TLS 1.3 on 127.0.0.1; application bytes exclude TLS/network overhead"}
        write_receipt(Path(root) / "receipt.json", receipt)
        return receipt


def verify_fixture_receipt(receipt, pinned_ids, *, pinned_card_hashes, expected_package_id=None, question=QUESTION):
    """Check the signed task/trace/result/artifact binding, not evidence flags."""
    from . import native_capability as NC
    cards, pairs, summary = receipt["cards"], receipt["pairs"], receipt["summary"]
    verification = verify_trace(cards, pairs, pinned_ids, pinned_card_hashes=pinned_card_hashes)
    keys = MR.Ed25519Keys.from_cards(cards)
    if MR.check_fields(summary) or not keys.verify_history(summary):
        raise ValueError("invalid signed summary")
    if (summary["from"] != cards[0]["agent_id"] or summary["to"] != cards[0]["agent_id"] or
            summary.get("reply_to") != pairs[-1][0]["id"] or summary.get("status") != "ok"):
        raise ValueError("summary is not the caller's final result")
    for card in cards:
        descriptor = NC.discover(card, pinned_ids)
        if NC.package_of(card, descriptor) != expected_package_id:
            raise ValueError("peer package binding differs")
    expected = {"question_sha256": digest(question), "trace_id": verification["trace_id"],
                "package_id": expected_package_id,
                "answer_sha256": digest(receipt["answer"]), "fixture": True,
                "peer_logs": {str(j): digest(s["records"]) for j, s in receipt["peer_stats"].items()},
                "descriptors": [c["ext"][NC.EXT]["descriptor_id"] for c in cards]}
    if summary.get("ext", {}).get(SCHEMA) != expected:
        raise ValueError("task/trace/result/artifact binding differs")
    by_id = {c["agent_id"]: c["ext"][NC.EXT] for c in cards}
    if len(pairs) != 3 or receipt["answer"] != 49:
        raise ValueError("fixture exact judge failed")
    expected_tokens = [([0, 9, 2, 5], [2, 5, 9]), ([1, 2, 5], [7]), ([2, 7, 7], [49])]
    logs = {c["agent_id"]: receipt["peer_stats"].get(j, receipt["peer_stats"].get(str(j)))["records"]
            for j, c in enumerate(cards)}
    for (request, reply), (inputs, outputs) in zip(pairs, expected_tokens):
        if (request["ext"][NC.EXT]["tokens"] != inputs or reply["status"] != "ok" or
                reply["ext"][NC.EXT]["tokens"] != outputs):
            raise ValueError("fixture task/action/result chain differs")
        if not any(r.get("env") == request for r in logs[request["from"]]):
            raise ValueError("request missing from source log")
        if not any(r.get("env") == reply for r in logs[reply["from"]]):
            raise ValueError("reply missing from source log")
        if not any(r.get("env") == reply for r in logs[request["from"]]):
            raise ValueError("reply missing from caller log")
        d = by_id[request["to"]]
        if request["ext"][NC.EXT]["capability_id"] != d["descriptor_id"]:
            raise ValueError("request capability binding differs")
        if reply["status"] == "ok" and (reply["ext"][NC.EXT]["capability_id"] != d["descriptor_id"] or
                  reply["ext"][NC.EXT]["backend"] != "fixture-cpu" or
                  reply["ext"][NC.EXT].get("request_sha256") != MR.env_hash(request)):
            raise ValueError("fixture result capability/backend binding differs")
    return verification


def write_receipt(path, receipt):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", action="store_true", help="print the pinned experiment plan; no model/GPU work")
    p.add_argument("--fixture", type=Path, help="run the CPU-only two-process development fixture in a new directory")
    p.add_argument("--verify", type=Path, help="independently verify an existing fixture receipt")
    p.add_argument("--trusted-cards", type=Path, help="operator-pinned cards, separate from the supplied receipt")
    args = p.parse_args()
    if args.plan:
        print(json.dumps(experiment_plan(), indent=2))
    elif args.fixture:
        receipt = run_fixture(args.fixture)
        print(json.dumps({"receipt": str(args.fixture.resolve() / "receipt.json"),
                          "answer": receipt["answer"], "evidence": receipt["evidence"]}, indent=2))
    elif args.verify and args.trusted_cards:
        cards = json.loads(args.trusted_cards.read_text())
        receipt = json.loads(args.verify.read_text())
        print(json.dumps(verify_fixture_receipt(receipt, [c["agent_id"] for c in cards],
                         pinned_card_hashes={c["agent_id"]: digest(c) for c in cards}), indent=2))
    else:
        p.error("choose --plan, --fixture NEW_DIRECTORY, or --verify RECEIPT --trusted-cards CARDS")


if __name__ == "__main__":
    main()
