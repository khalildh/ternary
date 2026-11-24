"""CPU-only receipts/process orchestration; no model/GPU training evidence."""

import copy
import os
import time
from pathlib import Path

import pytest

from tfs import lifecycle_network as L
from tfs import msg_rt as MR


@pytest.fixture(scope="module", autouse=True)
def cpu_only():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TERN_NO_GPU", "1")
        yield


def test_fixture_refuses_unprotected_execution(monkeypatch, tmp_path):
    monkeypatch.delenv("TERN_NO_GPU")
    with pytest.raises(RuntimeError, match="require TERN_NO_GPU=1"):
        L.FixtureNetwork(tmp_path / "forbidden")
    assert not (tmp_path / "forbidden").exists()


def test_frozen_experiment_and_missing_costs():
    plan = L.experiment_plan()
    trials = [{"plan_id": plan["plan_id"], "arm": arm,
               "metrics": dict.fromkeys(L.REQUIRED_METRICS)} for arm in plan["arms"][:2]]
    got = L.compare_trials(plan, *trials)
    assert got["unmeasured"] == list(L.REQUIRED_METRICS)
    assert not got["specialization_improvement_established"]
    assert got["pending_arms"] == ["learned-specialist-delegation"]
    changed = copy.deepcopy(plan)
    changed["budget"]["calls"] += 1
    with pytest.raises(ValueError, match="plan changed"):
        L.compare_trials(changed, *trials)
    trials[1]["plan_id"] = "other"
    with pytest.raises(ValueError, match="unmatched"):
        L.compare_trials(plan, *trials)


def test_fixture_evidence_cannot_be_promoted_by_labels():
    r = {"evidence": L.fixture_evidence(process_isolation=True, tls=True)}
    L.require_evidence(r, "process_isolation", "tls")
    for claim in ("native_full_model_gpu", "learned_actions", "browser_webgpu", "verified_native_merge",
                  "two_physical_hosts"):
        with pytest.raises(ValueError, match="unmet evidence gate"):
            L.require_evidence(r, claim)
    r["evidence"]["learned_actions"] = True
    with pytest.raises(ValueError, match="cannot certify"):
        L.require_evidence(r, "learned_actions")
    r["evidence"]["fixture"] = False
    with pytest.raises(ValueError, match="cannot certify"):
        L.require_evidence(r, "learned_actions")


def signed_pair():
    keys = MR.Ed25519Keys.generate(range(2), signing=True)
    cards = [keys.card(j, f"a{j}", "fixture", "fixture", ["ask"], []) for j in range(2)]
    req = keys.only(0, identity=False).sign(MR.envelope(keys.ids()[0], keys.ids()[1], "ask", [9, 2, 5], 1,
                                                       {"calls": 1, "tokens": 10}))
    rep = keys.only(1, identity=False).sign(MR.envelope(keys.ids()[1], keys.ids()[0], "answer", [2, 5, 9],
                                                       reply_to=req["id"], status="ok", cut=False,
                                                       used={"calls": 1, "tokens": 3}))
    return keys, cards, req, rep


def test_signed_trace_needs_no_private_keys_and_rejects_tampering():
    keys, cards, req, rep = signed_pair()
    assert L.verify_trace(cards, [(req, rep), (req, rep)], keys.ids().values())["verified_pairs"] == 1
    with pytest.raises(ValueError, match="invalid signed"):
        L.verify_trace(cards, [(req, {**rep, "body": [2, 6, 9]})], keys.ids().values())
    with pytest.raises(ValueError, match="pinned identities"):
        L.verify_trace(cards, [(req, rep)], [req["from"]])
    mismatched = keys.only(1, identity=False).sign({**rep, "reply_to": "0" * 32})
    with pytest.raises(ValueError, match="does not match"):
        L.verify_trace(cards, [(req, mismatched)], keys.ids().values())


def test_fixture_runner_is_explicit_and_bounded():
    assert L.fixture_runner([0, 9, 2, 5], 9) == {"tokens": [2, 5, 9], "cut": False, "backend": "fixture-cpu"}
    assert L.fixture_runner([1, 2, 5], 1)["tokens"] == [7]
    assert L.fixture_runner([2, 7, 7], 1)["tokens"] == [49]
    assert L.fixture_runner([0, 9, 2, 5], 2)["cut"]
    for x in ([], [True, 1], [3, 1], [2, 65535, 65535], [0, *range(17)]):
        with pytest.raises(ValueError):
            L.fixture_runner(x, 5)


@pytest.fixture(scope="module")
def network(tmp_path_factory):
    root = Path(os.environ["TERN_LIFECYCLE_RECEIPTS"]) if os.environ.get("TERN_LIFECYCLE_RECEIPTS") else (
        tmp_path_factory.mktemp("lifecycle") / "peers")
    with L.FixtureNetwork(root) as net:
        net.failure_receipts = []
        yield net
        L.write_receipt(root / "failure_receipts.json", {"schema": L.SCHEMA,
            "evidence": L.fixture_evidence(process_isolation=True, tls=True), "cases": net.failure_receipts,
            "cards": net.cards, "peer_stats": net.stats()})


def test_two_process_smallest_fixture_and_independent_verifier(tmp_path):
    receipt = L.run_fixture(tmp_path / "run")
    assert receipt["answer"] == 49
    assert receipt["evidence"]["process_isolation"] and receipt["evidence"]["tls"]
    assert receipt["evidence"]["physical_hosts"] == 1
    ids = [c["agent_id"] for c in receipt["cards"]]
    hashes = {c["agent_id"]: L.digest(c) for c in receipt["cards"]}
    assert L.verify_fixture_receipt(receipt, ids, pinned_card_hashes=hashes)["verified_pairs"] == 3
    wrong = copy.deepcopy(receipt)
    wrong["answer"] = 50
    with pytest.raises(ValueError, match="binding differs"):
        L.verify_fixture_receipt(wrong, ids, pinned_card_hashes=hashes)
    wrong["cards"][0]["name"] = "replacement"
    with pytest.raises(ValueError, match="pinned card hashes"):
        L.verify_fixture_receipt(wrong, ids, pinned_card_hashes=hashes)
    assert receipt["memory"]["aggregate_host_peak_bytes"] is None
    assert len({s["pid"] for s in receipt["peer_stats"].values()}) == 2
    assert all(s["pid"] != os.getpid() for s in receipt["peer_stats"].values())


def wait_for(predicate, timeout=2):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        result = predicate()
        if result:
            return result
        time.sleep(0.02)
    raise AssertionError("fixture condition timed out")


def test_disconnect_retry_and_lost_reply_idempotency(network):
    net = network
    before = len(net.peers[1].command("stats")["calls"])
    net.peers[0].command("fault", drop_requests=1, delay_seconds=0.01)
    request = net.request(0, 1, "sort", [0, 8, 3, 6], max_output=3)["request"]
    assert net.peers[0].command("wait", request=request, timeout=0.04)["error"] == "TimeoutError"
    net.peers[0].command("resend", request=request)
    reply = net.peers[0].command("wait", request=request)["reply"]
    assert reply["status"] == "ok"
    assert len(net.peers[1].command("stats")["calls"]) == before + 1
    net.peers[0].command("fault", delay_seconds=0)
    net.peers[1].command("fault", drop_replies=1)
    request = net.request(0, 1, "sort", [0, 7, 3, 6], max_output=3)["request"]
    wait_for(lambda: len(net.peers[1].command("stats")["calls"]) == before + 2)
    assert net.peers[0].command("wait", request=request, timeout=0.04)["error"] == "TimeoutError"
    net.peers[0].command("resend", request=request)
    reply = net.peers[0].command("wait", request=request)["reply"]
    net.peers[0].command("resend", request=request)
    repeated = net.peers[0].command("wait", request=request)["reply"]
    assert repeated == reply
    assert len(net.peers[1].command("stats")["calls"]) == before + 2
    net.failure_receipts.append({"case": "disconnect-latency-lostreply-retry-idempotency", "request": request,
                                 "reply": reply, "repeated": repeated, "executions": 2,
                                 "scope": "two different requests each execute once"})


def bad_request(net, mutate):
    net.peers[0].command("fault", drop_requests=1)
    request = net.request(0, 1, "sort", [0, 8, 3, 6], max_output=3)["request"]
    mutate(request)
    signed = net.peers[0].command("sign", envelope=request)["envelope"]
    response = net.peers[0].command("raw_post", peer=net.cards[1]["agent_id"], envelope=signed)
    if response["status"] == 200:
        return signed, response["body"]
    assert response["status"] == 202
    record = wait_for(lambda: next((r for r in net.peers[1].command("stats")["records"]
        if r.get("event") == "replied" and r.get("env", {}).get("reply_to") == signed["id"]), None))
    return signed, record["env"]


@pytest.mark.parametrize("failure", ["expiry", "budget", "unavailable", "version"])
def test_signed_failures_do_not_execute(network, failure):
    from tfs import native_capability as NC
    before = len(network.peers[1].command("stats")["calls"])

    def mutate(request):
        if failure == "expiry":
            request["ts"], request["exp"] = MR.now_ms() - 20, MR.now_ms() - 10
        elif failure == "budget":
            request["budget"]["tokens"] = 0
        elif failure == "unavailable":
            request["ext"][NC.EXT]["skill"] = "calc"
        else:
            request["ext"][NC.EXT]["version"] = 999

    request, reply = bad_request(network, mutate)
    assert reply["status"] == "fail"
    assert reply["error"] == {"expiry": "stale", "budget": "budget_exhausted", "unavailable": "kind_not_accepted",
                              "version": "version_unsupported"}[failure]
    assert len(network.peers[1].command("stats")["calls"]) == before
    assert L.verify_trace(network.cards, [(request, reply)], [c["agent_id"] for c in network.cards])
    network.failure_receipts.append({"case": failure, "request": request, "reply": reply, "executions": 0})


def test_forgery_rejected_by_tls_receiver_and_unadvertised_skill(network):
    request, _reply = network.call(0, 1, "sort", [0, 3, 2], max_output=2)
    forged = {**request, "body": [999]}
    result = network.peers[0].command("raw_post", peer=network.cards[1]["agent_id"], envelope=forged)
    assert result["status"] == 401 and "sig" not in result["body"]
    assert network.request(0, 1, "calc", [1, 1, 1])["error"] == "ValueError"
    network.failure_receipts.append({"case": "forgery", "request": forged, "unsigned_http_refusal": result})


def test_changed_signed_replay_cannot_consume_cached_success(network):
    from tfs import native_capability as NC
    request, original = network.call(0, 1, "sort", [0, 4, 2], max_output=2)
    before = len(network.peers[1].command("stats")["calls"])
    changed = copy.deepcopy(request)
    changed["ext"][NC.EXT]["tokens"] = [0, 9, 1]
    changed = network.peers[0].command("sign", envelope=changed)["envelope"]
    network.peers[0].command("resend", request=changed)
    got = network.peers[0].command("wait", request=changed, timeout=0.15)
    assert got["error"] == "TimeoutError"
    refused = wait_for(lambda: next((r["env"] for r in network.peers[1].command("stats")["records"]
        if r.get("env", {}).get("reply_to") == request["id"] and r["env"].get("error") == "replayed"), None))
    assert len(network.peers[1].command("stats")["calls"]) == before
    assert original["ext"][NC.EXT]["request_sha256"] == MR.env_hash(request)
    network.failure_receipts.append({"case": "changed-signed-replay", "request": changed,
        "original_reply": original, "signed_refusal": refused,
        "scope": "HTTP may retain old same-ID reply; caller rejects mismatched signed request hash", "executions": 0})


def test_physical_and_logical_retry_layers_remain_distinct(network):
    from tfs import native_capability as NC
    before = len(network.peers[1].command("stats")["calls"])
    nonce = [7, 11, 13, 17]
    request = network.request(0, 1, "sort", [0, 6, 2], max_output=2, nonce=nonce, ticket_id=23,
                              deadline_ms=MR.now_ms() + 3000)["request"]
    reply = network.peers[0].command("wait", request=request)["reply"]
    network.peers[0].command("resend", request=request)
    same = network.peers[0].command("wait", request=request)["reply"]
    assert same == reply
    retry = network.peers[0].command("logical_retry", request=request)["request"]
    reused = network.peers[0].command("wait", request=retry)["reply"]
    assert retry["id"] != request["id"]
    assert retry["ext"][NC.EXT]["ticket"] == request["ext"][NC.EXT]["ticket"]
    assert retry["ext"][NC.EXT]["ticket"]["nonce"] == nonce
    assert retry["ext"][NC.EXT]["ticket"]["ticket_id"] == 23
    assert reply["ext"][NC.EXT]["execution_reused"] is False
    assert reused["ext"][NC.EXT]["execution_reused"] is True
    assert reused["ext"][NC.EXT]["intent_sha256"] == reply["ext"][NC.EXT]["intent_sha256"]
    assert len(network.peers[1].command("stats")["calls"]) == before + 1
    network.peers[0].command("fault", drop_requests=1)
    changed = network.peers[0].command("logical_retry", request=request)["request"]
    changed["ext"][NC.EXT]["tokens"] = [0, 8, 1]
    changed = network.peers[0].command("sign", envelope=changed)["envelope"]
    network.peers[0].command("resend", request=changed)
    refused = network.peers[0].command("wait", request=changed)["reply"]
    assert refused["error"] == "replayed"
    assert len(network.peers[1].command("stats")["calls"]) == before + 1
    other = network.request(0, 1, "sort", [0, 7, 1], max_output=2, nonce=nonce, ticket_id=24,
                            deadline_ms=MR.now_ms() + 3000)["request"]
    other_reply = network.peers[0].command("wait", request=other)["reply"]
    assert other_reply["ext"][NC.EXT]["execution_reused"] is False
    assert len(network.peers[1].command("stats")["calls"]) == before + 2
    network.failure_receipts.append({"case": "physical-and-logical-ticket-retries",
        "pairs": [(request, reply), (retry, reused), (changed, refused), (other, other_reply)],
        "run_nonce": nonce, "ticket_ids": [23, 24], "executions": 2,
        "ticket_layer": "typed-rpc-host-transport", "compiled_actor_ticket_idempotency": False,
        "gap": "bounded in-process transport cache; compiled actor ledger/restart behavior still pending"})


def test_remote_special_tokens_are_quoted_data(network):
    from tfs import msg as M
    from tfs import native_capability as NC
    from tfs import native_ttl as NT
    lay = M.Layout(70, P=2, D=1)
    request, reply = network.call(0, 1, "sort", [0, lay.OPEN, lay.END, lay.ACK, lay.EOT, 0, 9], max_output=6)
    page = NT.quoted_page(reply, lay)
    assert page == [lay.ACK, lay.Q, 9, lay.Q, lay.Q, lay.Q, lay.Q]
    network.failure_receipts.append({"case": "quotation", "request": request, "reply": reply, "page": page})


def test_unavailable_peer_has_bounded_deadline(tmp_path):
    with L.FixtureNetwork(tmp_path / "unavailable") as net:
        net.peers[1].close()
        start = time.monotonic()
        request = net.request(0, 1, "sort", [0, 3, 2], max_output=2, lifetime_ms=120)["request"]
        got = net.peers[0].command("wait", request=request, timeout=0.2)
        assert got["error"] == "TimeoutError"
        assert time.monotonic() - start < 2
        if os.environ.get("TERN_LIFECYCLE_RECEIPTS"):
            L.write_receipt(Path(os.environ["TERN_LIFECYCLE_RECEIPTS"]) / "unavailable_peer_receipt.json",
                {"case": "stopped-peer", "request": request, "outcome": got,
                 "elapsed_seconds": time.monotonic() - start, "cards": net.cards,
                 "evidence": L.fixture_evidence(process_isolation=True, tls=True)})
