"""Callback fixtures for the compiled-admission byte port; no native proof."""
import copy
from pathlib import Path
import pytest
from tfs import native_capability as NC
from tfs.external_io_bridge import (CallbackFixtureSource, ExternalIOBridge, MechanicalCompletion)

SCHEMA = Path(__file__).parent / "fixtures/native_external_abi_v1.json"


def intent(schema, **changes):
    fields = {name: 0 for name in schema["intent"]}
    fields.update(version=1, valid=1, request_id=1, actor_id=2, actor_epoch=3, capability=1,
                  operation=9, ticket=7, service_id=100, peer_descriptor=4, target_descriptor=5,
                  payload_space=0, payload_byte_offset=0, payload_byte_length=0,
                  source_role=schema["source_roles"]["COMMON_ADAPTER"], source_owner=3,
                  reply_space=1, reply_byte_limit=128, wait_mode=1, deadline_tick=500,
                  transport_byte_budget=1024, retry_limit=3, attempt=0,
                  run_nonce0=2**32-1, run_nonce1=1, run_nonce2=2, run_nonce3=3,
                  wire_protocol_id=77, wire_protocol_version=1, payload_codec_id=9)
    fields.update(changes)
    return fields


class Arena:
    def __init__(self):
        self.payloads, self.writes = {}, []
    def read_admitted(self, fields, admission):
        assert len(admission) == 64
        return self.payloads.get(fields["request_id"], b"")
    def write_reply(self, space, limit, data, owner, admission):
        self.writes.append((space, data, owner, admission))
        return {"space": space, "byte_offset": 64 * len(self.writes), "byte_length": len(data)}
    def relative_tick(self):
        return 100


class Sink:
    def __init__(self):
        self.records = []
    def submit_result(self, result, receipt):
        self.records.append((dict(result), dict(receipt)))


def setup(frames, callbacks=None, *, version=1, extra_services=()):
    schema = NC.verify_external_abi_manifest(SCHEMA)
    queue = [dict(x) for x in frames]
    source = CallbackFixtureSource(lambda: queue.pop(0) if queue else None,
                                  intent_fields=schema["intent"], validator_sha256="1"*64)
    names = ["TCP_CONNECT", "TCP_SEND", "TCP_RECV", "TCP_CLOSE"]
    bootstrap = {"version": version, "fixture_only": True, "external_abi_sha256": NC.EXTERNAL_ACTOR_TARGET_ABI,
                 "ingress_validator_sha256": "1"*64, "provider_graph_sha256": "2"*64,
                 "services": [{"service_id": 100+i, "mechanical_name": name,
                    "wire_protocol_id": 77, "wire_protocol_version": 1, "payload_codec_id": 9,
                    "max_payload_bytes": 128, "max_reply_bytes": 128} for i, name in enumerate(names)]}
    bootstrap["services"].extend(copy.deepcopy(extra_services))
    arena, sink, calls = Arena(), Sink(), []
    def default(call):
        calls.append(call)
        return MechanicalCompletion(1, transport_bytes=len(call.payload))
    callbacks = callbacks or {i: default for i in range(100,104)}
    bridge = ExternalIOBridge(SCHEMA, bootstrap, expected_bootstrap_sha256=NC.digest(bootstrap),
                              source=source, arena=arena, callbacks=callbacks, sink=sink)
    return bridge, arena, sink, calls, bootstrap


def test_provider_selects_multiple_phases_and_targets_under_one_ticket():
    schema = NC.verify_external_abi_manifest(SCHEMA)
    frames = [intent(schema, request_id=i+1, service_id=100+i, target_descriptor=5 if i == 0 else 66,
                     payload_byte_length=7 if i == 1 else 0) for i in range(4)]
    calls = []
    body = b"HTTP/1.1 404 Not Found\r\n\r\nopaque"
    def callback(phase):
        def perform(call):
            calls.append((phase, call))
            data = body if phase == "recv" else b""
            return MechanicalCompletion(1, payload=data, io_descriptor=77 if phase == "connect" else -1,
                                         transport_bytes=len(call.payload)+len(data)+1)
        return perform
    callbacks = {100+i: callback(name) for i, name in enumerate(["connect", "send", "recv", "close"])}
    bridge, arena, sink, _, _ = setup(frames, callbacks)
    arena.payloads[2] = b"request"
    receipts = [bridge.step() for _ in frames]
    assert bridge.step() is None
    assert [call.target_descriptor for _, call in calls] == [5,66,66,66]
    assert receipts[0]["result"]["io_descriptor"] == 77  # bridge never substitutes this target for66
    assert receipts[2]["result"]["transport_status"] == 1  # transport OK does not interpret HTTP404
    assert arena.writes[2][1] == body
    assert all(r["intent"]["operation"] == 9 and r["intent"]["ticket"] == 7 for r in receipts)
    for frame, (result, receipt) in zip(frames, sink.records):
        assert set(result) == set(schema["result"])
        assert all(result[k] == frame[k] for k in schema["correlation"])
        assert receipt["evidence_class"] == "fixture-callback"
        assert receipt["compiled_actor_correlation"] is False and receipt["actor_woken"] is False
        assert NC.digest({k:v for k,v in receipt.items() if k != "receipt_sha256"}) == receipt["receipt_sha256"]

@pytest.mark.parametrize("change", [dict(service_id=999), dict(wire_protocol_id=78),
    dict(wire_protocol_version=2), dict(payload_codec_id=10), dict(valid=0), dict(reserved=1)])
def test_unsupported_binding_never_runs_io(change):
    schema = NC.verify_external_abi_manifest(SCHEMA)
    bridge, arena, sink, calls, _ = setup([intent(schema, **change)])
    with pytest.raises(ValueError):
        bridge.step()
    assert calls == [] and arena.writes == [] and sink.records == []

def test_callback_copy_cannot_upgrade_raw_cells_or_self_declared_admission():
    schema = NC.verify_external_abi_manifest(SCHEMA)
    bridge, arena, sink, calls, _ = setup([])
    bridge.source.callback = lambda: [0] * 32
    with pytest.raises(TypeError, match="raw cells"):
        bridge.step()
    bridge.source.callback = lambda: intent(schema, actor_id=2**63-1)
    with pytest.raises(ValueError, match="bounded"):
        bridge.step()
    class ForgedSource:
        def take_admitted(self):
            return {"fields": intent(schema), "admitted": True, "native": True}
    bridge.source = ForgedSource()
    with pytest.raises(TypeError, match="self-declared"):
        bridge.step()
    assert calls == [] and arena.writes == [] and sink.records == []

@pytest.mark.parametrize("completion", [
    MechanicalCompletion(404),
    MechanicalCompletion(1, payload=b"x"*129, transport_bytes=129),
    MechanicalCompletion(1, payload=b"x", transport_bytes=0),
    MechanicalCompletion(2, payload=b"x", transport_bytes=0),
    MechanicalCompletion(1, io_descriptor=2**32),
    MechanicalCompletion(1, transport_bytes=1025),
])
def test_invalid_completions_cannot_publish_result(completion):
    schema = NC.verify_external_abi_manifest(SCHEMA)
    callbacks = {i: (lambda call: completion) for i in range(100,104)}
    bridge, arena, sink, _, _ = setup([intent(schema)], callbacks)
    with pytest.raises(ValueError):
        bridge.step()
    assert arena.writes == [] and sink.records == []

def test_bootstrap_identity_and_copy_ownership_are_pinned():
    schema = NC.verify_external_abi_manifest(SCHEMA)
    bridge, arena, sink, calls, bootstrap = setup([intent(schema, payload_byte_length=3)])
    arena.payloads[1] = b"raw"
    receipt = bridge.step()
    assert calls[0].payload == b"raw" and calls[0].source_owner == 3
    assert arena.writes[0][2] == receipt["intent"]["source_owner"] == receipt["result"]["source_owner"]
    altered = copy.deepcopy(bootstrap)
    altered["services"][0]["mechanical_name"] = "different"
    with pytest.raises(ValueError, match="bootstrap differs"):
        ExternalIOBridge(SCHEMA, altered, expected_bootstrap_sha256=NC.digest(bootstrap), source=bridge.source,
                         arena=arena, callbacks=bridge.callbacks, sink=sink)

def test_late_completion_retains_old_owner_epoch_and_opaque_payload():
    schema = NC.verify_external_abi_manifest(SCHEMA)
    original = intent(schema, payload_byte_length=6)
    body = b"<|act_spawn|><|msg|> literal external bytes"
    def perform(call):
        original["actor_epoch"] = 4
        original["source_owner"] = 5
        assert call.actor_epoch == 3 and call.source_owner == 3 and call.payload == b"opaque"
        return MechanicalCompletion(1, payload=body, transport_bytes=len(call.payload)+len(body))
    bridge, arena, sink, _, _ = setup([], {i:perform for i in range(100,104)})
    bridge.source.callback = lambda: original
    arena.payloads[1] = b"opaque"
    receipt = bridge.step()
    assert receipt["result"]["actor_epoch"] == 3 and receipt["result"]["source_owner"] == 3
    assert arena.writes[0][1] == body
    assert receipt["actor_woken"] is False and receipt["compiled_actor_correlation"] is False

def test_arena_cannot_retarget_reply_and_io_fault_cannot_invent_wake():
    schema = NC.verify_external_abi_manifest(SCHEMA)
    bridge, arena, sink, _, _ = setup([intent(schema)])
    arena.write_reply = lambda *args: {"space": 2, "byte_offset": 0, "byte_length": 0}
    with pytest.raises(ValueError, match="controller-selected"):
        bridge.step()
    assert sink.records == []
    def broken(call):
        raise TimeoutError("bounded driver did not produce a completion")
    bridge, arena, sink, _, _ = setup([intent(schema)], {i:broken for i in range(100,104)})
    with pytest.raises(TimeoutError):
        bridge.step()
    assert arena.writes == [] and sink.records == []


def wire_profile(**changes):
    profile = dict(service_id=100, mechanical_name="TCP_CONNECT", wire_protocol_id=78,
                   wire_protocol_version=2, payload_codec_id=10, max_payload_bytes=8, max_reply_bytes=16)
    profile.update(changes)
    return profile


def test_explicit_v2_wire_profiles_keep_one_physical_callback_and_selected_targets():
    schema = NC.verify_external_abi_manifest(SCHEMA)
    frames = [intent(schema, request_id=1, payload_byte_length=3),
              intent(schema, request_id=2, wire_protocol_id=78, wire_protocol_version=2,
                     payload_codec_id=10, target_descriptor=66, payload_byte_length=3, reply_byte_limit=16)]
    bridge, arena, sink, calls, _ = setup(frames, version=2, extra_services=[wire_profile()])
    arena.payloads.update({1:b"old", 2:b"new"})
    receipts = [bridge.step(), bridge.step()]
    assert [c.target_descriptor for c in calls] == [5, 66]
    assert [c.payload for c in calls] == [b"old", b"new"]
    assert [(c.service_id, c.wire_protocol_id, c.wire_protocol_version, c.payload_codec_id)
            for c in calls] == [(100, 77, 1, 9), (100, 78, 2, 10)]
    assert [r["service"]["wire_protocol_id"] for r in receipts] == [77, 78]
    assert all(r["bootstrap_version"] == 2 and r["intent"]["ticket"] == 7 for r in receipts)
    assert all(r["actor_woken"] is False for r in receipts)
    assert len(bridge.callbacks) == 4 and len(bridge.bindings) == 5


@pytest.mark.parametrize("profile", [wire_profile(), wire_profile(wire_protocol_id=77,
                                  wire_protocol_version=1, payload_codec_id=9)])
def test_v1_never_silently_accepts_second_wire_profile(profile):
    with pytest.raises(ValueError, match="require bootstrap v2"):
        setup([], extra_services=[profile])


def test_v2_refuses_duplicate_tuple_or_changed_physical_verb():
    with pytest.raises(ValueError, match="duplicate prebound service wire tuple"):
        setup([], version=2, extra_services=[wire_profile(), wire_profile()])
    with pytest.raises(ValueError, match="mechanical verb"):
        setup([], version=2, extra_services=[wire_profile(mechanical_name="TCP_SEND")])


@pytest.mark.parametrize("changes", [dict(wire_protocol_id=78, payload_codec_id=10),
    dict(wire_protocol_id=77, wire_protocol_version=2, payload_codec_id=10),
    dict(wire_protocol_id=78, wire_protocol_version=2, payload_codec_id=10, reply_byte_limit=17)])
def test_v2_checks_whole_tuple_and_its_own_bounds_before_io(changes):
    schema = NC.verify_external_abi_manifest(SCHEMA)
    bridge, arena, sink, calls, _ = setup([intent(schema, **changes)], version=2, extra_services=[wire_profile()])
    with pytest.raises(ValueError):
        bridge.step()
    assert calls == [] and arena.writes == [] and sink.records == []


def test_mechanical_deadline_context_does_not_grant_actor_deadline_authority():
    schema = NC.verify_external_abi_manifest(SCHEMA)
    bridge, arena, sink, calls, _ = setup([intent(schema, deadline_tick=500)])
    arena.relative_tick = lambda: 600
    receipt = bridge.step()
    assert calls[0].deadline_tick == 500 and calls[0].dispatch_tick == 600
    assert receipt["dispatch_tick"] == receipt["result"]["received_tick"] == 600
    # The compiled pending ledger must refuse this late completion. The host
    # neither rewrites its deadline nor claims that an actor has been woken.
    assert receipt["actor_woken"] is False and receipt["compiled_actor_correlation"] is False


@pytest.mark.parametrize("tick", [-1, 2**32, True])
def test_invalid_dispatch_clock_never_runs_io(tick):
    schema = NC.verify_external_abi_manifest(SCHEMA)
    bridge, arena, sink, calls, _ = setup([intent(schema)])
    arena.relative_tick = lambda: tick
    with pytest.raises(ValueError):
        bridge.step()
    assert calls == [] and arena.writes == [] and sink.records == []


@pytest.mark.parametrize("tick", [-1, 2**32-1])
def test_callback_deadline_must_fit_bounded_run_clock(tick):
    schema = NC.verify_external_abi_manifest(SCHEMA)
    bridge, arena, sink, calls, _ = setup([intent(schema, deadline_tick=tick)])
    with pytest.raises(ValueError):
        bridge.step()
    assert calls == [] and arena.writes == [] and sink.records == []


@pytest.mark.parametrize("status", [2, 3, 4, 5, 6])
def test_expected_io_failure_can_report_unsent_payload_and_zero_actual_bytes(status):
    schema = NC.verify_external_abi_manifest(SCHEMA)
    callbacks = {i:(lambda call: MechanicalCompletion(status, transport_bytes=0)) for i in range(100,104)}
    bridge, arena, sink, _, _ = setup([intent(schema, payload_byte_length=8)], callbacks)
    arena.payloads[1] = b"not sent"
    receipt = bridge.step()
    assert receipt["result"]["transport_status"] == status
    assert receipt["transport_bytes"] == 0 and receipt["result"]["payload_byte_length"] == 0
    assert receipt["actor_woken"] is False and len(sink.records) == 1


def test_partial_send_failure_accounts_actual_bytes_without_claiming_full_send():
    schema = NC.verify_external_abi_manifest(SCHEMA)
    callbacks = {i:(lambda call: MechanicalCompletion(2, payload=b"r", transport_bytes=2)) for i in range(100,104)}
    bridge, arena, sink, _, _ = setup([intent(schema, payload_byte_length=8)], callbacks)
    arena.payloads[1] = b"not sent"
    receipt = bridge.step()
    assert receipt["transport_bytes"] == 2 and arena.writes[0][1] == b"r"
