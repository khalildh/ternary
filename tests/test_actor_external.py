"""Exact ABI bounds and physical ingress before host/circuit narrowing."""
import os
import json
import subprocess
import sys

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs.actor_artifact import WireGraph
from tfs.actor_external import INTENT as I, RESULT as R, manifest


@pytest.fixture(scope="module")
def validator(tmp_path_factory):
    path = tmp_path_factory.mktemp("external_validator")
    result = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/actor_external_validate_export.tern"),
                             str(path)], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return WireGraph(path)


def records():
    intent, result = np.zeros(32, np.int64), np.zeros(24, np.int64)
    for key, value in dict(version=1, valid=1, request_id=9, actor_id=2, actor_epoch=1, capability=3,
                           operation=1, ticket=7, service_id=1, peer_descriptor=4, target_descriptor=-1,
                           payload_space=0, payload_byte_offset=32, payload_byte_length=16,
                           source_role=0, source_owner=2, reply_space=1, reply_byte_limit=64,
                           wait_mode=1, deadline_tick=500, transport_byte_budget=1024, retry_limit=3,
                           attempt=1, run_nonce0=4294967295, run_nonce1=1, run_nonce2=2, run_nonce3=3,
                           wire_protocol_id=8, wire_protocol_version=1, payload_codec_id=2).items():
        intent[I[key]] = value
    for key, value in dict(version=1, valid=1, request_id=9, actor_id=2, actor_epoch=1, ticket=7,
                           transport_status=1, peer_descriptor=4, source_owner=2, payload_space=1,
                           payload_byte_offset=64, payload_byte_length=32, received_tick=100,
                           evidence_ref=4, run_nonce0=4294967295, run_nonce1=1, run_nonce2=2, run_nonce3=3,
                           io_descriptor=11, wire_protocol_id=8, wire_protocol_version=1, payload_codec_id=2).items():
        result[R[key]] = value
    return intent, result


def evaluate(net, intent, result, tick=100, capacities=None):
    return net.step(np.r_[intent, result, tick, np.full(8, 4096) if capacities is None else capacities])


def test_schema_offsets_and_valid_records(validator):
    schema = manifest()
    assert len(schema["intent"]) == 32 and len(schema["result"]) == 24
    assert I["reserved"] == 31 and R["io_descriptor"] == 19
    assert [I[f"run_nonce{i}"] for i in range(4)] == [24, 25, 26, 27]
    assert [R[f"run_nonce{i}"] for i in range(4)] == [14, 15, 17, 18]
    assert schema["canonical"]["reserved"] == 0 and schema["sha256"]
    assert json.loads((ROOT / "docs/actor_external_abi_v1.json").read_text()) == schema
    assert evaluate(validator, *records()).tolist() == [1, 1, 0, 0]


@pytest.mark.parametrize("field,value", [("reserved", 1), ("version", 2), ("valid", 2),
    ("request_id", 0), ("actor_id", 8), ("deadline_tick", 99), ("deadline_tick", 2147483648),
    ("retry_limit", 17), ("attempt", 4), ("transport_byte_budget", 15),
    ("payload_byte_offset", 4095), ("payload_byte_length", 65537), ("run_nonce3", 4294967296)])
def test_intent_rejects_bounds_before_publish(validator, field, value):
    intent, result = records()
    intent[I[field]] = value
    output = evaluate(validator, intent, result)
    assert output[0] == 0 and output[2] > 0


@pytest.mark.parametrize("field,value", [("reserved", 1), ("version", 2), ("transport_status", 7),
    ("received_tick", 101), ("received_tick", 2147483648), ("io_descriptor", 4294967296),
    ("payload_byte_offset", 4090), ("payload_byte_length", 65537), ("source_owner", 32)])
def test_results_reject_malformed_transport_records(validator, field, value):
    intent, result = records()
    result[R[field]] = value
    output = evaluate(validator, intent, result)
    assert output[1] == 0 and output[3] > 0


def test_relative_clock_bounds_and_inactive_reserved_are_canonical(validator):
    intent, result = records()
    assert evaluate(validator, intent, result, tick=2147483648).tolist() == [0, 0, 2, 2]
    intent[I["valid"]] = 0
    intent[I["reserved"]] = 1
    assert evaluate(validator, intent, result)[2] == 1
    intent[I["reserved"]] = 0
    assert evaluate(validator, intent, result)[2] == 0


def test_structural_admission_is_not_pending_request_correlation(validator):
    intent, result = records()
    result[R["request_id"]] += 1
    assert evaluate(validator, intent, result)[1] == 1
    # Request/nonce/owner/peer/protocol correlation belongs to the controller's
    # pending ledger. Passing these bounds alone must never wake an actor.


def test_full_int64_ingress_is_guarded_without_host_narrowing(tmp_path, monkeypatch):
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))
    raw = np.array([-9223372036854775808, -2, -1, 0, 4294967295, 4294967296, 9223372036854775807], np.int64)
    np.save(tmp_path / "raw.npy", raw)
    result = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "tests/external_ingress_probe.tern"),
                             str(tmp_path / "raw.npy"), str(tmp_path / "bounded.npy"), str(tmp_path / "valid.npy")],
                            cwd=ROOT, capture_output=True, text=True, timeout=30,
                            env={**os.environ, "TERN_DEVICE": "cpu", "TERN_NO_GPU": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    np.testing.assert_array_equal(np.load(tmp_path / "bounded.npy"), [0, 0, -1, 0, 4294967295, 0, 0])
    assert np.load(tmp_path / "valid.npy").tolist() == [0]
