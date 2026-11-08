"""CPU fixture contracts; no compiled native skill/GPU or learned routing run."""

import copy
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import pytest

from tfs import lifecycle_boundary as B
from tfs import lifecycle_development as D
from tfs import lifecycle_network as L
from tfs import msg_rt as MR


@pytest.fixture(scope="module", autouse=True)
def cpu_only():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TERN_NO_GPU", "1")
        yield


def test_actor_seam_never_routes_or_inserts_without_verified_projection():
    payload = object()  # upstream owns concrete Intent[32]/Result[24] and payload-arena layout
    events = []

    class Codec:
        abi_sha256 = "a" * 64  # synthetic pin, not the pending upstream canonical ABI

        def pending(self):
            return payload

        def insert_external_result(self, emission, completion):
            events.append(("compiled-insertion-fixture", emission, completion))

    class Transport:
        def submit(self, emission):
            assert emission is payload
            events.append(("submitted", emission))
            return "signed transaction fixture"

    codec = Codec()
    with pytest.raises(ValueError, match="ABI"):
        B.ExternalCallSeam(codec, expected_abi_sha256=None, authenticate_origin=lambda _: True,
                           transport=Transport(), verify_completion=lambda *_: None)
    seam = B.ExternalCallSeam(codec, expected_abi_sha256=codec.abi_sha256,
        authenticate_origin=lambda _: False, transport=Transport(), verify_completion=lambda *_: None)
    with pytest.raises(ValueError, match="authenticated model origin"):
        seam.step()
    assert events == []
    seam.origin = lambda emission: emission is payload  # fixture verifier, not learned-origin evidence
    with pytest.raises(ValueError, match="verified package/result"):
        seam.step()
    assert [x[0] for x in events] == ["submitted"]


def test_schema_loader_pins_main_codec_without_host_tensor_narrowing(tmp_path):
    body = {"version": 1,
            "intent": {**{f"fixture-{i}": i for i in range(31)}, "reserved": 31},
            "result": {**{f"fixture-{i}": i for i in range(23)}, "reserved": 23}}
    pin = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    path = tmp_path / "fixture-only-abi.json"
    path.write_text(json.dumps({**body, "sha256": pin}))
    file_pin = hashlib.sha256(path.read_bytes()).hexdigest()
    assert B.load_actor_abi(path, expected_sha256=pin, expected_file_sha256=file_pin)["intent"]["reserved"] == 31
    with pytest.raises(ValueError, match="file-byte"):
        B.load_actor_abi(path, expected_sha256=pin, expected_file_sha256=pin)
    with pytest.raises(ValueError, match="ABI hash differs"):
        B.load_actor_abi(path, expected_sha256="0" * 64)


@pytest.fixture(scope="module")
def native_cpu_tools(tmp_path_factory, cpu_only):
    from crowd import agent_package as A
    from tern import target
    from tern.compiler import build
    if not target.RUNS_COMPILED:
        pytest.skip("native CPU trainer cannot run here")
    root = tmp_path_factory.mktemp("lifecycle-native-cpu")
    tools = {}
    for name, source in (("trainer", A.J.TRAINER_SRC), ("tool", A.J.TOOL_SRC)):
        tools[name] = root / name
        build(source.read_text(), str(tools[name]), source)
    return tools


def test_real_tiny_package_job_replay_merge_rejection_rollback_and_fixture_serve(tmp_path, native_cpu_tools):
    from crowd import agent_package as A
    from test_agent_package import package_step, tiny_step, record, select
    if os.environ.get("TERN_LIFECYCLE_CYCLE_RECEIPTS"):
        tmp_path = Path(os.environ["TERN_LIFECYCLE_CYCLE_RECEIPTS"])
        tmp_path.mkdir(parents=True, exist_ok=False)
        (tmp_path / "replay-tools").mkdir()
        retained = {}
        for name, source in native_cpu_tools.items():
            retained[name] = tmp_path / "replay-tools" / name
            shutil.copyfile(source, retained[name])
            retained[name].chmod(0o700)
        native_cpu_tools = retained
    pins = {name + "_sha256": A.J.file_sha(path) for name, path in native_cpu_tools.items()}
    base = tmp_path / "base"
    initial = package_step(tiny_step(tmp_path / "source"), base, pins)
    descriptors = [L.fixture_descriptor((s,)) for s in ("calc", "sort")]
    package = tmp_path / "package"
    manifest = A.create_package(base, package,
        learned=[n for n, e in initial["files"].items() if e["role"] == "learned"],
        optimizer=[n for n, e in initial["files"].items() if e["role"] == "optimizer"],
        capabilities={**initial["capabilities"], "fixture_peer_descriptors":
                      {str(j): d["descriptor_id"] for j, d in enumerate(descriptors)}},
        replay_pins=pins, evaluation_pins=initial["evaluation_pins"])
    run = tmp_path / "network"
    receipt = L.run_fixture(run, package_id=manifest["package_id"], descriptors=descriptors)
    binding = B.verify_package_fixture(receipt, package, expected_package_id=manifest["package_id"],
                                         trusted_cards=receipt["cards"])
    assert binding["package_id"] == manifest["package_id"]
    assert {r["projection_kind"] for r in binding["results"]} == {"lossy-quoted-fixture"}
    req, rep = receipt["pairs"][0]
    with pytest.raises(ValueError, match="projection absent"):
        B.verify_result_binding(req, rep, *receipt["cards"],
            pinned_card_hashes={c["agent_id"]: L.digest(c) for c in receipt["cards"]},
            source_package_id=manifest["package_id"], target_package_id=manifest["package_id"],
            lay=B.M.Layout(70, P=2, D=1))
    curriculum = select(manifest, [record(manifest), record(manifest, "valid", "valid-run", "valid-trace")])
    data = tmp_path / "data"
    ch = A.prepare_job_data(native_cpu_tools["tool"], curriculum, data, steps=1, seq=4, seed=3)
    job = A.make_job(package, data, job_id="tiny-local-lifecycle", steps=1, seq=4, seed=3,
                     expires_at=int(time.time()) + 120, curriculum_sha256=ch, opts="")
    signer = MR.load_keys(run / "peer0" / "runtime_keys.json")
    result = D.local_package_cycle(package, data, job, receipt, trusted_cards=receipt["cards"],
        expected_package_id=manifest["package_id"], output=tmp_path / "cycle", opted_in=True,
        sign_receipt=signer.sign, **native_cpu_tools)
    assert result["merge"]["native_replay_verified"]
    assert not result["merge"]["promotion_approved"]
    assert result["merge"]["package_id"] != manifest["package_id"]
    assert "native replay mismatch" in result["corrupt_update_rejection"]
    assert A.check_package(tmp_path / "cycle" / "restored-package")["package_id"] == manifest["package_id"]
    assert result["summary"]["ext"][D.EXT]["browser_webgpu"] is False
    assert result["summary"]["ext"][D.EXT]["learned_actions"] is False
    options = dict(source_package=package, data=data, update=tmp_path / "cycle" / "update",
        candidate=tmp_path / "cycle" / "unpromoted-candidate", restored=tmp_path / "cycle" / "restored-package",
        trusted_cards=receipt["cards"], expected_package_id=manifest["package_id"],
        expected_job_sha256=job["job_sha256"])
    assert D.verify_cycle_links(result, **options)["numerical_merge_reverified"] is False
    forged = copy.deepcopy(result)
    forged["summary"]["ext"][D.EXT]["job_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="caller-signed"):
        D.verify_cycle_links(forged, **options)
