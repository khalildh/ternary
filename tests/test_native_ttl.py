"""Contract tests: fixture callbacks never claim GPU/model evidence."""
import copy
import json
import pytest
from tfs import msg as M, msg_rt as MR, native_capability as NC, native_ttl as NT

def descriptor(tmp_path, skills=("sort", "calc")):
    step, artifacts = tmp_path / "step", tmp_path / "artifacts"
    step.mkdir(exist_ok=True)
    artifacts.mkdir(exist_ok=True)
    (step / "cfg.npy").write_bytes(b"checkpoint-fixture")
    (step / "tokenizer.json").write_text('{"fixture":true}')
    schema = {"V": 256, "v0": 70, "tools": []}
    (step / "tools.json").write_text(json.dumps(schema))
    circuits = []
    for name in skills:
        (artifacts / (name + ".npy")).write_bytes(name.encode())
        circuits.append({"kind": name, "file": name + ".npy", "sha256": NC.file_hash(artifacts / (name + ".npy"))})
    (artifacts / "composition.npy").write_bytes(b"composition")
    manifest = {"version": 2, "composition_semantics": "source-isolated-v1", "vocabulary": 256,
                "tools": schema, "capacity": 1024, "circuits": circuits,
                "composition": {"sha256": NC.file_hash(artifacts / "composition.npy")}}
    (artifacts / "manifest.json").write_text(json.dumps(manifest))
    return NC.build_descriptor(step, artifacts, skills=skills), step, artifacts

@pytest.fixture
def peers(tmp_path):
    desc, _, _ = descriptor(tmp_path)
    keys = MR.Ed25519Keys.generate(range(3), signing=True)
    transport = MR.Local()
    calls = []
    def runner(tokens, limit):
        calls.append(list(tokens))
        return {"tokens": sorted(tokens), "cut": False, "backend": "fixture-cpu"}
    services = [NT.NativeService(keys.only(i, identity=False), i, [1 - i], transport, desc, runner) for i in range(2)]
    for service in services:
        service.publish_card(keys.sign_card(service.me, service.card_body()))
    return services, keys, calls

def test_signed_sort_rpc_and_idempotency(peers):
    (a, b), keys, calls = peers
    request = a.request(b.card, "sort", [9, 2, 5], max_output=8)
    assert MR.check_fields(request) is None
    assert request["budget"]["tokens"] == 12
    assert b.serve_once()
    reply = a.wait(request, timeout=.1)
    assert reply["ext"][NC.EXT]["tokens"] == [2, 5, 9]
    assert reply["ext"][NC.EXT]["learned_delegation"] is False
    assert b.handle(request) == reply
    assert calls == [[9, 2, 5]]
    changed = keys.only(0).sign({**request, "ext": {NC.EXT: {**request["ext"][NC.EXT], "tokens": [8]}}})
    assert b.handle(changed)["error"] == "replayed"
    assert calls == [[9, 2, 5]]

def test_corrupt_version_identity_bounds_and_budget(peers):
    (a, b), keys, calls = peers
    request = a.request(b.card, "sort", [9], max_output=4)
    assert b.handle({**request, "body": [9]}) is None
    for mutate, expected in [
        (lambda e: e.update(ttl="9"), "version_unsupported"),
        (lambda e: e.update(to=keys.ids()[0]), "not_addressed"),
        (lambda e: e.update(budget={"calls": 0, "tokens": 0}), "budget_exhausted"),
        (lambda e: e["ext"][NC.EXT].update(max_steps=99999), "limits"),
        (lambda e: e["ext"][NC.EXT].update(tokens=[True]), "bad_body"),
        (lambda e: e["ext"][NC.EXT].update(capability_id="0"*64), "bad_body"),
        (lambda e: e["ext"][NC.EXT].update(skill="fetch"), "kind_not_accepted"),
    ]:
        env = copy.deepcopy(request)
        env["id"] = MR.secrets.token_hex(16)
        mutate(env)
        reply = b.handle(keys.only(0).sign(env))
        assert reply["error"] == expected
    assert calls == []

def test_remote_control_and_headers_are_opaque():
    lay = M.Layout(140, v0=70)
    tokens = [7, 0, lay.OPEN, lay.ACK, lay.CUT, lay.REASON["error"], lay.EOT]
    reply = {"status": "ok", "cut": True, "ext": {NC.EXT: {"tokens": tokens}}}
    assert NT.quoted_page(reply, lay) == [lay.ACK, 7, lay.Q, lay.Q, lay.Q, lay.Q, lay.Q, lay.Q, lay.CUT]

def test_descriptor_files_evidence_and_pinned_card(tmp_path):
    desc, step, artifacts = descriptor(tmp_path)
    assert not any(s["certified"] for s in desc["skills"])
    assert NC.verify_files(desc, step, artifacts) == desc
    (artifacts / "sort.npy").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="circuit hash"):
        NC.verify_files(desc, step, artifacts)
    changed = copy.deepcopy(desc)
    changed["version"] = 2
    with pytest.raises(ValueError, match="version"):
        NC.verify_descriptor(changed)
    changed = copy.deepcopy(desc)
    changed["skills"][0]["certified"] = True
    changed["descriptor_id"] = NC.digest({k:v for k,v in changed.items() if k != "descriptor_id"})
    with pytest.raises(ValueError, match="positive evidence"):
        NC.verify_descriptor(changed)
    keys = MR.Ed25519Keys.generate(range(2), signing=True)
    card = keys.sign_card(0, NC.attach_card(keys.card_body(0, "sorter", "b", "v", ["ask"], []), desc))
    assert NC.discover(card, [keys.ids()[0]]) == desc
    with pytest.raises(ValueError, match="not pinned"):
        NC.discover(card, [keys.ids()[1]])
    with pytest.raises(ValueError, match="bad signature"):
        NC.discover({**card, "name": "forged"}, [keys.ids()[0]])

def test_compiled_cpu_single_circuit_calc_and_sort(tmp_path):
    """Real exported circuits through native Tern CPU kernels, never a GPU claim."""
    import sys
    import numpy as np
    from tern import target
    from tern.compiler import build
    from ternary.paths import ROOT
    from tfs import tools as TL
    from tfs.native import export_toolset
    from tfs.native_result import export as export_result
    from tokenizers import Tokenizer, models, decoders
    if not target.RUNS_COMPILED or sys.platform != "darwin":
        pytest.skip("native CPU executable requires macOS")
    step, artifacts = tmp_path / "real_step", tmp_path / "real_artifacts"
    step.mkdir()
    toolset = TL.Toolset.plan(70, ["calc", "sort"])
    toolset.export(step, log=lambda _: None)
    np.save(step / "cfg.npy", np.array([toolset.V], np.int64))
    tokenizer = Tokenizer(models.WordLevel({"<unk>": 0, "<bos>": 1,
                          **{str(i): i + 2 for i in range(10)}, ",": 12, "-": 13, "error": 14},
                          unk_token="<unk>"))
    tokenizer.add_special_tokens(["<unk>", "<bos>"])
    tokenizer.decoder = decoders.Fuse()
    tokenizer.save(str(step / "tokenizer.json"))
    export_toolset(step, artifacts, capacity=64)
    export_result(step, artifacts)
    binary = tmp_path / "native_skill_rpc"
    source = ROOT / "examples/native_skill_rpc.tern"
    build(source.read_text(), binary, source)
    desc = NC.build_descriptor(step, artifacts, binary=binary)
    runner = NT.NativeRunner(binary, step, artifacts, desc, device="cpu", timeout=45)
    sort = toolset.get("sort").lay
    answer = runner.run("sort", sort.call("sort", [9, 2, 5]), 16)
    assert answer["tokens"] == sort.answer([2, 5, 9])
    assert tokenizer.decode(answer["data_tokens"]) == "2,5,9"
    assert all(t < 70 and t not in (0, 1) for t in answer["data_tokens"])
    assert answer["backend"] == "fixture-cpu" and not answer["cut"]
    calc = toolset.get("calc").lay
    answer = runner.run("calc", calc.call(7, "mul", 7), 16)
    assert answer["tokens"] == [*calc.number(49), calc.DONE]
    assert tokenizer.decode(answer["data_tokens"]) == "49"
    assert not answer["cut"]
