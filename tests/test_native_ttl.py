"""Contract tests: fixture callbacks never claim GPU/model evidence."""
import copy
import json
import pytest
from tfs import msg as M, msg_rt as MR, native_capability as NC, native_ttl as NT
SIMULATION_ENV = {"TERN_NO_GPU": "1", "TERN_DEVICE": "cpu"}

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
    reply.update(cut=False, ext={NC.EXT: {"tokens": list(range(256))}})
    assert NT.quoted_page(reply, lay) == [lay.ACK, *[t if 5 <= t < 70 else lay.Q for t in range(256)]]

def test_expiry_foreign_signer_and_wrong_request_receipt(peers):
    (a, b), keys, calls = peers
    request = a.request(b.card, "sort", [9], max_output=4)
    old = keys.only(0).sign({**request, "exp": MR.now_ms() - 1, "ts": MR.now_ms() - 100})
    assert b.handle(old)["error"] == "stale"
    foreign = keys.only(2).sign({**request, "from": keys.ids()[2]})
    assert b.handle(foreign)["error"] == "sender_not_accepted"
    no_id = {k: v for k, v in request.items() if k != "id"}
    assert b.handle(keys.only(0).sign(no_id)) is None
    reply = b.handle(request)
    reply["ext"][NC.EXT]["request_sha256"] = "0" * 64
    a.tr.send(keys.only(1).sign(reply))
    with pytest.raises(TimeoutError):
        a.wait(request, timeout=.01)
    assert calls == [[9]]

def test_fixture_cannot_claim_native_gpu(peers):
    (a, b), _, _ = peers
    b.runner = lambda tokens, limit: {"tokens": tokens, "cut": False, "backend": "native-tern-metal"}
    request = a.request(b.card, "sort", [9], max_output=4)
    assert b.handle(request)["error"] == "internal"

def test_signed_malformed_native_extensions_fail_closed(peers):
    (a, b), keys, calls = peers
    request = a.request(b.card, "sort", [9], max_output=4)
    original = request["ext"][NC.EXT]
    for payload in [[], None, {**original, "skill": []}, {**original, "version": True},
                    {**original, "max_projection_steps": False}, {**original, "unexpected": 1}]:
        env = {**request, "id": MR.secrets.token_hex(16), "ext": {NC.EXT: payload}}
        reply = b.handle(keys.only(0).sign(env))
        assert reply["status"] == "fail"
    assert calls == []

def test_logical_ticket_survives_physical_retry_without_reexecution(peers):
    (a, b), keys, calls = peers
    nonce = [0, 2 ** 32 - 1, 42, 99]
    first = a.request(b.card, "sort", [9, 2, 5], max_output=8, nonce=nonce)
    b.serve_once()
    r1 = a.wait(first, timeout=.1)
    retry = a.retry(first)
    assert retry["id"] != first["id"]
    assert retry["ext"][NC.EXT]["ticket"]["nonce"] == nonce
    b.serve_once()
    r2 = a.wait(retry, timeout=.1)
    assert r2["ext"][NC.EXT]["tokens"] == r1["ext"][NC.EXT]["tokens"]
    assert r2["ext"][NC.EXT]["intent_sha256"] == r1["ext"][NC.EXT]["intent_sha256"]
    assert r2["ext"][NC.EXT]["execution_reused"] is True
    assert calls == [[9, 2, 5]]
    changed = {**retry, "id": MR.secrets.token_hex(16), "budget": {"calls": 0, "tokens": 999}}
    assert b.handle(keys.only(0).sign(changed))["error"] == "replayed"
    with pytest.raises(ValueError, match="uint32"):
        a.request(b.card, "sort", [9], nonce=[2 ** 32, 0, 0, 0])
    assert calls == [[9, 2, 5]]

def test_run_nonce_can_own_several_logical_tickets(peers):
    (a, b), _, calls = peers
    nonce = [0, 2 ** 32 - 1, 17, 23]
    for ticket, tokens in [(1, [9, 2]), (2, [8, 3])]:
        request = a.request(b.card, "sort", tokens, max_output=8, nonce=nonce, ticket_id=ticket)
        b.serve_once()
        assert a.wait(request, timeout=.1)["ext"][NC.EXT]["tokens"] == sorted(tokens)
    assert calls == [[9, 2], [8, 3]]

def test_package_card_binding_and_native_backend_guard(tmp_path, monkeypatch):
    desc, step, artifacts = descriptor(tmp_path)
    keys = MR.Ed25519Keys.generate(range(2), signing=True)
    transport = MR.Local()
    runner = lambda tokens, limit: {"tokens": tokens, "cut": False, "backend": "fixture-cpu"}
    services = [NT.NativeService(keys.only(i, identity=False), i, [1-i], transport, desc, runner,
                                package_id=str(i+1)*64) for i in range(2)]
    for service in services:
        service.publish_card(keys.sign_card(service.me, service.card_body()))
    a, b = services
    request = a.request(b.card, "sort", [9], max_output=4)
    assert request["ext"][NC.EXT]["target_package_id"] == "2"*64
    b.serve_once()
    assert a.wait(request, timeout=.1)["ext"][NC.EXT]["package_id"] == "2"*64
    with pytest.raises(ValueError, match="no CPU backend"):
        NT.NativeRunner("unused", step, artifacts, desc, device="cpu")
    monkeypatch.setenv("TERN_NO_GPU", "1")
    with pytest.raises(ValueError, match="disabled"):
        NT.NativeRunner("unused", step, artifacts, desc)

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
    incompatible = keys.sign_card(0, {**card, "versions": ["9"]})
    with pytest.raises(ValueError, match="transport version"):
        NC.discover(incompatible, [keys.ids()[0]])

def test_result_projection_interpreter_preserves_meaning(tmp_path):
    import os
    import subprocess
    import sys
    import numpy as np
    from tokenizers import Tokenizer, models, decoders
    from ternary.paths import ROOT
    from tfs import tools as TL
    from tfs.native_result import export
    step, artifacts = tmp_path / "lexical_step", tmp_path / "lexical_artifacts"
    step.mkdir()
    artifacts.mkdir()
    toolset = TL.Toolset.plan(70, ["calc", "sort"])
    (step / "tools.json").write_text(json.dumps(toolset.meta()))
    (artifacts / "manifest.json").write_text('{}')
    tokenizer = Tokenizer(models.WordLevel({"<unk>": 0, "<bos>": 1,
                          **{str(i): i + 2 for i in range(10)}, ",": 12, "-": 13, "error": 14},
                          unk_token="<unk>"))
    tokenizer.add_special_tokens(["<unk>", "<bos>"])
    tokenizer.decoder = decoders.Fuse()
    tokenizer.save(str(step / "tokenizer.json"))
    export(step, artifacts)
    for skill, expected in [("sort", "2,5,9"), ("calc", "49")]:
        lay = toolset.get(skill).lay
        raw = lay.answer([2, 5, 9]) if skill == "sort" else [*lay.number(49), lay.DONE]
        # Include an instruction token: its invalid flag must be zero.
        values = np.array([*raw, lay.lo], np.int64)
        inp, tokens, out = tmp_path / "in.npy", tmp_path / "tokens.npy", tmp_path / "out.npy"
        np.save(inp, values.reshape(-1, 1))
        np.save(tokens, values)
        result = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/skill_run.tern"),
              str(artifacts / (skill + "_result.npy")), str(tokens), str(out), str(inp)],
              capture_output=True, text=True, timeout=15, cwd=ROOT,
              env={**os.environ, **SIMULATION_ENV})
        assert result.returncode == 0, result.stdout + result.stderr
        rows = np.load(out)
        assert rows[-1, 0] == 0 and np.all(rows[:-1, 0] == 1)
        data = [int(t) for row in rows[:-1] for t in row[2:2+int(row[1])]]
        assert tokenizer.decode(data) == expected
        assert all(2 <= t < 70 for t in data)
        page = NT.quoted_page({"status": "ok", "cut": False,
                              "ext": {NC.EXT: {"tokens": raw, "data_tokens": data}}},
                             M.Layout(140, v0=70, specials=[0, 1]))
        assert page[1:] == data

def test_native_gpu_circuit_result_projection(tmp_path):
    """Real full-circuit replay requires explicit Metal queue authorization."""
    import os
    import sys
    import numpy as np
    from tern import target
    from tern.compiler import build
    from ternary.paths import ROOT
    from tfs import tools as TL
    from tfs.native import export_toolset
    from tfs.native_result import export as export_result
    from tokenizers import Tokenizer, models, decoders
    if os.environ.get("TERN_NATIVE_TTL_GPU") != "1" or os.environ.get("TERN_NO_GPU") == "1" or \
            not target.RUNS_COMPILED or sys.platform != "darwin":
        pytest.skip("native Metal replay requires explicit GPU queue opt-in")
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
    runner = NT.NativeRunner(binary, step, artifacts, desc, timeout=45)
    sort = toolset.get("sort").lay
    answer = runner.run("sort", sort.call("sort", [9, 2, 5]), 16)
    assert answer["tokens"] == sort.answer([2, 5, 9])
    assert tokenizer.decode(answer["data_tokens"]) == "2,5,9"
    assert all(t < 70 and t not in (0, 1) for t in answer["data_tokens"])
    assert answer["backend"] == "native-tern-metal"
    assert not answer["cut"]
    cases = [{"skill": "sort", "input_tokens": sort.call("sort", [9, 2, 5]),
              "raw_tokens": answer["tokens"], "projected_tokens": answer["data_tokens"],
              "expected_raw_tokens": sort.answer([2, 5, 9]), "expected_text": "2,5,9"}]
    calc = toolset.get("calc").lay
    answer = runner.run("calc", calc.call(7, "mul", 7), 16)
    assert answer["tokens"] == [*calc.number(49), calc.DONE]
    assert tokenizer.decode(answer["data_tokens"]) == "49"
    lay = M.Layout(140, v0=70)
    reply = {"status": "ok", "cut": False, "ext": {NC.EXT: answer}}
    assert NT.quoted_page(reply, lay) == [lay.ACK, *answer["data_tokens"]]
    assert not answer["cut"]
    cases.append({"skill": "calc", "input_tokens": calc.call(7, "mul", 7),
                  "raw_tokens": answer["tokens"], "projected_tokens": answer["data_tokens"],
                  "expected_raw_tokens": [*calc.number(49), calc.DONE], "expected_text": "49"})
    receipt_out = os.environ.get("TERN_NATIVE_TTL_RECEIPT_OUT")
    if receipt_out:
        from pathlib import Path
        body = {"schema": "native-ttl-fixture-replay/v1", "backend": answer["backend"],
                "service_kind": "explicit-single-circuit", "ticket_layer": "typed-rpc-host-transport",
                "learned_delegation": False, "scope": "these two explicit vectors only",
                "verifier_sha256": NC.file_hash(__file__), "descriptor": desc,
                "descriptor_id": desc["descriptor_id"], "pins": desc["pins"], "cases": cases,
                "passed": True, "full_model": False, "package_serving": False, "network": False}
        receipt = {**body, "receipt_sha256": NC.digest(body)}
        path = Path(receipt_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        MR._write_atomic(path, json.dumps(receipt, indent=2) + "\n")
