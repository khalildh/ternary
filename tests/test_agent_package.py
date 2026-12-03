"""CPU fixtures for the portable agent boundary; no GPU or learned-policy claim."""

import copy
import base64
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from test_grow import src2  # noqa: F401 -- grouped checkpoint fixture

from crowd import agent_package as A

PIN = "a" * 64


@pytest.fixture
def package(tmp_path):
    step = tmp_path / "run" / "step_00001"
    step.mkdir(parents=True)
    np.save(step.parent / "cfg.npy", np.array([8, 8, 1, 1, 2, 4, 1, 4], np.int64))
    (step.parent / "tokenizer.json").write_text('{"version":"fixture-tokenizer"}')
    np.save(step / "learned.npy", np.array([[1, 2]], np.int16))
    np.save(step / "learned.m.npy", np.array([[0, 0]], np.int16))
    circuits = tmp_path / "borrowed-circuit"
    circuits.mkdir()
    np.save(circuits / "fixed.npy", np.array([-1, 0, 1], np.int8))
    np.save(circuits / "opaque64.npy", np.array([2**63 - 1, -(2**63), 4294967295], np.int64))
    # Exercise both an absolute borrowed dir and symlinked checkpoint metadata.
    (step / "tools.json").write_text(json.dumps({"tools": [{"kind": "fixture", "dir": str(circuits)}]}))
    (step / "act.json").write_text('{"version":2,"schema":{"field":"common-call"}}')
    (step / "vocab.json").symlink_to(step.parent / "tokenizer.json")
    trainer, tool = tmp_path / "trainer", tmp_path / "tool"
    trainer.write_bytes(b"pinned trainer fixture")
    tool.write_bytes(b"pinned native merger fixture")
    out = tmp_path / "package"
    m = A.create_package(step, out, learned=["learned.npy"], optimizer=["learned.m.npy"],
                         capabilities={"abi_version": "actor-v2-provisional", "skills": ["fixture"]},
                         replay_pins={"trainer_sha256": A.J.file_sha(trainer), "tool_sha256": A.J.file_sha(tool)},
                         evaluation_pins={"judge_sha256": PIN, "heldout_sha256": PIN})
    return out, m


def record(m, split="train", run="run-train", trace="trace-train"):
    return dict(trace_id=trace, run_id=run, split=split, language="en", package_id=m["package_id"],
                tokenizer_sha256=m["files"]["tokenizer.json"]["sha256"], abi_sha256=A.digest(m["capabilities"]),
                split_provenance_sha256=PIN, token_ids=[0, 1, 2, 3, 4, 5],
                origins=["prompt", "policy", "runtime", "policy", "runtime", "policy"], loss_mask=[0, 1, 0, 1, 0, 1])


def select(m, records):
    receipts = {A.digest(r): dict(record_sha256=A.digest(r), package_id=m["package_id"],
                                verifier_sha256=PIN, evidence_class="fixture") for r in records}
    return A.select_curriculum(records, receipts, m, verifier_pins={"fixture_verifier": PIN},
                               receipt_verifier=lambda _r, receipt, _m: receipt["evidence_class"] == "fixture",
                               required_languages=["en"])


def dataset(tmp_path, m):
    curriculum = select(m, [record(m), record(m, "valid", "run-valid", "trace-valid")])
    out = tmp_path / "data"
    out.mkdir()
    for split in ("train", "valid"):
        np.asarray([0, 1, 2, 3, 4], "<u4").tofile(out / f"{split}.bin")
        np.asarray([0, 1, 0, 1, 0], np.uint8).tofile(out / f"{split}.mask.bin")
    np.save(out / "starts.npy", np.array([0], np.int64))
    (out / "meta.json").write_text('{"dtype":"uint32"}')
    (out / "curriculum.json").write_bytes(A.canonical(curriculum))
    return out, A.digest(curriculum)


@pytest.fixture
def job(tmp_path, package, monkeypatch):
    # This small synthetic boundary fixture is not a runnable hybrid model.
    # The actual-native integration test below exercises the real role allowlist.
    monkeypatch.setattr(A, "_check_native_roles", lambda *_: None)
    p, m = package
    d, ch = dataset(tmp_path, m)
    j = A.make_job(p, d, job_id="fixture-1", steps=1, seq=4, seed=3, expires_at=1000,
                   curriculum_sha256=ch, opts="")
    return j, d


def kwargs(j, m):
    return dict(expected_job_sha256=j["job_sha256"], current_package_id=m["package_id"], now=5)


def test_package_is_portable_independent_and_protected(package, tmp_path):
    p, m = package
    assert m["files"]["circuits/0/fixed.npy"]["role"] == "protected"
    assert m["files"]["act.json"]["role"] == "protected"
    assert json.loads((p / "tools.json").read_text())["tools"][0]["dir"] == "circuits/0"
    assert not any(x.is_symlink() for x in p.rglob("*"))
    shutil.rmtree(tmp_path / "borrowed-circuit")
    shutil.rmtree(tmp_path / "run")
    assert A.check_package(p, m["package_id"]) == m


@pytest.mark.parametrize("binding", ["schema", "native_binding.json", "BOUND.sha256"])
def test_full_v1_rejects_bound_runtime_before_copy_and_even_if_rehashed(package, tmp_path, binding):
    p, m = package
    if binding == "schema":
        schema = json.loads((p / "tools.json").read_text())
        schema["native_runtime"] = {"required": "skill-session-v2", "bundle_dir": "native_session"}
        (p / "tools.json").write_text(json.dumps(schema))
    else:
        (p / binding).write_text("immutable native binding marker")
    # A publisher cannot make an unsupported binding valid just by hashing it.
    for name, entry in A._files(p, package=True).items():
        m["files"][name] = {**entry, "role": m["files"].get(name, {}).get("role", "protected")}
    A._write_manifest(p, m)
    with pytest.raises(ValueError, match="separately qualified bound training package"):
        A.check_package(p)
    target = tmp_path / "must-not-copy"
    with pytest.raises(ValueError, match="separately qualified bound training package"):
        A.create_package(p, target, learned=["learned.npy"], optimizer=["learned.m.npy"],
                         capabilities=m["capabilities"], replay_pins=m["replay_pins"],
                         evaluation_pins=m["evaluation_pins"])
    assert not target.exists()


@pytest.mark.parametrize("name", ["groups.npy", "padding.npy", "actor_v2.json", "act.json", "descriptor_tokens.npy", "tokenizer.json"])
def test_interface_cannot_be_misclassified_as_learned(package, tmp_path, name):
    p, m = package
    with pytest.raises(ValueError, match="cannot be mutable"):
        A.create_package(p, tmp_path / "bad-role", learned=["learned.npy", name], optimizer=["learned.m.npy"],
                         capabilities=m["capabilities"], replay_pins=m["replay_pins"], evaluation_pins=m["evaluation_pins"])


def test_dynamic_advertisements_and_json_precision_loss_fail_closed(package, tmp_path):
    p, m = package
    with pytest.raises(ValueError, match="advertisements must stay outside"):
        A.create_package(p, tmp_path / "dynamic-cap", learned=["learned.npy"], optimizer=["learned.m.npy"],
                         capabilities={**m["capabilities"], "native_descriptor": {"checkpoint_sha256": PIN}},
                         replay_pins=m["replay_pins"], evaluation_pins=m["evaluation_pins"])
    with pytest.raises(ValueError, match="browser-safe integers"):
        A.canonical({"opaque_int64_cell": 2**63 - 1})
    assert json.loads(A.canonical({"nonce_limbs": [0, 4294967295, 1, 2]}))["nonce_limbs"][1] == 4294967295


def test_external_result_projection_is_copied_and_pinned(package, tmp_path):
    p, m = package
    artifacts = tmp_path / "external-artifacts"
    artifacts.mkdir()
    np.save(artifacts / "calc_result.npy", np.array([1, -1, 0], np.int64))
    cap = {**m["capabilities"], "asset_paths": ["artifacts"],
           "asset_pins": {"artifacts/calc_result.npy": A.J.file_sha(artifacts / "calc_result.npy")}}
    out = tmp_path / "with-artifacts"
    packed = A.create_package(p, out, learned=["learned.npy"], optimizer=["learned.m.npy"], capabilities=cap,
                              replay_pins=m["replay_pins"], evaluation_pins=m["evaluation_pins"],
                              protected_assets={"artifacts": artifacts})
    shutil.rmtree(artifacts)
    assert A.check_package(out) == packed
    assert packed["files"]["artifacts/calc_result.npy"]["role"] == "protected"
    changed = A.check_package(out)
    (out / "artifacts/calc_result.npy").write_bytes(b"tamper-and-rehash")
    changed["files"]["artifacts/calc_result.npy"].update(size=17, sha256=A.J.file_sha(out / "artifacts/calc_result.npy"))
    A._write_manifest(out, changed)
    with pytest.raises(ValueError, match="asset pin mismatch"):
        A.check_package(out)


@pytest.mark.parametrize("name", ["act.json", "tokenizer.json", "circuits/0/fixed.npy", "learned.npy"])
def test_package_rejects_missing_or_tampered_assets(package, name):
    p, m = package
    (p / name).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        A.check_package(p, m["package_id"])


def test_rehashed_manifest_cannot_substitute_pinned_package(package):
    p, m = package
    altered = copy.deepcopy(m)
    altered["capabilities"]["abi_version"] = "wrong"
    A._write_manifest(p, altered)
    with pytest.raises(ValueError, match="unexpected package"):
        A.check_package(p, m["package_id"])


def chain_fixture(package, tmp_path):
    p, m = package
    step = tmp_path / "run" / "step_00001"
    final, middle = tmp_path / "all-prepared", tmp_path / "capped-run"
    final.mkdir()
    middle.mkdir()
    (final / "fixed").mkdir()
    np.save(final / "fixed" / "weights.npy", np.array([-1, 0, 1], np.int8))
    (final / "actor_descriptors").mkdir()
    np.save(final / "actor_descriptors" / "descriptor_tokens.npy", np.array([2, 3], np.int64))
    meta = {"tools": [{"kind": "fixture", "dir": "fixed"}]}
    for directory in (step, middle, final):
        (directory / "tools.json").write_text(json.dumps(meta))
    (step / "native_bundle.json").write_text(json.dumps({"version": 1, "tool_weights": str(middle)}))
    (middle / "native_bundle.json").write_text(json.dumps({"version": 1, "tool_weights": "../all-prepared"}))
    (step / "native_preparation.json").write_text(json.dumps({"version": 1, "source": str(final)}))
    # These are vocabulary bytes and provenance, not asset-resolution references.
    (step.parent / "tokenizer.json").write_text(json.dumps({"vocab": {"/": 0, "//": 1, "/bin": 2}, "merges": ["/ /"]}))
    return step, middle, final, m


def test_native_bundle_chain_materializes_without_loading_weights(package, tmp_path):
    from tfs.tools import weight_source
    step, middle, final, m = chain_fixture(package, tmp_path)
    assert weight_source(step) == final.resolve()
    out = tmp_path / "chain-package"
    packed = A.create_package(step, out, learned=["learned.npy"], optimizer=["learned.m.npy"],
                              capabilities=m["capabilities"], replay_pins=m["replay_pins"], evaluation_pins=m["evaluation_pins"])
    assert "native_bundle.json" not in packed["files"]
    assert packed["files"]["fixed/weights.npy"]["role"] == "protected"
    assert packed["files"]["actor_descriptors/descriptor_tokens.npy"]["role"] == "protected"
    assert weight_source(out) == out.resolve()
    shutil.rmtree(final)
    shutil.rmtree(middle)
    shutil.rmtree(step.parent)
    assert A.check_package(out) == packed
    assert json.loads((out / "tokenizer.json").read_text())["vocab"]["/"] == 0


@pytest.mark.parametrize("bad,error", [("cycle", "cycle"), ("version", "version"), ("schema", "schema differs")])
def test_native_bundle_chain_rejects_bad_resolution(package, tmp_path, bad, error):
    step, middle, final, m = chain_fixture(package, tmp_path)
    if bad == "cycle":
        (middle / "native_bundle.json").write_text(json.dumps({"version": 1, "tool_weights": str(step)}))
    elif bad == "version":
        (middle / "native_bundle.json").write_text(json.dumps({"version": 2, "tool_weights": str(final)}))
    else:
        (final / "tools.json").write_text('{"tools":[]}')
    out = tmp_path / "bad-chain"
    with pytest.raises(ValueError, match=error):
        A.create_package(step, out, learned=["learned.npy"], optimizer=["learned.m.npy"],
                         capabilities=m["capabilities"], replay_pins=m["replay_pins"], evaluation_pins=m["evaluation_pins"])
    assert not out.exists()


def test_select_materialized_policy_only_and_keep_fixture_class(package):
    _, m = package
    c = select(m, [record(m), record(m, "valid", "run-valid", "trace-valid")])
    assert [x["record"]["split"] for x in c["examples"]] == ["train", "valid"]
    assert {x["receipt"]["evidence_class"] for x in c["examples"]} == {"fixture"}


@pytest.mark.parametrize("change,error", [
    ({"token_ids": []}, "unmaterialized"),
    ({"loss_mask": [0, 1, 1, 1, 0, 1]}, "forced responses"),
    ({"loss_mask": [0, 0, 0, 1, 0, 1]}, "policy actions"),
    ({"tokenizer_sha256": "b" * 64}, "tokenizer/actor ABI"),
    ({"package_id": "b" * 64}, "another package"),
    ({"split": "test"}, "heldout"),
    ({"token_ids": [0, 1, 2, 3, 4, 100]}, "token ID"),
    ({"split_provenance_sha256": None}, "split provenance"),
])
def test_bad_trace_rejected(package, change, error):
    _, m = package
    r = record(m)
    r.update(change)
    with pytest.raises(ValueError, match=error):
        select(m, [r, record(m, "valid", "run-valid", "trace-valid")])


def test_self_verified_flag_and_cross_actor_split_do_not_authorize(package):
    _, m = package
    r = record(m)
    r["verified"] = True
    with pytest.raises(ValueError, match="trusted receipt"):
        A.select_curriculum([r], {}, m, verifier_pins={"verifier": PIN})
    with pytest.raises(ValueError, match="split leakage"):
        select(m, [r, record(m, "valid", r["run_id"], "trace-valid")])
    with pytest.raises(ValueError, match="retention"):
        select(m, [r])
    receipts = {A.digest(r): dict(record_sha256=A.digest(r), package_id=m["package_id"],
                                verifier_sha256=PIN, evidence_class="native-replay")}
    with pytest.raises(ValueError, match="authenticated or replayed"):
        A.select_curriculum([r], receipts, m, verifier_pins={"verifier": PIN})


def test_job_requires_opt_in_and_all_pins(package, job):
    p, m = package
    j, d = job
    assert A.validate_job(j, p, d, opted_in=True, **kwargs(j, m)) == m
    with pytest.raises(ValueError, match="opt in"):
        A.validate_job(j, p, d, opted_in=False, **kwargs(j, m))
    with pytest.raises(ValueError, match="expired"):
        A.validate_job(j, p, d, opted_in=True, **{**kwargs(j, m), "now": 1000})
    with pytest.raises(ValueError, match="unexpected package"):
        A.validate_job(j, p, d, opted_in=True, **{**kwargs(j, m), "current_package_id": "b" * 64})
    j["seq"] += 1
    with pytest.raises(ValueError, match="job hash"):
        A.validate_job(j, p, d, opted_in=True, **kwargs(j, m))


def test_corrupt_or_unmasked_dataset_rejected(package, job):
    p, m = package
    j, d = job
    (d / "train.mask.bin").write_bytes(bytes([2] * 5))
    with pytest.raises(ValueError, match="dataset hash"):
        A.validate_job(j, p, d, opted_in=True, **kwargs(j, m))
    with pytest.raises(ValueError, match="force mask"):
        A.make_job(p, d, job_id="bad", steps=1, seq=4, seed=3, expires_at=1000,
                   curriculum_sha256=j["curriculum_sha256"])


def update(tmp_path, p, j):
    u = tmp_path / "update"
    u.mkdir()
    for n in j["allowed_files"]:
        shutil.copyfile(p / n, u / n)
    np.save(u / "learned.npy", np.array([[2, 3]], np.int16))
    pr = A.update_provenance(j, u, worker_id="same-host-fixture-donor", opted_in=True, evidence_class="fixture")
    return u, pr


def test_update_cannot_touch_protected_or_change_shape(package, job, tmp_path):
    p, m = package
    j, d = job
    u, pr = update(tmp_path, p, j)
    assert A.validate_update(j, p, d, u, pr, **kwargs(j, m)) == m
    (u / "act.json").write_text("{}")
    with pytest.raises(ValueError, match="exactly allowed"):
        A.validate_update(j, p, d, u, pr, **kwargs(j, m))
    (u / "act.json").unlink()
    np.save(u / "learned.npy", np.array([1, 2], np.int16))
    with pytest.raises(ValueError, match="corrupt update"):
        A.validate_update(j, p, d, u, pr, **kwargs(j, m))
    pr = A.update_provenance(j, u, worker_id="fixture", opted_in=True, evidence_class="fixture")
    with pytest.raises(ValueError, match="mutable format"):
        A.validate_update(j, p, d, u, pr, **kwargs(j, m))


def test_snapshot_restores_complete_bitexact_package(package, tmp_path):
    p, m = package
    expected = {x.relative_to(p): x.read_bytes() for x in p.rglob("*") if x.is_file()}
    saved = tmp_path / "snapshot"
    assert A.snapshot(p, saved) == m["package_id"]
    (p / "learned.npy").write_bytes(b"bad update")
    (p / "act.json").unlink()
    (p / "unexpected").write_bytes(b"bad metadata")
    A.restore(saved, p, expected_id=m["package_id"])
    assert expected == {x.relative_to(p): x.read_bytes() for x in p.rglob("*") if x.is_file()}
    with pytest.raises(ValueError, match="disjoint"):
        A.snapshot(p, p / "nested")


def test_native_boundary_replays_then_calls_existing_merger(package, job, tmp_path, monkeypatch):
    """Contract wiring only. Stubbed native calls explicitly confer no real-run evidence."""
    p, m = package
    j, d = job
    u, pr = update(tmp_path, p, j)
    calls = []

    def replay(*args, **kw):
        calls.append("replay")
        assert kw == dict(threads=1, device="cpu")
        return u, "fixture"

    def check(*args):
        calls.append("check")

    def merge(tool, out, names, base, results, **kw):
        calls.append("merge")
        assert kw == dict(momentum="zero", threads=1)
        shutil.copytree(results[0], out)

    monkeypatch.setattr(A.J, "run_job", replay)
    monkeypatch.setattr(A.J, "check", check)
    monkeypatch.setattr(A.J, "merge", merge)
    monkeypatch.setattr(A, "_check_native_roles", lambda *_: None)
    out = tmp_path / "candidate"
    result = A.verify_and_merge(j, p, d, u, pr, out, trainer=tmp_path / "trainer", tool=tmp_path / "tool", **kwargs(j, m))
    assert calls == ["replay", "check", "merge"]
    assert result["promotion_approved"] is False and result["donor_evidence_class"] == "fixture"
    assert A.check_package(out)["evaluation_pins"] == m["evaluation_pins"]
    assert (out / "act.json").read_bytes() == (p / "act.json").read_bytes()
    assert result["package_id"] != m["package_id"]
    (u / "learned.npy").write_bytes(b"tamper after provenance")
    calls.clear()
    with pytest.raises(ValueError, match="corrupt update"):
        A.verify_and_merge(j, p, d, u, pr, tmp_path / "never", trainer=tmp_path / "trainer", tool=tmp_path / "tool", **kwargs(j, m))
    assert calls == []


def tiny_step(tmp_path):
    """Less than 100KB of model/optimizer state, NumPy reference only."""
    from test_grow import trained
    step = trained(tmp_path, cfg=[8, 8, 1, 1, 2, 4, 1, 4], steps=1)
    (step.parent / "tokenizer.json").write_text('{"fixture":"eight-token-vocabulary"}')
    (step / "act.json").write_text('{"version":2,"schema":"fixture-common-call"}')
    (step / "circuit").mkdir()
    np.save(step / "circuit" / "fixed.npy", np.array([-1, 0, 1], np.int8))
    return step


def package_step(step, out, replay_pins=None):
    names = [p.name for p in step.glob("*.npy")]
    suffixes = (".m.npy", ".ct.npy", ".r2hi.npy", ".r2lo.npy", ".tacc.npy", ".tst.npy", ".tr2hi.npy", ".tr2lo.npy")
    opt = [n for n in names if n.endswith(suffixes)]
    learned = [n for n in names if n not in opt and n not in {"cfg.npy", "window.npy", "groups.npy"}]
    return A.create_package(step, out, learned=learned, optimizer=opt,
                            capabilities={"abi_version": "actor-v2-provisional", "skills": ["fixture"]},
                            replay_pins=replay_pins or {"fixture_runtime": PIN}, evaluation_pins={"judge_sha256": PIN})


@pytest.mark.parametrize("growth", [dict(layers=2), dict(ffn=3), dict(dmodel=16, heads=2),
                                    dict(layers=2, ffn=3, dmodel=16, heads=2)])
def test_tiny_growth_preserves_package_and_can_continue_learning(tmp_path, growth):
    from grow import core as G
    src = tiny_step(tmp_path / "s")
    p = tmp_path / "source-package"
    original = package_step(src, p)
    grown = tmp_path / "grown" / "step_00001"
    G.grow(str(p), str(grown), **growth, log=lambda _: None)
    # grow.core grows learned hybrid state; the protected agent envelope must be
    # copied as well. The validation below rejects dropping any one of these.
    for n, e in original["files"].items():
        if e["role"] == "protected" and n not in ("cfg.npy", "window.npy"):
            (grown / n).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p / n, grown / n)
    candidate = tmp_path / "grown-package"
    package_step(grown, candidate)
    tokens = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], np.int64)
    receipt = A.validate_growth(p, candidate, tokens)
    assert receipt["exact_initial_probe"] is True and receipt["capacity_benefit_measured"] is False
    before = G.logits(candidate, tokens)
    tr = G.load_trainer(str(candidate), B=1, T=4, steps=10)
    tr.step(np.array([1, 2, 3, 4]), np.array([2, 3, 4, 5]))
    after = tmp_path / "after" / "step_00002"
    G.save_trainer(tr, after)
    assert not np.array_equal(before, G.logits(after, tokens))
    assert A.check_package(candidate)["capabilities"] == original["capabilities"]
    # A correctly rehashed package that omits actor metadata is still invalid as
    # a growth candidate against its parent, even though its own hashes pass.
    changed = A.check_package(candidate)
    (candidate / "act.json").unlink()
    del changed["files"]["act.json"]
    A._write_manifest(candidate, changed)
    with pytest.raises(ValueError, match="protected assets"):
        A.validate_growth(p, candidate, tokens)


def test_grouped_growth_rejects_changed_group_scores_even_with_exact_word_logits(src2, tmp_path):
    from grow import core as G
    src = tmp_path / "source-step"
    shutil.copytree(src2, src)
    np.save(src / "cfg.npy", G.load_cfg(src2).vec())
    (src / "tokenizer.json").write_text('{"fixture":"grouped-vocabulary-72"}')
    p = tmp_path / "source-package"
    original = package_step(src, p)
    grown = tmp_path / "grown" / "step_00003"
    G.grow(str(p), str(grown), layers=3, log=lambda _: None)
    for name, entry in original["files"].items():
        if entry["role"] == "protected" and name not in ("cfg.npy", "window.npy"):
            (grown / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p / name, grown / name)
    candidate = tmp_path / "grown-package"
    package_step(grown, candidate)
    tokens = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], np.int64)
    assert A.validate_growth(p, candidate, tokens)["grouped_scores_checked"] is True
    old_words, old_groups = G.scores(candidate, tokens)
    head = candidate / "grp.npy"
    changed = A.check_package(candidate)
    np.save(head, -np.load(head))
    changed["files"]["grp.npy"].update(size=head.stat().st_size, sha256=A.J.file_sha(head))
    A._write_manifest(candidate, changed)
    new_words, new_groups = G.scores(candidate, tokens)
    assert np.array_equal(old_words, new_words)
    assert not np.array_equal(old_groups, new_groups)
    with pytest.raises(ValueError, match="group scores"):
        A.validate_growth(p, candidate, tokens)


@pytest.mark.parametrize("name", ["latent_v2.W.npy", "latent_v2.U.npy", "actor.z.npy", "actor.k.npy", "actor.ledger.npy"])
def test_unrecognized_or_ephemeral_state_is_not_donor_trainable(tmp_path, name):
    src = tiny_step(tmp_path / "source")
    np.save(src / name, np.array([0, 1], np.int8))
    p = tmp_path / "unsupported-state"
    m = package_step(src, p)
    d, ch = dataset(tmp_path, m)
    with pytest.raises(ValueError, match="unsupported mutable state"):
        A.make_job(p, d, job_id="wrong-state-abi", steps=1, seq=4, seed=3, expires_at=1000,
                   curriculum_sha256=ch, opts="")


@pytest.mark.parametrize("version", [1, 2])
def test_actual_latent_directory_cannot_be_silently_frozen_for_donation(tmp_path, version):
    src = tiny_step(tmp_path / "source")
    latent = src / "latent"
    latent.mkdir()
    np.save(latent / "meta.npy", np.array([version, 0, 4, 0, 8, 1, 0, 0], np.int64))
    np.save(latent / "lat.npy", np.zeros((8, 8), np.int16))
    np.save(latent / "lat.e.npy", np.ones(8, np.int64))
    np.save(latent / "lat.g.npy", np.ones(8, np.int64))
    p = tmp_path / "latent-package"
    m = package_step(src, p)
    data, curriculum = dataset(tmp_path, m)
    with pytest.raises(ValueError, match="latent parameter/optimizer state requires"):
        A.make_job(p, data, job_id="unsupported-latent", steps=1, seq=4, seed=3,
                   expires_at=1000, curriculum_sha256=curriculum, opts="")


def test_protected_lora_marker_cannot_change_full_weight_job_or_growth_semantics(tmp_path):
    src = tiny_step(tmp_path / "source")
    np.save(src / "lora.npy", np.array([2, 15], np.int64))
    p = tmp_path / "adapter-package"
    m = package_step(src, p)
    # Protecting activation metadata does not stop native auto-loading of
    # adapters, which freezes the base instead of performing a full-weight job.
    m["files"]["lora.npy"]["role"] = "protected"
    m = A._write_manifest(p, m)
    data, curriculum = dataset(tmp_path, m)
    with pytest.raises(ValueError, match="LoRA state requires"):
        A.make_job(p, data, job_id="unsupported-adapters", steps=1, seq=4, seed=3,
                   expires_at=1000, curriculum_sha256=curriculum, opts="")
    with pytest.raises(ValueError, match="LoRA growth requires"):
        A.validate_growth(p, p, np.array([[0, 1]], np.int64))


@pytest.fixture(scope="module")
def native_tools(tmp_path_factory):
    from tern import target
    from tern.compiler import build
    if not target.RUNS_COMPILED:
        pytest.skip("native tern programs cannot run on this platform")
    out = tmp_path_factory.mktemp("agent-native-tools")
    tools = {}
    for name, src in (("trainer", A.J.TRAINER_SRC), ("tool", A.J.TOOL_SRC)):
        tools[name] = out / name
        build(src.read_text(), str(tools[name]), src)
    return tools


def test_actual_tiny_native_donor_replay_merge_and_reject(package, tmp_path, native_tools):
    """Actual CPU native job+replay+merge, not browser or learned-skill evidence."""
    p = tmp_path / "native-package"
    pins = {name + "_sha256": A.J.file_sha(path) for name, path in native_tools.items()}
    m = package_step(tiny_step(tmp_path / "native-source"), p, pins)
    c = select(m, [record(m), record(m, "valid", "run-valid", "trace-valid")])
    d = tmp_path / "native-data"
    ch = A.prepare_job_data(native_tools["tool"], c, d, steps=1, seq=4, seed=3)
    assert np.fromfile(d / "train.mask.bin", np.uint8).tolist().count(0) > 0
    assert str(tmp_path) not in (d / "windows.txt").read_text()
    j = A.make_job(p, d, job_id="same-host-native-donor", steps=1, seq=4, seed=3,
                   expires_at=1000, curriculum_sha256=ch, opts="")
    A.validate_job(j, p, d, opted_in=True, **kwargs(j, m))
    trained, _ = A.J.run_job(native_tools["trainer"], tmp_path / "donor-run", p, d, 1, 4, 3,
                             opts="", threads=1, device="cpu")
    u = tmp_path / "native-update"
    u.mkdir()
    for n in j["allowed_files"]:
        shutil.copyfile(trained / n, u / n)
    pr = A.update_provenance(j, u, worker_id="same-host-native-fixture", opted_in=True, evidence_class="native-replay")
    out = tmp_path / "native-candidate"
    result = A.verify_and_merge(j, p, d, u, pr, out, **native_tools, **kwargs(j, m))
    assert result["native_replay_verified"] and result["verified_evidence_class"] == "native-replay"
    assert result["promotion_approved"] is False
    assert A.check_package(out)["files"]["circuit/fixed.npy"] == m["files"]["circuit/fixed.npy"]
    assert any((out / n).read_bytes() != (p / n).read_bytes() for n in j["allowed_files"])
    # A malicious donor can rehash its own update. Native replay still rejects it.
    values = np.load(u / "E.npy")
    values.flat[0] += 1
    np.save(u / "E.npy", values)
    bad = A.update_provenance(j, u, worker_id="same-host-malicious", opted_in=True, evidence_class="native-replay")
    with pytest.raises(ValueError, match="native replay mismatch"):
        A.verify_and_merge(j, p, d, u, bad, tmp_path / "rejected-candidate", **native_tools, **kwargs(j, m))
    assert not (tmp_path / "rejected-candidate").exists()


def test_native_jobdata_preserves_wide_vocabulary_and_masks(package, tmp_path, native_tools):
    p, m = package
    cfg = np.load(p / "cfg.npy")
    cfg[0] = 70001
    np.save(p / "cfg.npy", cfg)
    m["vocab_size"] = 70001
    m["files"]["cfg.npy"].update(size=(p / "cfg.npy").stat().st_size, sha256=A.J.file_sha(p / "cfg.npy"))
    m = A._write_manifest(p, m)
    train, valid = record(m), record(m, "valid", "run-valid", "trace-valid")
    train["token_ids"] = valid["token_ids"] = [0, 65536, 70000, 65537, 69999, 65538]
    c = select(m, [train, valid])
    data = tmp_path / "wide-data"
    A.prepare_job_data(native_tools["tool"], c, data, steps=1, seq=4, seed=3)
    ids = np.fromfile(data / "train.bin", "<u4")
    assert ids.max() == 70000 and 65536 in ids
    assert set(np.fromfile(data / "train.mask.bin", np.uint8)) == {0, 1}
    A._check_dataset(data, 1, 4, 70001)


def test_client_rejects_unsafe_manifest_before_asset_resolution(package, job):
    """A valid hash cannot authorize path traversal before byte validation."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node unavailable")
    _, manifest = package
    contract, _ = job
    manifest = copy.deepcopy(manifest)
    manifest["files"]["../escape.npy"] = dict(role="protected",size=1,sha256=PIN)
    manifest["package_id"] = A.digest({k:v for k,v in manifest.items() if k != "package_id"})
    contract = {**contract,"package_id":manifest["package_id"]}
    contract["job_sha256"] = A.digest({k:v for k,v in contract.items() if k != "job_sha256"})
    script = r"""
const x=JSON.parse(require('fs').readFileSync(0,'utf8'));
const core=require('./crowd/static/llm_core.js');require('./crowd/static/agent_package.js');
let requests=0,prepared=0,touched=0,error=null;
global.fetch=async url=>{
  requests++;
  if(url.endsWith('/contract')) return {ok:true,json:async()=>x.job};
  if(url.endsWith('/assets/agent-package.json')) return {ok:true,json:async()=>x.manifest};
  if(url.includes('/api/llm/job?')) return {ok:true,text:async()=>
    `job fixture\nstate 0\nmode full\nagent_contract /contract\nagent_assets /assets/\nagent_package_id ${x.manifest.package_id}\nagent_contract_sha ${x.job.job_sha256}\n`};
  throw new Error('unexpected asset fetch');
};
const io={say:()=>{},prepare:async()=>{prepared++;},rmrf:async()=>{touched++;throw new Error('unexpected state touch');}};
(async()=>{
  try {await core.run('http://fixture.invalid','fixture',io,{},
    {optedIn:true,requireProtectedAgent:true});} catch(e) {error=e.message;}
  console.log(JSON.stringify({requests,prepared,touched,error}));
})();
"""
    run = subprocess.run([node,"-e",script],cwd=A.J.ROOT,input=json.dumps(dict(manifest=manifest,job=contract)),
                         capture_output=True,text=True,timeout=10)
    assert run.returncode == 0, run.stderr
    got = json.loads(run.stdout)
    assert got["requests"] == 3 and got["prepared"] == got["touched"] == 0
    assert "bad asset name" in got["error"]


@pytest.mark.parametrize("schedule", [None, "staged"])
@pytest.mark.parametrize("storage", [False, True])
def test_browser_contract_matches_python_and_rejects_unconsented_tamper(package, job, tmp_path, schedule, storage):
    """Run browser-compatible JS in Node; this is explicitly not a browser GPU run."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node unavailable")
    p, m = package
    j, d = job
    if schedule is not None:
        j["verification_schedule"] = schedule
        j["job_sha256"] = A.digest({k: v for k, v in j.items() if k != "job_sha256"})
    assert A.validate_job(j, p, d, opted_in=True, **kwargs(j, m)) == m
    invalid = {**j, "verification_schedule": "automatic-unverified-promotion"}
    invalid["job_sha256"] = A.digest({k: v for k, v in invalid.items() if k != "job_sha256"})
    with pytest.raises(ValueError, match="unsupported verification schedule"):
        A.validate_job(invalid, p, d, opted_in=True, **kwargs(invalid, m))
    u, _ = update(tmp_path, p, j)
    def encoded(directory):
        return {n: base64.b64encode((directory / n).read_bytes()).decode() for n in A._files(directory)}
    payload = dict(m=m, job=j, assets=encoded(p), data=encoded(d), update=encoded(u), storage=storage,
                   unicode={"/": "slash / vocabulary", "😀": 1, "\ue000": [2], "10": 10, "2": 2,
                            "__proto__": {"literal": "must remain in the canonical digest"}})
    script = r"""
const A = require('./crowd/static/agent_package.js');
let input = ''; process.stdin.setEncoding('utf8');
process.stdin.on('data', b => input += b);
process.stdin.on('end', async () => {
  try {
    const x = JSON.parse(input);
    const source = b => x.storage ? new Blob([b]) : b;
    const map = o => new Map(Object.entries(o).map(([n,b]) => [n, source(new Uint8Array(Buffer.from(b,'base64')))]));
    const assets=map(x.assets), data=map(x.data), update=map(x.update);
    const options={optedIn:true,expectedJobSha256:x.job.job_sha256,currentPackageId:x.m.package_id,now:5};
    const checked=await A.validateJob(x.job,x.m,assets,data,options);
    const result=await A.validateUpdate(x.job,assets,update);
    let rejected=0;
    for(const n of ['lora.npy','latent/lat.npy']) {
      const unsupported={...x.m,files:{...x.m.files,[n]:{role:'protected',size:1,sha256:'a'.repeat(64)}}};
      delete unsupported.package_id;
      unsupported.package_id=await A.digest(unsupported);
      await A.checkManifest(unsupported,unsupported.package_id); // archival metadata is distinct from training
      try {await A.checkManifest(unsupported,unsupported.package_id,{forTraining:true});}
      catch(e) {if(/separately versioned donor/.test(e.message)) rejected++;}
    }
    const invalid={...x.job,verification_schedule:'automatic-unverified-promotion'};
    delete invalid.job_sha256;
    invalid.job_sha256=await A.digest(invalid);
    try {await A.validateJob(invalid,x.m,assets,data,{...options,expectedJobSha256:invalid.job_sha256});}
    catch(e) {rejected++;}
    try {await A.validateJob(x.job,x.m,assets,data,{...options,optedIn:false});} catch(e) {rejected++;}
    const corrupt = new Uint8Array(Buffer.from(x.data['train.bin'],'base64')); corrupt[0] ^= 1;
    data.set('train.bin',source(corrupt));
    try {await A.validateJob(x.job,x.m,assets,data,options);} catch(e) {rejected++;}
    update.set('act.json',new Uint8Array([1]));
    try {await A.validateUpdate(x.job,assets,update);} catch(e) {rejected++;}
    console.log(JSON.stringify({checked,result,rejected,unicodeSha:await A.digest(x.unicode),
      args:A.trainingArgs(x.job,{run:'/run',state:'/state',data:'/data'})}));
  } catch(e) {console.error(e.stack); process.exitCode=1;}
});
"""
    result = subprocess.run([node, "-e", script], input=json.dumps(payload), text=True,
                            cwd=A.J.ROOT, capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr
    got = json.loads(result.stdout)
    assert got["checked"]["validated"] is True and got["checked"]["webgpuCertified"] is False
    assert got["result"]["updateSha256"] == A.digest(A._files(u))
    assert got["rejected"] == 6
    assert got["unicodeSha"] == A.digest(payload["unicode"])
    assert got["args"] == ["train", "/run"] + A.J.job_args("/state", "/data", j["steps"], j["seq"], j["seed"], j["opts"])
