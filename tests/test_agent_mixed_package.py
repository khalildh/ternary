"""Tiny whole-package fixtures; no real model, browser, replay or quality claim."""
import copy
import json

import numpy as np
import pytest

from crowd import agent_package as P
from crowd import agent_joint_package as J
from crowd import agent_mixed_contract as C
from crowd import agent_mixed_package as M
from test_agent_mixed_contract import mixed, make_ordinary_zero_latent  # noqa: F401
from test_agent_joint_contract import checkpoint  # noqa: F401
from test_agent_latent_state import state  # noqa: F401


@pytest.fixture
def inputs(mixed,tmp_path):
    weights=tmp_path/"approved-circuit";component=weights/"component";component.mkdir(parents=True)
    np.save(component/"fixed.npy",np.array([-1,0,1],np.int8))
    tools=dict(tools=[dict(kind="fixture",dir="component")])
    (weights/"tools.json").write_text(json.dumps(tools))
    (mixed/"tools.json").write_text(json.dumps(tools))
    (mixed/"native_bundle.json").write_text(json.dumps(dict(version=1,tool_weights=str(weights))))
    (mixed/"tokenizer.json").write_text('{"kind":"fixture-tokenizer"}')
    runtime=tmp_path/"actor.bin";runtime.write_bytes(b"runtime-fixture-not-executed")
    caps=dict(abi_version="mixed-source-fixture",asset_paths=["component","runtime"],
        asset_pins={"tools.json":P.J.sha256_bytes(P.canonical(tools)+b"\n"),
                    "component/fixed.npy":P.J.file_sha(component/"fixed.npy"),
                    "runtime/actor.bin":P.J.file_sha(runtime)})
    options=dict(expected_source_inventory_sha256=P.digest(P._files(mixed)),
        protected_source_files=C.describe_checkpoint(mixed)["unclassified_source_files"],
        capabilities=caps,replay_pins={"trainer_sha256":"a"*64},evaluation_pins={"heldout_sha256":"b"*64},
        protected_assets={"runtime/actor.bin":runtime})
    return mixed,options


def test_whole_source_and_fixed_assets_are_portable_with_separate_domains(inputs,tmp_path):
    source,options=inputs;before=P._files(source);out=tmp_path/"package"
    manifest=M.create_source_package(source,out,**options)
    assert manifest==M.check_source_package(out,manifest["package_id"])
    assert P._files(source)==before
    assert manifest["qualification"]=="unqualified-source-snapshot" and manifest["format"]==M.FORMAT
    assert manifest["training_state_abi"]==C.ABI and manifest["gradient_counter_profile"]==C.GRADIENT
    continuation=manifest["continuation"]
    assert continuation["global_steps"]==5 and continuation["class_steps"]==dict(language_sft=2,skill_sft=1,actor_phase=2)
    assert continuation["latent_u_steps"]==2 and continuation["embedding_u_steps"]==9
    assert continuation["base_rule_domains"]["E"]["steps"]==0
    assert manifest["profile"]["fixed_capture_profile"]["package_sha256"]=="3"*64
    assert manifest["source_inventory_sha256"]==P.digest(before)
    assert not (out/"native_bundle.json").exists()
    assert manifest["files"]["latent/lat.npy"]["role"]=="learned"
    assert manifest["files"]["latent/trit.acc.npy"]["role"]=="optimizer"
    assert manifest["files"]["bucket.meta.npy"]["role"]=="continuation"
    assert manifest["files"]["bucket.classes.npy"]["role"]=="protected"
    for name,entry in before.items():
        if name not in ("native_bundle.json","tools.json"):
            assert P.J.file_sha(out/name)==entry["sha256"]
    for name in ("component/fixed.npy","runtime/actor.bin"):
        assert manifest["files"][name]["role"]=="protected"
    with pytest.raises(ValueError):P.check_package(out,manifest["package_id"])
    with pytest.raises(ValueError):J.check_source_package(out,manifest["package_id"])


@pytest.mark.parametrize("fault",["source-pin","classification","runtime-pin","source-budget","package-budget"])
def test_unpinned_or_oversized_source_never_leaves_an_output(inputs,tmp_path,fault):
    source,options=inputs;options=copy.deepcopy(options);before=P._files(source)
    if fault=="source-pin":options["expected_source_inventory_sha256"]="f"*64
    elif fault=="classification":options["protected_source_files"].remove("tools.json")
    elif fault=="runtime-pin":del options["capabilities"]["asset_pins"]["runtime/actor.bin"]
    elif fault=="source-budget":options["max_source_bytes"]=1
    else:options["max_package_bytes"]=1
    out=tmp_path/"refused"
    with pytest.raises(ValueError):M.create_source_package(source,out,**options)
    assert not out.exists() and P._files(source)==before


@pytest.mark.parametrize("fault",["class-counts","embedding-clock","capture-profile","protected-role",
                                  "source-bytes","gradient","qualification","extra-file"])
def test_rehashed_manifest_cannot_hide_source_or_profile_changes(inputs,tmp_path,fault):
    source,options=inputs;out=tmp_path/"package"
    manifest=M.create_source_package(source,out,**options)
    if fault=="class-counts":manifest["continuation"]["class_steps"]["skill_sft"]+=1
    elif fault=="embedding-clock":manifest["continuation"]["embedding_u_steps"]+=1
    elif fault=="capture-profile":manifest["profile"]["fixed_capture_profile"]["package_sha256"]="f"*64
    elif fault=="protected-role":manifest["files"]["component/fixed.npy"]["role"]="learned"
    elif fault=="source-bytes":
        path=out/"E.m.npy";value=np.load(path);value[0,0]=1;np.save(path,value)
        manifest["files"]["E.m.npy"].update(size=path.stat().st_size,sha256=P.J.file_sha(path))
    elif fault=="gradient":manifest["gradient_counter_profile"]="ordinary_hybrid_session_v1"
    elif fault=="qualification":manifest["qualification"]="browser-verified"
    else:
        path=out/"undeclared";path.write_bytes(b"not permitted")
    changed=P._write_manifest(out,manifest)
    with pytest.raises(ValueError):M.check_source_package(out,changed["package_id"])


@pytest.mark.parametrize("marker",["native_binding.json","BOUND.sha256"])
def test_bound_native_source_is_not_flattened(inputs,tmp_path,marker):
    source,options=inputs;(source/marker).write_text('preserve-original-binding')
    out=tmp_path/"refused"
    with pytest.raises(ValueError,match="separately versioned"):
        M.create_source_package(source,out,**options)
    assert not out.exists() and (source/marker).read_text()=='preserve-original-binding'


def test_constructor_failure_cannot_remove_an_output_it_did_not_create(inputs,tmp_path,monkeypatch):
    source,options=inputs;out=tmp_path/"concurrent-output"
    def another_creator(_source,target,**_kwargs):
        target.mkdir();(target/"unrelated").write_text('preserve')
        raise FileExistsError('simulated concurrent destination creator')
    monkeypatch.setattr(P,"create_package",another_creator)
    with pytest.raises(FileExistsError):M.create_source_package(source,out,**options)
    assert (out/"unrelated").read_text()=='preserve'


def test_all_ordinary_snapshot_keeps_all_latent_payload_bytes_and_zero_U(inputs,tmp_path):
    source,options=inputs;make_ordinary_zero_latent(source)
    options["expected_source_inventory_sha256"]=P.digest(P._files(source))
    before=P._files(source/"latent");out=tmp_path/"ordinary-package"
    manifest=M.create_source_package(source,out,**options)
    assert M.check_source_package(out,manifest["package_id"])==manifest
    assert manifest["continuation"]["class_steps"]==dict(language_sft=3,skill_sft=2,actor_phase=0)
    assert manifest["continuation"]["latent_u_steps"]==0
    assert P._files(source/"latent")==P._files(out/"latent")==before


def test_teacher_snapshot_requires_explicit_version_and_keeps_job_admission_closed(inputs,tmp_path):
    from test_agent_mixed_contract import make_teacher_profile
    from crowd import agent_mixed_jobs as Jobs

    source,options=inputs;make_teacher_profile(source)
    description=C.describe_checkpoint(source)
    before=P._files(source)
    options.update(expected_source_inventory_sha256=P.digest(before),
                   protected_source_files=description["unclassified_source_files"])
    out=tmp_path/"teacher-package"
    with pytest.raises(ValueError,match="explicitly requested source ABI"):
        M.create_source_package(source,out,**options)
    assert not out.exists()
    manifest=M.create_source_package(source,out,training_state_abi=C.TEACHER_ABI,**options)
    package_id=manifest["package_id"]
    assert manifest==M.check_source_package(out,package_id,expected_training_state_abi=C.TEACHER_ABI)
    assert manifest["format"]==M.TEACHER_FORMAT and manifest["kind"]==M.TEACHER_KIND
    assert manifest["qualification"]=="unqualified-source-snapshot"
    assert manifest["profile"]["learning_rate_peak_i64_decimal"]=="268435"
    assert manifest["continuation"]["class_steps"]==dict(language_sft=1,skill_sft=1,actor_phase=0,teacher_phase=2)
    assert manifest["continuation"]["latent_u_steps"]==2
    assert P._files(source)==before
    with pytest.raises(ValueError,match="unsupported mixed container profile"):
        M.check_source_package(out,package_id)
    with pytest.raises(ValueError,match="unsupported mixed container profile"):
        Jobs.make_job(out,tmp_path/"inputs",expected_package_id=package_id,steps=1,trainer=tmp_path/"trainer",
            receipt={},receipt_verifier=None,expected_receipt_verifier_sha256="a"*64,opted_in=True)
    with pytest.raises(ValueError):
        P.check_package(out,package_id)
