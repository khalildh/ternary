"""Exact-byte source packaging fixtures, never native donor/quality certificates."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from crowd import agent_package as P
from crowd import agent_joint_contract as C
from crowd import agent_joint_package as J
from test_agent_joint_contract import checkpoint  # noqa: F401
from test_agent_latent_state import state  # noqa: F401


@pytest.fixture
def inputs(checkpoint,tmp_path):
    weights=tmp_path / "approved-circuit-fixture"
    component=weights / "component";component.mkdir(parents=True)
    np.save(component / "fixed.npy",np.array([-1,0,1],np.int8))
    discovery=weights / "actor_descriptors";discovery.mkdir()
    np.save(discovery / "descriptor_tokens.npy",np.array([2**32-1,1],np.int64))
    tools=dict(tools=[dict(kind="fixture",dir="component")])
    (weights / "tools.json").write_text(json.dumps(tools))
    (checkpoint / "tools.json").write_text(json.dumps(tools))
    (checkpoint / "native_bundle.json").write_text(json.dumps(dict(version=1,tool_weights=str(weights))))
    (checkpoint / "tokenizer.json").write_text('{"namespace":"fixture"}')
    (checkpoint / "E.tset.txt").write_text("egamma=0.0005\netau=0.05\nefrac=5\nelr=0\n")
    runtime=tmp_path / "actor.bin";runtime.write_bytes(b"compiled-runtime-fixture-not-executed")
    caps=dict(abi_version="fixture-unqualified-joint",asset_paths=["component","runtime","actor_descriptors"],
        asset_pins={"tools.json":P.J.sha256_bytes(P.canonical(tools)+b"\n"),
                    "component/fixed.npy":P.J.file_sha(component / "fixed.npy"),
                    "actor_descriptors/descriptor_tokens.npy":P.J.file_sha(discovery / "descriptor_tokens.npy"),
                    "runtime/actor.bin":P.J.file_sha(runtime)})
    options=dict(expected_source_inventory_sha256=P.digest(P._files(checkpoint)),
        protected_source_files=C.describe_checkpoint(checkpoint)["unclassified_source_files"],
        capabilities=caps,replay_pins={"trainer_sha256":"a"*64},evaluation_pins={"heldout_sha256":"b"*64},
        protected_assets={"runtime/actor.bin":runtime})
    return checkpoint,options


def test_exact_source_snapshot_materializes_protected_assets_and_never_enters_full_v1(inputs,tmp_path):
    source,options=inputs
    before=P._files(source)
    package=tmp_path / "package"
    m=J.create_source_package(source,package,**options)
    assert P._files(source)==before and m==J.check_source_package(package,m["package_id"])
    assert m["kind"]==J.KIND and m["qualification"]=="unqualified-source-snapshot"
    assert m["source_inventory_sha256"]==P.digest(before)
    assert m["files"]["latent/lat.npy"]["role"]=="learned"
    assert m["files"]["latent/trit.acc.npy"]["role"]=="optimizer"
    assert m["files"]["bucket.cursors.npy"]["role"]=="continuation"
    assert m["files"]["latent/lat.e.npy"]["role"]=="protected"
    assert m["files"]["component/fixed.npy"]["role"]=="protected"
    assert not (package / "native_bundle.json").exists()
    assert m["continuation"]["base_rule_domains"]["E"]["steps"]==0
    assert m["continuation"]["embedding_u_steps"]==9
    assert m["continuation"]["phase_steps"]==2 and m["continuation"]["next_schedule_position"]==1
    for name in C.describe_checkpoint(source)["headers"]:
        assert (source / name).read_bytes()==(package / name).read_bytes()
    for name in J.LATENT_ROLES:
        assert (source / "latent" / name).read_bytes()==(package / "latent" / name).read_bytes()
    # Existing native/full-v1 job paths cannot acquire this new container.
    with pytest.raises(ValueError,match="identity/format"):
        P.check_package(package,m["package_id"])


@pytest.mark.parametrize("failure", ["source-pin","classification","runtime-pin","tool-schema-pin",
                                     "source-budget","package-budget"])
def test_failed_binding_never_leaves_a_joint_package(inputs,tmp_path,failure):
    source,options=inputs
    options=copy.deepcopy(options)
    if failure=="source-pin":
        options["expected_source_inventory_sha256"]="f"*64
    elif failure=="classification":
        options["protected_source_files"].remove("E.tset.txt")
    elif failure in ("runtime-pin","tool-schema-pin"):
        name="runtime/actor.bin" if failure=="runtime-pin" else "tools.json"
        del options["capabilities"]["asset_pins"][name]
    elif failure=="source-budget":
        options["max_source_bytes"]=1
    else:
        options["max_package_bytes"]=1
    out=tmp_path / "must-not-exist"
    with pytest.raises(ValueError):
        J.create_source_package(source,out,**options)
    assert not out.exists()


@pytest.mark.parametrize("tamper", ["fixed-graph","role","profile","continuation","source-bytes","inventory"])
def test_rehashed_metadata_cannot_hide_snapshot_or_interface_corruption(inputs,tmp_path,tamper):
    source,options=inputs
    out=tmp_path / "package"
    m=J.create_source_package(source,out,**options)
    if tamper=="fixed-graph":
        path=out / "component/fixed.npy"
        value=np.load(path);value[0]=1;np.save(path,value)
        m["files"]["component/fixed.npy"].update(size=path.stat().st_size,sha256=P.J.file_sha(path))
    elif tamper=="role":
        m["files"]["component/fixed.npy"]["role"]="learned"
    elif tamper=="profile":
        m["profile"]["lr"]+=1
    elif tamper=="continuation":
        m["continuation"]["base_rule_domains"]["E"]["steps"]=9
    elif tamper=="source-bytes":
        path=out / "E.m.npy"
        value=np.load(path);value[0,0]=1;np.save(path,value)
        m["files"]["E.m.npy"].update(size=path.stat().st_size,sha256=P.J.file_sha(path))
    else:
        (out / "unlisted.npy").write_bytes(b"unexpected")
    m=P._write_manifest(out,m)
    # Even with a newly computed metadata hash, pinned snapshot/static/profile
    # invariants reject the corruption. A trusted prior package ID is stronger.
    with pytest.raises(ValueError):
        J.check_source_package(out,m["package_id"])


def test_external_package_id_blocks_a_self_rehashed_claim(inputs,tmp_path):
    source,options=inputs
    out=tmp_path / "package"
    m=J.create_source_package(source,out,**options)
    original=m["package_id"]
    m["capabilities"]["unapproved_claim"]="new metadata"
    P._write_manifest(out,m)
    with pytest.raises(ValueError,match="external pin"):
        J.check_source_package(out,original)


def test_duplicate_or_unknown_manifest_fields_cannot_smuggle_qualification(inputs,tmp_path):
    source,options=inputs
    out=tmp_path / "package"
    m=J.create_source_package(source,out,**options)
    path=out / P.MANIFEST
    original=path.read_bytes()
    # JSON parsers often choose the last occurrence. Reject the raw ambiguity,
    # even though the parsed dictionary could retain the original package hash.
    path.write_bytes(b'{"qualification":"approved",'+original.lstrip()[1:])
    with pytest.raises(ValueError,match="duplicate"):
        J.check_source_package(out,m["package_id"])
    path.write_bytes(original)
    m["native_admission"]=True
    m=P._write_manifest(out,m)
    with pytest.raises(ValueError,match="unknown/missing"):
        J.check_source_package(out,m["package_id"])
