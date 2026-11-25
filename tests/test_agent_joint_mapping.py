"""External mapping/transition identity only; no native update or data certificate."""
import hashlib
import json

import numpy as np
import pytest

from crowd import agent_package as P
from crowd import agent_joint_schedule as S
from test_agent_joint_contract import checkpoint  # noqa: F401
from test_agent_latent_state import state  # noqa: F401


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def inputs(checkpoint,tmp_path):
    legacy=(checkpoint / "schedule.json").read_bytes()
    ids=["explicit-one","explicit-two"]
    logical,_=S.make_logical(legacy,expected_legacy_sha256=sha(legacy),ordered_bucket_ids=ids,
                             dataset_canonical_sha256="c"*64)
    root=tmp_path / "job";root.mkdir()
    locations=[]
    for i,name in enumerate(ids):
        relative=f"datasets/{i}"
        directory=root / relative;directory.mkdir(parents=True)
        # Path checks deliberately do not claim these placeholder bytes are
        # valid training arrays or have the logical schedule's native data pin.
        for file in ("tokens.npy","targets.npy","ledger.npy","initial_z.npy"):
            (directory / file).write_bytes(b"fixture placeholder; not a numpy array")
        locations.append(dict(id=name,path=relative))
    mapping=S.make_mapping(logical,expected_logical_sha256=sha(logical),locations=locations)
    transition=S.make_transition(checkpoint,legacy_raw=legacy,logical_raw=logical,
        expected_legacy_sha256=sha(legacy),expected_logical_sha256=sha(logical),ordered_bucket_ids=ids)
    return dict(source=checkpoint,legacy=legacy,ids=ids,logical=logical,root=root,mapping=mapping,transition=transition)


def validate_map(x,raw=None,root=None):
    raw=x["mapping"] if raw is None else raw
    return S.validate_mapping(raw,expected_sha256=sha(raw),logical_raw=x["logical"],
                              expected_logical_sha256=sha(x["logical"]),root=x["root"] if root is None else root)


def validate_transition(x,raw=None):
    raw=x["transition"] if raw is None else raw
    return S.validate_transition(raw,expected_sha256=sha(raw),source=x["source"],legacy_raw=x["legacy"],
        logical_raw=x["logical"],expected_legacy_sha256=sha(x["legacy"]),
        expected_logical_sha256=sha(x["logical"]),ordered_bucket_ids=x["ids"])


def test_independent_mapping_and_small_continuation_keep_source_bytes_unchanged(inputs):
    x=inputs;before=P._files(x["source"])
    assert validate_map(x)==json.loads(x["mapping"])
    receipt=validate_transition(x)
    assert receipt["source_continuation_sha256"]==S.continuation_pin(x["source"])
    assert P._files(x["source"])==before
    # The small native continuation pin cannot authenticate the big base/U
    # inventory. Changing a base optimizer byte is invisible to this small pin.
    old=S.continuation_pin(x["source"])
    path=x["source"] / "E.m.npy";value=np.load(path);value[0,0]=1;np.save(path,value)
    assert S.continuation_pin(x["source"])==old
    assert P._files(x["source"])!=before


@pytest.mark.parametrize("path", ["/absolute","../escape","datasets/../0","datasets/./0",
                                   "datasets//0","datasets\\0","has space"])
def test_mapping_never_accepts_unsafe_relative_paths(inputs,path):
    value=json.loads(inputs["mapping"]);value["buckets"][0]["path"]=path
    with pytest.raises(ValueError):validate_map(inputs,P.canonical(value))


@pytest.mark.parametrize("change", ["duplicate-id","missing-id","wrong-logical","unknown-key","duplicate-key"])
def test_self_rehashed_mapping_cannot_change_its_bound_schema(inputs,change):
    value=json.loads(inputs["mapping"])
    if change=="duplicate-key":
        bad=b'{"version":0,'+inputs["mapping"][1:]
    else:
        if change=="duplicate-id":value["buckets"][1]["id"]=value["buckets"][0]["id"]
        elif change=="missing-id":value["buckets"].pop()
        elif change=="wrong-logical":value["logical_schedule_sha256"]="f"*64
        else:value["fallback_to_original_paths"]=True
        bad=P.canonical(value)
    with pytest.raises(ValueError):validate_map(inputs,bad)


@pytest.mark.parametrize("change", ["directory-link","data-link","dangling-sidecar","missing-data"])
def test_mapping_component_data_and_optional_file_links_fail(inputs,tmp_path,change):
    root=inputs["root"];directory=root / "datasets/0"
    if change=="directory-link":
        target=tmp_path / "moved";directory.rename(target);directory.symlink_to(target,target_is_directory=True)
    elif change=="data-link":
        target=tmp_path / "bytes";target.write_bytes(b"opaque")
        (directory / "tokens.npy").unlink();(directory / "tokens.npy").symlink_to(target)
    elif change=="dangling-sidecar":
        (directory / "phase_manifest.json").symlink_to(tmp_path / "missing")
    else:
        (directory / "ledger.npy").unlink()
    with pytest.raises(ValueError):validate_map(inputs)


def test_explicit_process_root_alias_is_canonicalized_without_becoming_an_asset_path(inputs,tmp_path):
    alias=tmp_path / "root-alias";alias.symlink_to(inputs["root"],target_is_directory=True)
    assert validate_map(inputs,root=alias)==json.loads(inputs["mapping"])


@pytest.mark.parametrize("name", S.CONTINUATION_FILES)
def test_every_small_continuation_member_is_bound(inputs,name):
    with (inputs["source"] / name).open("ab") as stream:stream.write(b"x")
    with pytest.raises(ValueError,match="identity differs"):
        validate_transition(inputs)


@pytest.mark.parametrize("change", ["unknown","ids","legacy-pin","logical-pin","small-state-pin","duplicate"])
def test_transition_cannot_authorize_restarts_or_rebind_identity(inputs,change):
    value=json.loads(inputs["transition"])
    if change=="duplicate":bad=b'{"version":0,'+inputs["transition"][1:]
    else:
        if change=="unknown":value["optimizer_restart"]=True
        elif change=="ids":value["legacy_bucket_ids"].reverse()
        elif change=="legacy-pin":value["legacy_schedule_sha256"]="f"*64
        elif change=="logical-pin":value["logical_schedule_sha256"]="f"*64
        else:value["source_continuation_sha256"]="f"*64
        bad=P.canonical(value)
    with pytest.raises(ValueError):validate_transition(inputs,bad)


def test_mapping_path_validation_is_not_dataset_byte_verification(inputs):
    first=validate_map(inputs)
    (inputs["root"] / "datasets/0/tokens.npy").write_bytes(b"changed invalid array")
    assert validate_map(inputs)==first  # the native data-pin gate is still required
