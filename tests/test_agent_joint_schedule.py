"""Logical identity tests only; no dataset/optimizer/native transition proof."""
import copy
import hashlib
import json

import pytest

from crowd import agent_package as P
from crowd import agent_joint_schedule as S


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def legacy():
    value=dict(version=1,kind="exact-phase-schedule",dataset_canonical_sha256="c"*64,
        purpose="preserved historical provenance",buckets=[
            dict(path="/original/machine/data",N=21,K=1,S=2,pin="a"*64),
            dict(path="../historical/other",N=35,K=2,S=1,pin="b"*64)],order=[0,1,0])
    return (json.dumps(value,indent=2)+"\n").encode()


def produced(legacy):
    return S.make_logical(legacy,expected_legacy_sha256=sha(legacy),
        ordered_bucket_ids=["explicit-A","explicit-B"],dataset_canonical_sha256="c"*64)


def test_path_free_explicit_ids_preserve_exact_logical_projection_without_admission(legacy):
    raw,receipt=produced(legacy)
    spec=S.validate_logical(raw,expected_sha256=sha(raw))
    assert raw==P.canonical(spec) and b"original/machine" not in raw and b"historical/other" not in raw
    assert [e["id"] for e in spec["buckets"]]==["explicit-A","explicit-B"]
    assert spec["order"]==[0,1,0] and [e["S"] for e in spec["buckets"]]==[2,1]
    assert receipt["legacy_schedule_sha256"]==sha(legacy)
    assert receipt["structural_projection_checked"]
    assert not any(receipt[k] for k in ("dataset_contents_verified","source_optimizer_state_verified",
                                       "native_transition_verified","donor_admission"))
    assert sha(raw)!=sha(legacy)


@pytest.mark.parametrize("change", ["profile","bucket-pin","order","id","dataset"])
def test_rehashed_logical_edit_cannot_pass_the_original_projection(legacy,change):
    raw,_=produced(legacy);value=json.loads(raw)
    if change=="profile":value["buckets"][0]["N"]+=1
    elif change=="bucket-pin":value["buckets"][0]["pin"]="d"*64
    elif change=="order":value["order"]=[1,0,0]
    elif change=="id":value["buckets"][0]["id"]="renamed"
    else:value["dataset_canonical_sha256"]="d"*64
    bad=P.canonical(value)
    with pytest.raises(ValueError):
        S.check_projection(legacy,bad,expected_legacy_sha256=sha(legacy),expected_logical_sha256=sha(bad),
                           ordered_bucket_ids=["explicit-A","explicit-B"])


@pytest.mark.parametrize("ids", [[],["one"],["same","same"],["", "ok"],["a\x00","b"]])
def test_ids_are_explicit_bounded_unique_opaque_labels(legacy,ids):
    with pytest.raises(ValueError):
        S.make_logical(legacy,expected_legacy_sha256=sha(legacy),ordered_bucket_ids=ids,dataset_canonical_sha256="c"*64)


@pytest.mark.parametrize("change", ["duplicate-key","unknown-field","path-field","bool-N","bad-K","bad-index"])
def test_ambiguous_or_unknown_logical_schema_fails_even_with_new_raw_hash(legacy,change):
    raw,_=produced(legacy);value=json.loads(raw)
    if change=="duplicate-key":
        bad=b'{"version":1,'+raw[1:]
    else:
        if change=="unknown-field":value["silent_semantic_override"]=True
        elif change=="path-field":value["buckets"][0]["path"]="/unexpected/path"
        elif change=="bool-N":value["buckets"][0]["N"]=True
        elif change=="bad-K":value["buckets"][0]["K"]=3
        else:value["order"][0]=2
        bad=P.canonical(value)
    with pytest.raises(ValueError):S.validate_logical(bad,expected_sha256=sha(bad))


def test_pinned_whitespace_is_preserved_and_never_silently_rehashed(legacy):
    raw,_=produced(legacy)
    changed=raw+b"\n"
    with pytest.raises(ValueError,match="external pin"):
        S.validate_logical(changed,expected_sha256=sha(raw))
    # A publisher can explicitly pin a distinct byte representation. Validation
    # does not rewrite it into the producer's canonical representation.
    assert S.validate_logical(changed,expected_sha256=sha(changed))==json.loads(raw)
