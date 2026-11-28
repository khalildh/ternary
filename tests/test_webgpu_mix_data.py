import json

import pytest

from crowd import agent_package as P
from scripts.webgpu_train.mix_data import combine
from test_agent_package import package, record  # noqa: F401


def sources(tmp_path, m, change=None):
    rows = []
    for split in ("train", "valid", "heldout"):
        for family in ("language.replay", "actor.delegate.depth1", "actor.delegate.depth2"):
            key = split + family
            r = record(m, split, key, key)
            r["family"] = family
            rows.append({"record": r})
    if change:
        change(rows)
    path = tmp_path / "records.json"
    path.write_text(json.dumps(rows))
    conformance = tmp_path / "native.json"
    conformance.write_text(json.dumps(dict(package_id=m["package_id"], passed=True,
                                         cases=[dict(passed=True) for _ in range(8)])))
    return ([dict(path=str(path), sha256=P.J.file_sha(path))], conformance, P.J.file_sha(conformance))


def test_mix_separates_heldout_and_does_not_upgrade_language_evidence(package, tmp_path):
    _, m = package
    curriculum, heldout, rows = combine(m, *sources(tmp_path, m))
    assert len(curriculum["examples"]) == 6 and len(heldout) == 3 and len(rows) == 9
    assert all(x["record"]["split"] != "heldout" for x in curriculum["examples"])
    assert all(x["receipt"]["evidence_class"] == "fixture" and
               "language replay" in x["receipt"]["scope"] for x in curriculum["examples"])


@pytest.mark.parametrize("change,match", [
    (lambda rows: rows[-1]["record"]["loss_mask"].__setitem__(2, 1), "loss mask"),
    (lambda rows: rows[-1]["record"]["token_ids"].__setitem__(0, 999), "tokens"),
    (lambda rows: rows[-1]["record"].__setitem__("package_id", "0" * 64), "binding"),
    (lambda rows: rows[-1]["record"].__setitem__("run_id", rows[0]["record"]["run_id"]), "crosses"),
    (lambda rows: rows.pop(), "coverage"),
])
def test_mix_rejects_invalid_heldout_and_split_leakage(package, tmp_path, change, match):
    _, m = package
    with pytest.raises(ValueError, match=match):
        combine(m, *sources(tmp_path, m, change))


def test_mix_requires_operator_source_pin(package, tmp_path):
    _, m = package
    entries, native, pin = sources(tmp_path, m)
    entries[0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="source pin"):
        combine(m, entries, native, pin)
