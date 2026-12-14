import gzip
import shutil

import pytest

from scripts.research.field_cpu.live_eval import evaluate
from scripts.research.field_cpu.live_table import LiveTable
from scripts.research.field_cpu.table_transfer import build, load


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    if not all(shutil.which(t) for t in ("gzip", "xz", "bzip2", "grep", "cut")):
        pytest.skip("requires GNU commands")
    path = tmp_path_factory.mktemp("live") / "model"
    build(path)
    return load(path)


def test_real_replacements(models, tmp_path):
    report = evaluate(models, tmp_path / "data")
    assert report["format"] == report["correct"] == report["replanned"] == 12
    assert report["changes"] == report["live_rejected"] == report["followup_cleared"] == 11
    assert report["frozen_accepted"] == report["frozen_stale"] == 11
    assert report["relearned"] == 11


def test_failure_then_same_bytes(models, tmp_path):
    path = tmp_path / "data"
    table = gzip.compress(b"site,x,y\nA,1,2\nB,2,1\n")
    path.write_bytes(table)
    live = LiveTable(models, path)
    original = live.turn({})["revision"]
    teach = dict(phrase="delay", operation="min", category="A", expected=1)
    assert "abstained" in live.turn(teach)
    assert live.turn(dict(revision=original, **teach))["candidates"] == ["x"]
    assert live.turn("total delay")["result"] == "3"
    path.unlink()
    assert "abstained" in live.turn("maximum?")
    path.write_bytes(table)
    result = live.turn(dict(revision=original, **teach))
    assert result["revision"] != original and "abstained" in result
    assert "abstained" in live.turn("total delay")
    for invalid in (b"corrupt", gzip.compress(b"site,x,y\nA,1\n")):
        path.write_bytes(invalid)
        assert "abstained" in live.turn("total x")
        assert live.dialogue is None


def test_same_format_value_change_discards_pending(models, tmp_path):
    path = tmp_path / "data"
    live = LiveTable(models, path)
    path.write_bytes(gzip.compress(b"site,x\nA,1\n"))
    old = live.turn("ceiling of x")
    assert "abstained" in old
    path.write_bytes(gzip.compress(b"site,x\nA,8\n"))
    item = dict(field="x", operation="max", remember=True)
    rejected = live.turn(dict(revision=old["revision"], **item))
    assert rejected["abstained"] == "missing or stale revision"
    assert "abstained" in live.turn(dict(revision=rejected["revision"], **item))
    assert live.turn("highest x")["result"] == "8"
