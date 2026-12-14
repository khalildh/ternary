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


def test_alias_shift_in_unchanged_file(models, tmp_path):
    from scripts.research.field_cpu.alias_shifts import evaluate as shifts

    report = shifts(models, tmp_path / "table")
    assert report["tracking"] == dict(paused=36, change=12, outlier=12, change_with_noise=12)
    assert report["fixed"] == dict(paused=0, change=0, outlier=12, change_with_noise=0)


def test_tracking_uses_categories_and_blocks_stale_followup(models, tmp_path):
    path = tmp_path / "data"
    path.write_bytes(gzip.compress(b"site,x,y,z\nA,1,2,2\nB,2,1,2\nC,2,2,1\n"))
    live = LiveTable(models, path, track_changes=True)
    revision = live.turn({})["revision"]
    item = dict(revision=revision, phrase="delay", operation="min", category="A",
                expected=1, probe_categories=["A", "B", "C"])
    for _ in range(2):
        live.turn(item)
    assert live.turn('mean delay for "A"')["field"] == "x"
    assert "abstained" in live.turn(dict(item, expected=999))
    assert live.turn("minimum?")["field"] == "x"
    result = live.turn(dict(item, expected=2))
    assert result["candidates"] == ["x", "y", "z"]
    assert "abstained" in live.turn("maximum?")
    assert "abstained" in live.turn("highest delay")
    answers = {"A": 2, "B": 2, "C": 1}
    for _ in range(5):
        if len(result["candidates"]) == 1:
            break
        category = result["next_category"]
        result = live.turn(dict(item, operation=result["next_operation"],
                                category=category, expected=answers[category]))
    assert result["candidates"] == ["z"]
    assert live.turn('minimum delay for "C"')["result"] == "1"


def test_recheck_followup_and_category_memory(models, tmp_path):
    path = tmp_path / "data"
    path.write_bytes(gzip.compress(b"site,x,y\nA,1,2\nB,2,1\n"))
    live = LiveTable(models, path, recheck_after=2)
    item = dict(revision=live.turn({})["revision"], phrase="wait time", category="A",
                expected=1, operation="min", probe_categories=["A"])
    for _ in range(2):
        live.turn(item)
    assert live.turn('total wait time for "A"')["result"] == "1"
    assert live.turn("maximum?")["field"] == "x"
    check = live.turn('and for "B"?')
    assert check["phrase"] == "wait time"
    assert check["next_category"] == "A"
    assert "result" not in check
    assert "abstained" in live.turn("maximum?")
    assert "abstained" in live.turn("total wait time")
    for value in (2, 1, 2):
        answer = live.turn(dict(item, expected=value))
    assert answer["candidates"] == ["y"]
    assert live.turn('total wait time for "B"')["result"] == "1"
    assert live.turn("total x")["field"] == "x"
    assert live.turn("minimum?")["field"] == "x"
    assert live.turn("maximum wait time")["field"] == "y"
    assert "result" not in live.turn("maximum wait time")


def test_recheck_unseparated_fields_stay_ambiguous(models, tmp_path):
    path = tmp_path / "data"
    path.write_bytes(gzip.compress(b"site,x,y\nA,1,2\nB,2,1\n"))
    live = LiveTable(models, path, recheck_after=1)
    item = dict(revision=live.turn({})["revision"], phrase="cost", category="A",
                expected=1, operation="min")
    for _ in range(2):
        live.turn(item)
    assert live.turn("minimum cost")["field"] == "x"
    check = live.turn("minimum cost")
    assert check["candidates"] == ["x", "y"]
    assert "next_operation" not in check
    assert "abstained" in live.turn("total cost")


def test_adaptive_evidence_counts_once_per_completed_check(models, tmp_path):
    path = tmp_path / "data"
    path.write_bytes(gzip.compress(b"site,x,y\nA,1,2\nB,2,1\n"))
    live = LiveTable(models, path, adaptive=True)
    item = dict(revision=live.turn({})["revision"], phrase="cost", category="A",
                expected=1, operation="min", probe_categories=["A"])
    for _ in range(2):
        live.turn(item)
    for _ in range(3):
        assert live.turn("total cost")["field"] == "x"
    assert live.turn("maximum?")["next_category"] == "A"
    live.turn(dict(item, expected=2))
    assert live.dialogue.schedules["cost"]["exposure"].item() == 16
    live.turn(dict(item, expected=2))
    schedule = live.dialogue.schedules["cost"]
    assert schedule["changes"].item() == 2
    assert schedule["exposure"].item() == 19
    for _ in range(2):
        assert live.turn("total cost")["field"] == "y"
    assert "abstained" in live.turn("total cost")
