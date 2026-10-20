"""scripts/check.py's GC-stress sample: which tests the stress pass deselects."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("check_script", ROOT / "scripts" / "check.py")
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


def record(tmp_path, kinds):
    d = tmp_path / "record"
    d.mkdir()
    (d / "gw0.json").write_text(json.dumps(kinds))
    return d


KINDS = {**{f"tests/test_a.py::t{i}": "compiled" for i in range(100)},
         **{f"tests/test_b.py::t{i}": "compiled" for i in range(10)},
         "tests/test_c.py::py": "python", "tests/test_c.py::pinned": "pinned"}


def test_full_pass_skips_only_uncompiled(tmp_path):
    skip = tmp_path / "skip.txt"
    counts = check.stress_skip_list(record(tmp_path, KINDS), skip)
    assert set(skip.read_text().split()) == {"tests/test_c.py::py", "tests/test_c.py::pinned"}
    assert counts == {"compiled": 110, "pinned": 1, "python": 1, "sampled": 110}


def test_sample_keeps_a_share_plus_changed_files(tmp_path):
    skip = tmp_path / "skip.txt"
    counts = check.stress_skip_list(record(tmp_path, KINDS), skip, 0.05, 7, {"tests/test_b.py"})
    skipped = set(skip.read_text().split())
    kept = set(KINDS) - skipped
    assert all(f"tests/test_b.py::t{i}" in kept for i in range(10))           # changed file: all of it
    assert sum(n.startswith("tests/test_a.py") for n in kept) == 5            # 5% of the other 100
    assert {"tests/test_c.py::py", "tests/test_c.py::pinned"} <= skipped
    assert counts["sampled"] == 15


def test_sample_is_repeatable_by_seed(tmp_path):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    rec = record(tmp_path, KINDS)
    check.stress_skip_list(rec, a, 0.1, 3)
    check.stress_skip_list(rec, b, 0.1, 3)
    check.stress_skip_list(rec, c, 0.1, 4)
    assert a.read_text() == b.read_text() != c.read_text()


def test_stress_durations_compare_only_like_with_like(capsys):
    full = {"commit": "a", "tests": {"stress": {"duration_s": 1000.0, "passed": 1400}}}
    sample = {"commit": "b", "tests": {"stress": {"duration_s": 50.0, "passed": 70, "fraction": 0.05}}}
    assert not any("stress" in r for r in check.compare(full, [sample]))     # no older full pass: nothing to compare
    assert any("stress pytest seconds" in r for r in check.compare(
        {"tests": {"stress": {"duration_s": 80.0, "passed": 70, "fraction": 0.05}}}, [full, sample]))
