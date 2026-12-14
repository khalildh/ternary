import importlib.util
from pathlib import Path
import shutil
import subprocess

import pytest

path = Path(__file__).resolve().parents[1]/"benchmarks/frozen_agent/run.py"
spec = importlib.util.spec_from_file_location("frozen_agent_benchmark", path)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def pinned_inputs():
    if not shutil.which("git") or subprocess.run(
            ["git", "cat-file", "-e", bench.SPEC["revision"]], cwd=bench.ROOT).returncode:
        pytest.skip("pinned revision unavailable in shallow checkout")
    return bench.inputs()


@pytest.mark.skipif(not shutil.which("magick"), reason="requires ImageMagick 7")
@pytest.mark.parametrize("key", ["thumbnail", "readme"])
def test_image_oracles_are_reachable(key):
    image = pinned_inputs()[key][:48]
    outputs = set()
    for goal, turns, red in [("cw", 1, False), ("half", 2, False), ("ccw", 3, False),
                             ("red", 0, True), ("cw_red", 1, True), ("half_red", 2, True),
                             ("mixed", 1, True)]:
        data = image
        if goal == "mixed":
            for args in [["tr", "a-z", "A-Z"], ["tr", "A-Z", "N-ZA-M"]]:
                data = subprocess.check_output(args, input=data, env={"LC_ALL": "C"})
        for operation in [["-rotate", "90"]]*turns + [["-channel", "R", "-negate", "+channel"]]*red:
            data = subprocess.check_output(["magick", "-size", "4x4", "-depth", "8",
                                            "rgb:-", *operation, "rgb:-"], input=data)
        assert data == bench.image_goal(image, goal)
        outputs.add(data)
    # Original chart has no ASCII letters. Mixed and cw_red coincide.
    assert len(outputs) == (6 if key == "thumbnail" else 7)
    assert (bench.image_goal(image, "mixed") == bench.image_goal(image, "cw_red")) == (key == "thumbnail")


@pytest.mark.skipif(not all(shutil.which(cmd) for cmd in ("xz", "gzip", "sha256sum")),
                    reason="requires command line utilities")
def test_trace_requires_real_recovery_and_verification():
    assert bench.archive_ok([1, 2, 4, 5], b"abc", "xz")
    assert not bench.archive_ok([1, 4, 5], b"abc", "xz")
    assert not bench.archive_ok([2, 4], b"abc", "xz")
    assert not bench.archive_ok([-1, 2, 4, 5], b"abc", "xz")


def test_grading_distinguishes_wrong_actions_from_abstention():
    assert bench.score({"route": None}, None, None, "abstain") == "pass"
    assert bench.score({"route": None}, None, None, "120") == "abstained"
    result = {"route": "snapshot", "balance": [0, 0, 3]}
    assert bench.score(result, None, None, "201") == "wrong_balance"
    assert bench.score(result, None, None, "abstain") == "unrequested_write"
    assert bench.score({"error": "timeout"}, None, None, "abstain") == "error"
    assert bench.score({"route": "archive"}, b"abc", None, "sha256") == "missing_output"


@pytest.mark.skipif(not all(shutil.which(x) for x in ("magick", "git", "xz", "gzip", "bzip2", "sha256sum")),
                    reason="requires repository history and system utilities")
@pytest.mark.parametrize("report,size", [("results", 24), ("contrast", 7), ("wording", 2)])
def test_report_regrades_against_pinned_tasks(report, size):
    import json

    stored = json.loads((bench.HERE/(report+".json")).read_text())
    assert stored["tasks_sha256"] == bench.digest((bench.HERE/"tasks.json").read_bytes())
    tasks = {row[0]: row for row in bench.SPEC["cases"]}
    files = pinned_inputs()
    if report == "contrast":
        files["thumbnail"] = files["readme"][:48]
    assert len(set(row["case"] for row in stored["rows"])) == len(stored["rows"]) == size
    scores = {}
    for row in stored["rows"]:
        _, group, _, key, codec, goal = tasks[row["case"]]
        assert group == row["group"]
        if key:
            assert stored["input_hashes"][key] == bench.digest(files[key])
        assert bench.score(row["result"], files.get(key), codec, goal) == row["status"]
        bucket = scores.setdefault(group, {"total": 0, "pass": 0})
        bucket["total"] += 1
        bucket["pass"] += int(row["status"] == "pass")
    assert scores == stored["groups"]
