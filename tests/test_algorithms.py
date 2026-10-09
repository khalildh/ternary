"""examples/algorithms: each program gives the same output interpreted and compiled (on small
inputs), and its own correctness checks pass (brute-force search scores, classifier agreement,
Golay decoding, sortedness; nulldb's queries are replayed in SQLite)."""

import platform
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from tern.compiler import build

ROOT = Path(__file__).resolve().parent.parent
ALGO = ROOT / "examples" / "algorithms"
needs_arm64 = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)

# program -> small arguments (interpreter-sized)
SMALL = {
    "similarity_search": ["240", "64", "2"],
    "wildcard_match": ["150", "60"],
    "golay": ["200"],
    "quicksort3": ["600"],
    "nulldb": [],
}


def interpret(name, argv):
    r = subprocess.run([sys.executable, "-m", "tern", str(ALGO / f"{name}.tern"), *argv],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout


def native(name, argv, tmp_path):
    exe = tmp_path / name
    path = ALGO / f"{name}.tern"
    build(path.read_text(), exe, path)
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(exe), *argv],
                       capture_output=True, text=True, timeout=90)
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.fixture(scope="module", params=sorted(SMALL))
def program(request):
    """(name, interpreted output): each program is interpreted once per module."""
    return request.param, interpret(request.param, SMALL[request.param])


@needs_arm64
def test_compiled_equals_interpreted(program, tmp_path):
    name, out = program
    assert native(name, SMALL[name], tmp_path) == out


def check_similarity(out):
    assert "mismatches 0 " in out
    m = re.search(r"recall@10 vs float: ternary (\d+)/(\d+), int8 (\d+)/\d+, .* re-rank (\d+)/\d+", out)
    total = int(m[2])
    assert int(m[3]) >= total * 9 // 10  # int8 is close to float
    assert int(m[4]) >= int(m[1])  # re-ranking the shortlist never loses recall here


def check_wildcard(out):
    m = re.search(r"naive == tvec == parallel on (\d+)/(\d+) keys", out)
    assert m[1] == m[2]


def check_golay(out):
    assert "syndrome collisions: 0" in out and "error patterns of weight <= 2: 243" in out
    assert "weight distribution: A0=1 A5=132 A6=132 A8=330 A9=110 A11=24" in out
    for k in range(3):
        m = re.search(rf"{k} error\(s\): (\d+)/(\d+) decoded correctly", out)
        assert m[1] == m[2]
    assert re.search(r"3 error\(s\): 0/\d+ decoded correctly", out)  # perfect code: always miscorrects


def check_quicksort(out):
    lines = [l for l in out.splitlines() if "3-way" in l and "sorted" in l]
    assert len(lines) == 5
    for line in lines:
        assert "sorted true true, multiset true" in line
        c3, c2 = map(int, re.findall(r"(\d+) \(", line))
        assert c3 <= c2 * 1.1
    few = lines[0]  # 2 distinct keys: 3-way does a small fraction of the comparisons
    c3, c2 = map(int, re.findall(r"(\d+) \(", few))
    assert c3 * 3 < c2


def sqlite_rows(db, sql):
    def show(v):
        return "NULL" if v is None else str(v)
    rows = db.execute(sql).fetchall()
    return " ; ".join(" | ".join(show(v) for v in row) for row in rows) if rows else "(no rows)"


def check_nulldb(out):
    db = sqlite3.connect(":memory:")
    lines = out.splitlines()
    queries = 0
    for i, line in enumerate(lines):
        if line.startswith("SETUP: "):
            db.execute(line[len("SETUP: "):])
        elif line.startswith("SQL: "):
            got = lines[i + 1]
            assert got.startswith("  -> ")
            assert got[len("  -> "):] == sqlite_rows(db, line[len("SQL: "):]), line
            queries += 1
    assert queries >= 15


CHECKS = {"similarity_search": check_similarity, "wildcard_match": check_wildcard, "golay": check_golay,
          "quicksort3": check_quicksort, "nulldb": check_nulldb}


def test_correctness(program):
    name, out = program
    CHECKS[name](out)
