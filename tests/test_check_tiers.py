"""The pre-merge check's tiers (scripts/affected.py): which test files a change can reach, on small made-up
repositories (one rule each) and on this one."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import affected  # noqa: E402


def make(tmp_path, files):
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return affected.Repo(tmp_path)


def chosen(tmp_path, files, changed):
    tier, tests, _ = affected.select(changed, make(tmp_path, files))
    return tier, tests


def test_core_and_nothing_changed_are_full(tmp_path):
    assert affected.select([])[0] == "full"
    for f in ("tern/rt_gc.c", "tern/tc/gen.tern", "tests/conftest.py", "tests/nogpu/mlx/__init__.py", "uv.lock"):
        assert affected.select(["docs/x.md", f])[0] == "full", f


def test_python_imports_transitively(tmp_path):
    files = {"exp/__init__.py": "", "exp/core.py": "X = 1\n", "exp/user.py": "from exp.core import X\n",
             "other/lib.py": "from .. import nothing\nimport exp.user\n",
             "tests/test_a.py": "from other import lib\n", "tests/test_b.py": "import json\n"}
    assert chosen(tmp_path, files, ["exp/core.py"]) == ("targeted", ["tests/test_a.py"])


def test_relative_import_and_module_run(tmp_path):
    files = {"pkg/__init__.py": "", "pkg/a.py": "", "pkg/b.py": "from .a import f\n", "pkg/__main__.py": "from . import b\n",
             "tests/test_run.py": 'import subprocess\nsubprocess.run(["python", "-m", "pkg", "x"])\n'}
    assert chosen(tmp_path, files, ["pkg/a.py"]) == ("targeted", ["tests/test_run.py"])


def test_names_count_in_strings_not_comments(tmp_path):
    files = {"examples/prog.tern": "print(1)\n",
             "tests/test_uses.py": 'PATH = "examples/prog.tern"\n',
             "tests/test_stem.py": 'EXAMPLES = ["prog", "other"]\n',
             "tests/test_comment.py": '"""Like examples/prog.tern."""\n# see prog.tern\nX = 1\n'}
    assert chosen(tmp_path, files, ["examples/prog.tern"]) == ("targeted", ["tests/test_stem.py", "tests/test_uses.py"])


def test_tern_imports(tmp_path):
    files = {"examples/lib.tern": "fn f() { return 1 }\n", "examples/main.tern": "import lib\nprint(f())\n",
             "tests/test_main.py": 'P = "main.tern"\n'}
    assert chosen(tmp_path, files, ["examples/lib.tern"]) == ("targeted", ["tests/test_main.py"])


def test_globbed_directories(tmp_path):
    files = {"exp/data/a.json": "{}", "other/results/r.txt": "",
             "tests/test_all.py": 'from pathlib import Path\nfor p in Path("exp", "data").glob("*.json"): pass\n',
             "tests/test_results.py": 'import os\nos.listdir("results")\n'}  # some results/ directory
    assert chosen(tmp_path, files, ["exp/data/a.json"])[1] == ["tests/test_all.py"]
    assert chosen(tmp_path, files, ["other/results/r.txt"]) == ("none", [])  # not other/'s: "other" isn't named


def test_experiment_directory(tmp_path):
    files = {"wire_stark/src/main.rs": "fn main() {}\n",
             "tests/test_stark.py": 'ROOT = "wire_stark"\n', "tests/test_x.py": "import json\n"}
    assert chosen(tmp_path, files, ["wire_stark/src/main.rs"]) == ("targeted", ["tests/test_stark.py"])
    files["wire_stark/results.txt"] = "1.2 s\n"  # (text no code names: nothing to run)
    assert chosen(tmp_path, files, ["wire_stark/results.txt"]) == ("none", [])
    files["tests/test_reads.py"] = 'T = open("wire_stark/results.txt").read()\n'
    assert chosen(tmp_path, files, ["wire_stark/results.txt"]) == ("targeted", ["tests/test_reads.py"])


def test_shared_names_need_a_path_from_elsewhere(tmp_path):
    files = {"a/__init__.py": "", "a/train.py": "", "b/__init__.py": "", "b/train.py": "",
             "b/run.py": 'SCRIPT = "train.py"\n', "a/run.py": 'SCRIPT = "train.py"\n',
             "tests/test_b.py": "import b.run\n", "tests/test_a.py": "import a.run\n"}
    assert chosen(tmp_path, files, ["a/train.py"]) == ("targeted", ["tests/test_a.py"])
    files["tests/test_load.py"] = 'P = ROOT / "a" / "train.py"\n'  # (the path from its parts)
    assert chosen(tmp_path, files, ["a/train.py"])[1] == ["tests/test_a.py", "tests/test_load.py"]


def test_chains_end_at_tests_and_never_enter_core(tmp_path):
    files = {"exp/__init__.py": "", "exp/m.py": "",
             "tests/test_m.py": "import exp.m\n",
             "tests/test_names.py": 'F = "test_m.py"\n',  # (names a test: not a dependency on what it tests)
             "tern/__init__.py": "", "tern/hints.py": 'HINT = "see m.py"\n',
             "tests/test_lang.py": "import tern.hints\n"}
    assert chosen(tmp_path, files, ["exp/m.py"]) == ("targeted", ["tests/test_m.py"])


def test_changed_test_file_runs_itself(tmp_path):
    files = {"tests/test_new.py": "def test(): pass\n"}
    assert chosen(tmp_path, files, ["tests/test_new.py"]) == ("targeted", ["tests/test_new.py"])


@pytest.fixture(scope="module")
def repo():
    return affected.Repo()


def test_this_repository(repo):
    tier, tests, _ = affected.select(["docs/merging.md"], repo)
    assert set(tests) <= {"tests/test_check_tiers.py"}  # (this file names it)
    tier, tests, _ = affected.select(["docs/LANGUAGE.md"], repo)
    assert tier == "targeted" and "tests/test_docs.py" in tests  # (its examples are tests)
    tier, tests, _ = affected.select(["examples/forward.tern"], repo)
    # (not every test: "forward" is also a word in many sources, so the bound is a share; 150 files was 2026-10's)
    assert tier == "targeted" and "tests/test_tc.py" in tests and len(tests) < 0.8 * len(affected.all_tests())
