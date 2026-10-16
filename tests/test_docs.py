"""Executable documentation: every ```tern block in docs/LANGUAGE.md runs here.

Info string (after ```tern) is a list of tags:
    (none)      a program: must run without error in the interpreter AND compiled
    interp      run only in the interpreter        compiled   run only compiled
    error       must fail; a `# error: <text>` line gives a substring of the message
                (TernError text from the interpreter / compiler, or the compiled program's stderr)

In program blocks every `# expect: <line>` comment (anywhere on a line, in order) is one
expected output line; with none, only "runs without error" is checked. Blocks tagged ```text,
```sh etc. are not run.
"""

import re
import subprocess
from pathlib import Path

import pytest

from tern import target
from tern.interp import Interpreter
from tern.runtime import TernError

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "LANGUAGE.md"
HAS_COMPILER = target.RUNS_COMPILED

EXPECT = re.compile(r"#\s*expect:\s?(.*?)\s*$")
ERROR = re.compile(r"#\s*error:\s?(.*?)\s*$")


def blocks(path=DOC):
    """(line number, tags, source) for each ```tern block."""
    out, lines, i = [], path.read_text().splitlines(), 0
    while i < len(lines):
        m = re.match(r"^```tern\b(.*)$", lines[i])
        if m:
            start, body = i + 1, []
            i += 1
            while not lines[i].startswith("```"):
                body.append(lines[i])
                i += 1
            out.append((start, set(m.group(1).split()), "\n".join(body) + "\n"))
        i += 1
    return out


def expected(src):
    return [m.group(1) for line in src.splitlines() if (m := EXPECT.search(line))]


def error_text(src):
    found = [m.group(1) for line in src.splitlines() if (m := ERROR.search(line))]
    assert found, "an error block needs a '# error: <message>' line"
    return found[0]


def interpret(src):
    out = []
    Interpreter(out=out.append).run(src)
    return "\n".join(out).splitlines()


def compiled(src, tmp_path):
    """(stdout lines, returncode, stderr); raises TernError for compile errors."""
    from tern.compiler import build
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    return r.stdout.splitlines(), r.returncode, r.stderr


BLOCKS = blocks()
IDS = [f"L{line}" for line, _, _ in BLOCKS]


def test_doc_has_blocks():
    assert len(BLOCKS) >= 20
    assert any("error" in tags for _, tags, _ in BLOCKS)
    for line, tags, _ in BLOCKS:
        assert tags <= {"interp", "compiled", "error"}, f"line {line}: unknown tags {tags}"


@pytest.mark.parametrize("line,tags,src", BLOCKS, ids=IDS)
def test_doc_interpreter(line, tags, src):
    if "compiled" in tags:
        pytest.skip("compiled-only block")
    if "error" in tags:
        with pytest.raises(TernError) as e:
            interpret(src)
        assert error_text(src) in str(e.value)
        return
    out = interpret(src)
    if expected(src):
        assert out == expected(src)


@pytest.mark.skipif(not HAS_COMPILER, reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)")
@pytest.mark.parametrize("line,tags,src", BLOCKS, ids=IDS)
def test_doc_compiled(line, tags, src, tmp_path):
    if "interp" in tags:
        pytest.skip("interpreter-only block")
    if not target.METAL and re.search(r"\blaunch\(", src):
        pytest.skip("gpu kernel launches need Metal")
    if "error" in tags:
        try:
            _, code, err = compiled(src, tmp_path)
        except TernError as e:
            assert error_text(src) in str(e)
            return
        assert code != 0, "expected the compiled program to fail"
        assert error_text(src) in err
        return
    out, code, err = compiled(src, tmp_path)
    assert code == 0, err
    if expected(src):
        assert out == expected(src)


def test_llms_txt_links():
    text = (ROOT / "llms.txt").read_text()
    assert text.startswith("# ")
    for link in re.findall(r"\]\(([^)]+)\)", text):
        if not link.startswith("http"):
            assert (ROOT / link).exists(), link
