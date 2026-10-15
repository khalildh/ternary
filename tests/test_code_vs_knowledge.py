"""examples/wire/cvk*.tern: code vs knowledge (docs/code_vs_knowledge.md). The code / data measurement
on hand-built models with a known split (tern tests), every committed decompiled program run against
its trained model on every input (cvk_verify.tern: fidelity must be exact), and the committed
programs reproduced by decompiling the committed models again (cvk_report.tern, a fast subset)."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WIRE = ROOT / "examples" / "wire"


def run(*argv, timeout=900):
    r = subprocess.run([sys.executable, "-m", *argv], capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_cvk_measure_hand_built():
    out = run("tern.test", str(WIRE / "test_cvk.tern"))
    assert "7 passed" in out and "0 failed" in out, out


def test_cvk_programs_match_models():
    out = run("tern", str(WIRE / "cvk_verify.tern"))
    rows = re.findall(r"^(\w+): fidelity (\d+) / (\d+)", out, re.M)
    progs = {p.stem for p in (WIRE / "cvk_progs").glob("*.tern")}
    assert {t for t, _, _ in rows} == progs, out
    for tag, same, n in rows:
        assert same == n, f"{tag}: {out}"


def test_cvk_report_reproduces_programs():
    tags = ["tprog_reverse", "self_rand_v8_n2_e0", "self_neg_v16_n2_e4", "prev_rand_v4_n3_e0"]
    out = run("tern", str(WIRE / "cvk_report.tern"), *tags)
    for tag in tags:
        line = next(l for l in out.splitlines() if l.startswith(f"| {tag} |"))
        assert "differs" not in line and "no " not in line, line
    # the readouts that make the split: a rule is all code, 8 random facts are a table
    assert re.search(r"^\| tprog_reverse \| 1024/1024 \| formula \| \d+ \| \d+ \| \d+ \| 0 \| 0 \|", out, re.M), out
