"""examples/wire/decompile.tern: ternary ReGLU nets read back into tern source (docs/wire_decompile.md).
The tern tests check the emitted source of nets compiled by wire.tern; here every emitted program
of tier a is run (interpreted) against its net on the whole domain (or a sample of a large one)."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WIRE = ROOT / "examples" / "wire"


def run_tern(*argv, timeout=900):
    r = subprocess.run([sys.executable, "-m", "tern", *map(str, argv)],
                       capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_decompile_tern_tests():
    r = subprocess.run([sys.executable, "-m", "tern.test", str(WIRE / "test_decompile.tern")],
                       capture_output=True, text=True, timeout=900, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert " 0 failed" in r.stdout


def test_round_trip_compiled_nets_is_exact(tmp_path):
    out = run_tern(WIRE / "decompile_eval.tern", tmp_path, "a")
    rows = [line for line in out.splitlines() if line.startswith("| ") and not line.startswith("| net")]
    names = {"select", "compare", "kleene", "max8", "lookup", "gcd", "poly", "affine", "clamp_pick", "max3"}
    assert {row.split("|")[1].strip() for row in rows} == names
    for name in sorted(names):
        check = run_tern(tmp_path / f"check_{name}.tern", timeout=300)
        m = re.search(r"fidelity (\d+)/(\d+)", check)
        assert m and m.group(1) == m.group(2) and int(m.group(2)) > 0, (name, check)
    assert (tmp_path / "select_dec.tern").read_text() == (
        "fn select(a: int) -> int {\n    return match a > 4 { true => 10, _ => 12 }\n}\n")
    for row in rows:   # every unit read as an idiom: no leftover relus, products of relus or tables
        idioms = row.split("|")[-2]
        assert not re.search(r"\b(relu|relu_mul|other|table)\b", idioms), row
