"""examples/triadic_unlearn.tern: erasing plainly written triples gives exactly the memory retrained without
them (bit for bit, and a relearning attack recovers no more than from the retrained memory); approximate
unlearning of delta-written triples hides them from recall, but the same attack recovers them all."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROG = ROOT / "examples" / "triadic_unlearn.tern"


def rows():
    r = subprocess.run([sys.executable, "-m", "tern", str(PROG), "60", "4", "800", "100"], capture_output=True,
                       text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    out, section = {}, None
    for line in r.stdout.splitlines():
        if line.startswith(("plain", "delta")):
            section = line.split()[0]
        elif line.startswith("  "):
            name = line[2:22].strip()
            nums = dict((k, int(v)) for k, v in re.findall(r"(forget|retain|attack|control) (\d+)/", line))
            out[(section, name)] = (nums, "EQUAL" in line)
    return out


def test_exact_and_approximate_unlearning():
    out = rows()
    erase, equal = out[("plain", "unlearned: erase")]
    retrained, _ = out[("plain", "retrained, retain")]
    assert equal and erase == retrained
    assert erase["forget"] == 0 and erase["attack"] <= 5
    retrained_attack = out[("delta", "retrained, retain")][0]["attack"]
    assert retrained_attack <= 5
    for name in ("unlearned: erase", "unlearned: to-zero"):
        nums, equal = out[("delta", name)]
        assert not equal and nums["forget"] == 0 and nums["retain"] == 700
        # the attack recovers most forgotten triples, against almost none from the retrained memory
        assert nums["attack"] >= 50 and nums["attack"] >= 10 * max(retrained_attack, 1), name
        assert nums["control"] <= 5, name
