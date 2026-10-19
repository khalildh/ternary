"""examples/wire/tprog_soft.tern: exact decompilation of soft-attention tprog models
(docs/wire_transformer_programs.md, "Soft attention"). Four strategies per soft head (harden, fixed
blend, function of the influencing inputs, exact transcription); a candidate is admissible only if
its program equals the model on every input, and the cheapest admissible one (spec + data bits, ties
in that order) is chosen.

- the tern tests: each strategy on hand-built models with a known best choice, the decision rule,
  the committed chosen programs against their models;
- the hand-built cases' emitted programs, written to a temporary directory and RUN against their
  models: full fidelity exactly for the candidates the selector called admissible;
- every committed candidate program (tprog_progs/soft/) run against its model, with the
  admissibility and choices of the docs' results table;
- the committed programs reproduced by decompiling two committed models again.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WIRE = ROOT / "examples" / "wire"


def run(*argv, timeout=900, env=None):
    r = subprocess.run([sys.executable, "-m", *argv], capture_output=True, text=True, timeout=timeout,
                       cwd=ROOT, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_tprog_soft_tern_tests():
    out = run("tern.test", str(WIRE / "test_tprog_soft.tern"))
    assert "12 passed" in out and "0 failed" in out, out


CHECK = """import tprog as T
{imports}

fn check(name: str, model: str, prog: fn(list[int]) -> list[int]) {{
    let m = T.load_model(model)
    let xs = T.all_inputs("x", m.arch.V, m.arch.N)
    let pred = T.predict(m, T.to_tensor(xs))
    let same = 0
    for b in 0..len(xs) {{
        let out = prog(xs[b])
        for i in 0..len(out) {{
            if out[i] == pred[b][i] {{ same = same + 1 }}
        }}
    }}
    print(format("{{}}: fidelity {{}} / {{}}", name, same, len(xs) * m.arch.N))
}}

{calls}
"""


def test_hand_built_cases_emitted_programs_run_exact(tmp_path):
    out = run("tern", str(WIRE / "tprog_soft_run.tern"), "--cases", str(tmp_path))
    rows = [l.split() for l in out.splitlines() if l.strip()]
    chosen = {r[0]: r[1] for r in rows if r[-1] == "chosen"}
    assert chosen == {"reverse": "harden", "prev": "function", "uniform": "blend", "weighted": "transcribe"}, out
    names = [f"case_{r[0]}_{r[1]}" for r in rows]
    imports = "\n".join(f"import {n} as p{i}" for i, n in enumerate(names))
    calls = "\n".join(f'check("{n}", "{tmp_path}/case_{r[0]}.txt", p{i}.program)'
                      for i, (n, r) in enumerate(zip(names, rows)))
    (tmp_path / "check.tern").write_text(CHECK.format(imports=imports, calls=calls))
    env = dict(os.environ, TERN_PATH=str(WIRE))
    got = run("tern", str(tmp_path / "check.tern"), env=env)
    fid = {t: (int(a), int(b)) for t, a, b in re.findall(r"^(\w+): fidelity (\d+) / (\d+)", got, re.M)}
    assert set(fid) == set(names), got
    for n, r in zip(names, rows):
        same, total = fid[n]
        assert (same == total) == (r[2] == "admissible"), f"{n}: {got}"


# (tag, strategies whose committed program is exact, the chosen strategy): the docs' results table
EXPECTED = {
    "reverse_soft": ({"harden", "blend", "function", "transcribe"}, "harden"),
    "nsum_soft": ({"blend", "function", "transcribe"}, "function"),
    "nsum_soft_s200": ({"blend", "function", "transcribe"}, "function"),
    "nsub_soft": ({"harden", "blend", "function", "transcribe"}, "function"),
    "max_soft": ({"harden", "function", "transcribe"}, "harden"),
    "dup_soft": ({"blend", "function", "transcribe"}, "blend"),
    "mode_soft": ({"function", "transcribe"}, "transcribe"),
}


def test_committed_candidates_match_admissibility():
    out = run("tern", str(WIRE / "tprog_soft_verify.tern"))
    rows = re.findall(r"^(\w+) (\w+): fidelity (\d+) / (\d+)", out, re.M)
    exact = {}
    seen = {}
    for tag, strat, same, n in rows:
        seen.setdefault(tag, set()).add(strat)
        if same == n:
            exact.setdefault(tag, set()).add(strat)
    assert set(seen) == set(EXPECTED), out
    for tag, (want, _) in EXPECTED.items():
        assert exact.get(tag, set()) == want, f"{tag}: {out}"
    for p in (WIRE / "tprog_progs" / "soft").glob("*.tern"):
        assert any(p.stem == f"{t}_{s}" for t, ss in seen.items() for s in ss), p


def test_committed_programs_reproduced():
    out = run("tern", str(WIRE / "tprog_soft_run.tern"), "--check", "reverse_soft", "nsum_soft", "dup_soft")
    lines = out.strip().splitlines()
    assert lines and all(l.endswith(": same") for l in lines), out
    for tag in ["reverse_soft", "nsum_soft", "dup_soft"]:
        assert f"{tag} chosen {EXPECTED[tag][1]}: same" in out, out
