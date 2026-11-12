"""Per-tick STARK proofs of recurrent ReGLU programs (docs/wire_stark.md, "Per-tick proofs of the recurrent ReGLU
toy"). A small recurrent program built with tfs/flat_reglu.py's Builder (products, rounded shifts, int8 / bool casts,
selects: the arithmetic circuits' 2^62 constants included) is exported by tfs/reglu_stark_export.py, run for a few
ticks with PackedNetwork, and each tick is proved by the Rust prover in wire_stark/; the chain verifier accepts the
run and rejects a wrong final state, reordered or missing ticks, another program, a prover claiming a wrong next
state or a wrong wire, flipped proof bytes, and widths that fail the static bound analysis.
Skipped when cargo is missing or the crate does not build. The real 5.9 M-gate program is too slow for the test suite
(minutes per tick); its measured runs are in the doc."""

import json
import shutil
import subprocess
import sys

import pytest

from ternary.paths import ROOT

CRATE = ROOT / "wire_stark"
BIN = CRATE / "target" / "release" / "wire_stark"
# small, fast parameters for the test (the statement includes them)
FAST = ["--seg-log", "10", "--blowup", "4", "--queries", "16"]


@pytest.fixture(scope="module")
def prover():
    if not shutil.which("cargo"):
        pytest.skip("cargo not installed")
    r = subprocess.run(["cargo", "build", "--release", "--quiet", "--offline"], cwd=CRATE,
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0 or not BIN.exists():
        pytest.skip("wire_stark does not build here: " + r.stderr[-400:])
    return BIN


def run(*args, ok=True):
    r = subprocess.run([str(BIN), *map(str, args)], capture_output=True, text=True, timeout=600,
                       env={"WIRE_STARK_THREADS": "2", "PATH": "/usr/bin:/bin"})
    if ok is not None:
        assert (r.returncode == 0) == ok, r.stdout + r.stderr
    return r.stdout + r.stderr


@pytest.fixture(scope="module")
def toy(prover, tmp_path_factory):
    d = tmp_path_factory.mktemp("reglu_stark")
    r = subprocess.run([sys.executable, "-m", "tfs.reglu_stark_export", "toy", "--ticks", "3", "--out", str(d / "toy")],
                       capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    prog, states, widths, setup = d / "toy.rprog", d / "toy.states", d / "toy.widths", d / "toy.setup"
    cal = json.loads(run("reglu-calibrate", prog, states, "--out", widths, "--seg-log", "10").splitlines()[-1])
    assert cal["fails"] == 0 and cal["g_checks"] > 0
    run("reglu-setup", prog, widths, "--out", setup, *FAST)
    out = run("reglu-prove", prog, widths, setup, states, "--from", 0, "--to", 3, "--dir", d / "p", "--quiet", *FAST)
    ticks = [json.loads(l) for l in out.splitlines() if l.startswith("{")]
    assert [t["satisfied"] for t in ticks] == [True] * 3
    # consecutive ticks share the state commitment
    assert all(a["state_out"] == b["state_in"] for a, b in zip(ticks, ticks[1:]))
    return dict(d=d, prog=prog, states=states, widths=widths, setup=setup,
                proofs=[d / "p" / f"tick_{t:04d}.proof" for t in range(3)])


def verify(t, proofs, initial=0, final=3, ok=True, prog=None, extra=()):
    s = t["states"]
    return run("reglu-verify", prog or t["prog"], t["widths"], t["setup"], *proofs, "--initial", f"{s}:{initial}",
               "--final", f"{s}:{final}", "--quiet", *FAST, *extra, ok=ok)


def test_chain_accepts(toy):
    out = verify(toy, toy["proofs"], extra=["--recompute-setup"])
    assert "ACCEPT" in out and "3 ticks" in out
    assert "ACCEPT" in verify(toy, toy["proofs"][:2], final=2)
    assert "ACCEPT" in verify(toy, toy["proofs"][1:], initial=1)


def test_chain_rejects(toy):
    p = toy["proofs"]
    assert "final state is not the last proved state" in verify(toy, p, final=2, ok=False)
    assert "input state is not the previous state" in verify(toy, [p[0], p[2], p[1]], ok=False)
    assert "input state is not the previous state" in verify(toy, [p[0], p[2]], final=3, ok=False)
    assert "input state is not the previous state" in verify(toy, p, initial=1, ok=False)


def flip_first_sign(src, dst):
    """The program with its first left-form edge negated (still a valid program, another hash)."""
    b = bytearray(src.read_bytes())
    pos = 16                                         # magic, wire count
    for width in (4, 4, 4, 4):                       # fw, ow, lp, li: a u64 length, then u32s
        k = int.from_bytes(b[pos:pos + 8], "little")
        pos += 8 + width * k
    assert int.from_bytes(b[pos:pos + 8], "little") > 0   # lc_sign
    b[pos + 8] ^= 1
    dst.write_bytes(bytes(b))


def test_another_program_rejected(toy):
    other = toy["d"] / "other.rprog"
    flip_first_sign(toy["prog"], other)
    s = toy["states"]
    out = run("reglu-verify", other, toy["widths"], toy["setup"], *toy["proofs"], "--initial", f"{s}:0",
              "--final", f"{s}:3", "--quiet", *FAST, ok=False)
    assert "setup is for another program" in out
    # with a setup made for the other program, the proofs themselves name the original one
    osetup = toy["d"] / "other.setup"
    run("reglu-setup", other, toy["widths"], "--out", osetup, *FAST)
    out = run("reglu-verify", other, toy["widths"], osetup, *toy["proofs"], "--initial", f"{s}:0",
              "--final", f"{s}:3", "--quiet", *FAST, ok=False)
    assert "names another program" in out


@pytest.mark.parametrize("tamper,why", [("state-out", "do not balance"), ("value:300", "out-of-domain")])
def test_cheating_prover_rejected(toy, tamper, why):
    d = toy["d"] / ("t_" + tamper.replace(":", "_"))
    run("reglu-prove", toy["prog"], toy["widths"], toy["setup"], toy["states"], "--from", 0, "--to", 1, "--dir", d,
        "--quiet", "--tamper", tamper, *FAST)
    out = verify(toy, [d / "tick_0000.proof"], final=1, ok=False)
    assert why in out


def test_flipped_proof_bytes_rejected(toy):
    b = toy["proofs"][1].read_bytes()
    for i in range(80, len(b), len(b) // 23):
        bad = toy["d"] / "flip.proof"
        f = bytearray(b)
        f[i] ^= 1 << (i % 8)
        bad.write_bytes(bytes(f))
        assert "REJECT" in verify(toy, [toy["proofs"][0], bad, toy["proofs"][2]], ok=False), i


def test_unsound_widths_refused(toy):
    """Dropping every G check (relu's sign) fails the static bound analysis: the verifier refuses the widths."""
    b = bytearray(toy["widths"].read_bytes())
    n = int.from_bytes(b[8:16], "little")
    b[24 + n:24 + 2 * n] = bytes([255]) * n
    bad = toy["d"] / "bad.widths"
    bad.write_bytes(bytes(b))
    out = run("reglu-verify", toy["prog"], bad, toy["setup"], *toy["proofs"], "--initial", f"{toy['states']}:0",
              "--final", f"{toy['states']}:3", "--quiet", *FAST, ok=False)
    assert "static bound analysis" in out


def test_halt_check(toy):
    """--halt PORT:INDEX requires that state element of the proved final state to be nonzero (the actor runtime's
    `regs:13`); the toy's `flag` is 1 on every tick."""
    assert "halted (flag[0] = 1)" in verify(toy, toy["proofs"], extra=["--halt", "flag:0"])
    assert "outside port" in verify(toy, toy["proofs"], extra=["--halt", "flag:1"], ok=False)
    assert "no state port" in verify(toy, toy["proofs"], extra=["--halt", "nope:0"], ok=False)


def test_resume_skips_proved_ticks(toy):
    out = run("reglu-prove", toy["prog"], toy["widths"], toy["setup"], toy["states"], "--from", 0, "--to", 3,
              "--dir", toy["d"] / "p", "--quiet", "--resume", *FAST)
    assert out.count("already proved, skipped") == 3 and not any(l.startswith("{") for l in out.splitlines())
