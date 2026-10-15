"""wire_stark: STARK proofs of wire-net evaluations (docs/wire_stark.md). A tiny net is exported
by examples/wire/stark_export.tern, proved and verified by the Rust prover in wire_stark/; a wrong
output, a wrong intermediate wire value, a flipped weight and flipped proof bytes are rejected.
Skipped when cargo is missing or the crate does not build."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CRATE = ROOT / "wire_stark"
BIN = CRATE / "target" / "release" / "wire_stark"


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
    r = subprocess.run([str(BIN), *map(str, args)], capture_output=True, text=True, timeout=300,
                       env={"WIRE_STARK_THREADS": "2", "PATH": "/usr/bin:/bin"})
    if ok is not None:
        assert (r.returncode == 0) == ok, r.stdout + r.stderr
    return r.stdout + r.stderr


def export(tmp_path, net, *inputs):
    out = tmp_path / f"{net}.wnet"
    r = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/stark_export.tern"),
                        net, str(out), *map(str, inputs)],
                       capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return out


def flip_weight(src: Path, dst: Path):
    """The same net with the first trit of the last operation's left form negated."""
    lines = src.read_text().splitlines()
    i = max(k for k, l in enumerate(lines) if l.startswith("op "))
    f = lines[i].split()          # op dst L k w t ...
    f[5] = str(-int(f[5]))
    lines[i] = " ".join(f)
    dst.write_text("\n".join(lines) + "\n")


def test_prove_verify_and_tamper(prover, tmp_path):
    net = export(tmp_path, "sel", 7)          # a > 4 ? 10 : 12 at a = 7
    proof = tmp_path / "sel.proof"
    assert "outputs [10]" in run("prove", net, proof)
    assert "ACCEPT" in run("verify", net, proof)

    # a wrong claimed output, or other inputs, for the honest proof
    assert "REJECT" in run("verify", net, proof, "--outputs", "12", ok=False)
    assert "REJECT" in run("verify", net, proof, "--inputs", "3", ok=False)

    # a prover that claims a wrong output, or uses a wrong intermediate wire value
    bad = tmp_path / "bad.proof"
    run("prove", net, bad, "--tamper", "output")
    assert "REJECT" in run("verify", net, bad, ok=False)
    run("prove", net, bad, "--tamper", "value:6")
    assert "REJECT" in run("verify", net, bad, ok=False)

    # a flipped weight: the net hash differs, and even without the hash check the verifier's
    # preprocessed commitment (the trit columns) no longer matches the proof
    flipped = tmp_path / "flipped.wnet"
    flip_weight(net, flipped)
    assert "hash mismatch" in run("verify", flipped, proof, ok=False)
    assert "REJECT" in run("verify", flipped, proof, "--no-hash-check", ok=False)
    # an honest proof for the flipped net does not verify as the original net
    run("prove", flipped, bad, "--recompute")
    assert "ACCEPT" in run("verify", flipped, bad)
    assert "REJECT" in run("verify", net, bad, "--no-hash-check", ok=False)

    # flipped bits anywhere in the proof (every 97th byte here; `flipall` with stride 1 tries all)
    assert ", 0 accepted" in run("flipall", net, proof, 97)


def test_comparison_and_bench(prover, tmp_path):
    net = export(tmp_path, "cmp", 9, 4)       # 9 <=> 4 = 1
    out = run("bench", net)
    assert '"ok": true' in out and '"net": "cmp"' in out
    proof = tmp_path / "cmp.proof"
    run("prove", net, proof)
    assert "maps [9, 4] to [1]" in run("verify", net, proof)
    assert "REJECT" in run("verify", net, proof, "--outputs", "-1", ok=False)
