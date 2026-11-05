"""SHA-256 as exact wire circuits (docs/wire_sha256.md).

(a) The block circuit (examples/wire/sha256_wire.tern, CLI sha256_net.tern): the NIST vectors and random messages
against hashlib and tern/std/sha256.tern, compiled; reduced-round circuits against the plain-tern reference in the
interpreter, through both runners (sparse layers and w_ref), and the interpreter's export byte-identical to the
compiled program's; one segment proved and verified by wire_stark (skipped without cargo).
(b) The round-serial tool (examples/wire/sha_tool_net.tern, spec tfs/sha_tool.py): the spec followed against hashlib,
and the net against the spec at every position (forced token or exact silence, every read exact), malformed calls,
transcripts that do not follow the forced bytes.
"""

import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from ternary.paths import ROOT
from tfs import sha_tool as SH

NET = ROOT / "examples/wire/sha256_net.tern"
TOOL = ROOT / "examples/wire/sha_tool_net.tern"
NIST = [b"", b"abc", b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
        b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"]
V0 = 70


def tern(*args, compiled=False, timeout=3600):
    with tempfile.TemporaryDirectory() as tmp:          # the executable goes there, not next to the source
        exe = str(Path(tmp) / "prog")
        cmd = [sys.executable, "-m", "tern.compiler", str(args[0]), "-o", exe, "--run", "--", *map(str, args[1:])] \
            if compiled else [sys.executable, "-m", "tern", *map(str, args)]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=timeout)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


# ---- (a) the block circuit ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("limb", [16, 32])
def test_vectors(limb):
    out = tern(NET, "vectors", limb, compiled=True)
    assert "vectors: 0 wrong" in out, out
    assert out.count(" true (") == 4


def test_fuzz_against_hashlib(tmp_path):
    f = tmp_path / "fuzz.txt"
    out = tern(NET, "fuzz", 16, 40, 3, f, compiled=True)
    assert "0 wrong" in out, out
    n = 0
    for line in f.read_text().splitlines():
        t, c, m = line.split()
        want = hashlib.sha256(b"" if m == "-" else bytes.fromhex(m)).hexdigest()
        assert t == want and c == want, m
        n += 1
    assert n == 40


@pytest.mark.parametrize("limb,rounds", [(16, 4), (32, 6), (16, 17)])
def test_reduced_rounds_interpreter(limb, rounds):
    out = tern(NET, "reduced", limb, rounds, 3, 5)
    assert f"reduced {rounds} rounds: 3 blocks, 0 wrong" in out, out


def test_export_identical(tmp_path):
    """The circuit and one run (wire_stark's .wnet: every weight, every wire value), interpreter vs compiled."""
    a, b = tmp_path / "i.wnet", tmp_path / "c.wnet"
    tern(NET, "stark", 16, 17, a, "616263")
    tern(NET, "stark", 16, 17, b, "616263", compiled=True)
    assert a.read_bytes() == b.read_bytes()


def test_stark_one_segment(tmp_path):
    if not shutil.which("cargo"):
        pytest.skip("cargo not installed")
    crate = ROOT / "wire_stark"
    r = subprocess.run(["cargo", "build", "--release", "--quiet", "--offline"], cwd=crate, capture_output=True,
                       text=True, timeout=900)
    binp = crate / "target" / "release" / "wire_stark"
    if r.returncode != 0 or not binp.exists():
        pytest.skip("wire_stark does not build here")
    net, proof = tmp_path / "s.wnet", tmp_path / "s.proof"
    tern(NET, "stark", 16, 4, net, "616263", compiled=True)
    env = {"WIRE_STARK_THREADS": "2", "PATH": "/usr/bin:/bin"}
    p = subprocess.run([str(binp), "prove", net, proof], capture_output=True, text=True, env=env, timeout=600)
    assert p.returncode == 0, p.stderr
    v = subprocess.run([str(binp), "verify", net, proof], capture_output=True, text=True, env=env, timeout=600)
    assert v.stdout.startswith("ACCEPT"), v.stdout + v.stderr
    outs = v.stdout.split(" to [")[1].split("]")[0]
    bad = ("0" if outs[0] == "1" else "1") + outs[1:]
    w = subprocess.run([str(binp), "verify", net, proof, "--outputs", bad.replace(" ", "")], capture_output=True,
                       text=True, env=env, timeout=600)
    assert "REJECT" in w.stdout + w.stderr


# ---- (b) the round-serial tool -----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tool(tmp_path_factory):
    d = tmp_path_factory.mktemp("sha_tool_net")
    lay = SH.Layout(V0)
    out = SH.export(d, lay, V0 + SH.S)
    assert "40 attention heads" in out, out
    return SH.net_of(d, lay, V0 + SH.S), lay


def check(net, lay, toks):
    want = SH.forced(lay, toks)
    f = net.forward(toks)
    fired = 0
    for p, w in enumerate(want):
        code, fire = f["code"][p], int(f["fire"][p])
        if w is None:
            assert fire == 0 and not code.any(), f"position {p}: the net is not silent"
            assert f["notfire"][p] == net.nb
        else:
            assert fire == 1 and np.all(np.abs(code) == 1), f"position {p}: no forced token"
            assert net.decode_code(code) == w, f"position {p}: {net.decode_code(code)} != {w}"
            fired += 1
    for h in net.heads:
        assert f["exact"][h.name].all(), f"head {h.name}: an inexact read"
    return fired


def test_spec_against_hashlib():
    lay = SH.Layout(V0)
    rng = np.random.default_rng(5)
    msgs = NIST + [bytes(rng.integers(0, 256, n, dtype=np.uint8)) for n in (1, 55, 56, 63, 64, 119, 120, 200, 333)]
    for m in msgs:
        toks, out = SH.run(lay, [0, 3, *lay.call(m)])
        assert len(out) == SH.response_len(len(m))
        assert SH.digest_of(lay, out) == hashlib.sha256(m).hexdigest(), len(m)


@pytest.mark.parametrize("i", range(len(NIST)))
def test_net_nist(tool, i):
    net, lay = tool
    toks, out = SH.run(lay, [0, 7, *lay.call(NIST[i])])
    assert SH.digest_of(lay, out) == hashlib.sha256(NIST[i]).hexdigest()
    assert check(net, lay, toks + [9]) == len(out)


def test_net_random_and_malformed(tool):
    net, lay = tool
    rng = np.random.default_rng(9)
    toks = [0, 4]
    m = bytes(rng.integers(0, 256, 40, dtype=np.uint8))
    t, out = SH.run(lay, toks + lay.call(m))      # (position 0 is the BOS: a call there is never read)
    assert SH.digest_of(lay, out) == hashlib.sha256(m).hexdigest()
    toks = t + [5, 6]
    # malformed: a non-byte inside, a go without a call, an empty message is fine
    for bad in ([lay.CALL, lay.lo + 1, 12, lay.lo + 2, lay.GO], [lay.GO], [lay.CALL, lay.CALL, lay.GO]):
        t, out = SH.run(lay, toks + bad)
        if bad != [lay.CALL, lay.CALL, lay.GO]:
            assert out == [lay.ERR]
        toks = t + [3]
    check(net, lay, toks)


def test_net_unfollowed(tool):
    """A transcript whose rows have a byte overwritten: the net still forces what the spec reads there."""
    net, lay = tool
    toks, out = SH.run(lay, [0, *lay.call(b"xyz")])
    k = 1 + 5 + 12 * 30 + 6
    toks[k] = lay.lo + (lay.byte(toks[k]) ^ 0x5a)
    check(net, lay, toks)
