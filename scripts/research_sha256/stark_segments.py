"""STARK proofs of one SHA-256 block computed by the wire circuit (docs/wire_sha256.md "The STARK cost").

The block circuit (1.66M trit weights at limb 16) is too large for one wire_stark proof on this machine (~3 KB of
prover memory per padded row: 2^21 rows ~ 15 GB), so `sha256_net.tern seg` cuts it into 17 segments (the schedule,
then 16 x 4 rounds) whose public inputs / outputs are the bits between them. This script proves and verifies each
segment with wire_stark, then checks the links from the *verified* statements only: segment 1 starts from the IV,
each segment's state input is the previous one's output, each round's W input is the message's word (t < 16) or the
schedule segment's output, the last segment's H input is the IV, and its output is the expected chaining value.

Python because it spawns processes (tern has none). Run from the repository root:

    uv run python -m tern.compiler examples/wire/sha256_net.tern -o build/sha256/sha256_net
    build/sha256/sha256_net seg 16 4 build/sha256/seg4 616263
    (cd wire_stark && cargo build --release --offline)
    nice -n 10 python scripts/research_sha256/stark_segments.py build/sha256/seg4 616263
"""

import hashlib
import json
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "wire_stark" / "target" / "release" / "wire_stark"
IV = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]


def bits(words):
    return [(w >> j) & 1 for w in words for j in range(32)]


def words(b):
    return [sum(b[32 * i + j] << j for j in range(32)) for i in range(len(b) // 32)]


def compress_ref(msg):
    """The first block's chaining value (msg fits one block after padding), by hashlib-independent code."""
    m = bytearray(msg) + b"\x80"
    while len(m) % 64 != 56:
        m += b"\0"
    m += (8 * len(msg)).to_bytes(8, "big")
    return [int.from_bytes(m[4 * t:4 * t + 4], "big") for t in range(16)]


def run(cmd, env):
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    return r, time.time() - t


def main():
    d = Path(sys.argv[1])
    msg = bytes.fromhex(sys.argv[2])
    per = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    assert len(msg) <= 55, "one block only"
    w16 = compress_ref(msg)
    env = dict(os.environ, WIRE_STARK_THREADS=os.environ.get("WIRE_STARK_THREADS", "1"))
    nseg = 1 + 64 // per
    stmts, rows = [], []
    for i in range(nseg):
        net, proof = d / f"seg_{i}.wnet", d / f"seg_{i}.proof"
        r, tp = run([str(BIN), "prove", str(net), str(proof)], env)
        assert r.returncode == 0, r.stderr
        m = re.search(r"; (\d+) rows \(n = (\d+)\), (\d+) main columns, B = (\d+), proof (\d+) bytes", r.stdout)
        v, tv = run([str(BIN), "verify", str(net), str(proof)], env)
        acc = re.match(r"ACCEPT: net (\w+) \(\w+\) maps \[(.*?)\] to \[(.*?)\]", v.stdout)
        assert acc, v.stdout + v.stderr
        ins = [int(x) for x in acc.group(2).split(", ")]
        outs = [int(x) for x in acc.group(3).split(", ")]
        stmts.append((ins, outs))
        row = dict(seg=i, rows=int(m.group(1)), n=int(m.group(2)), cols=int(m.group(3)), B=int(m.group(4)),
                   proof_bytes=int(m.group(5)), prove_s=round(tp, 2), verify_s=round(tv, 2), net=acc.group(1))
        rows.append(row)
        print(json.dumps(row), flush=True)
    # the links, from the verified statements
    sched_in, sched_out = stmts[0]
    assert sched_in == bits(w16), "schedule input is not the message block"
    W = w16 + words(sched_out)
    state = bits(IV)
    for i in range(1, nseg):
        ins, outs = stmts[i]
        t0 = (i - 1) * per
        want = state + bits(W[t0:t0 + per]) + (bits(IV) if i == nseg - 1 else [])
        assert ins == want, f"segment {i}: inputs do not link"
        state = outs
    digest = "".join(f"{x:08x}" for x in words(state))
    ok = digest == hashlib.sha256(msg).hexdigest()
    tot = {k: sum(r[k] for r in rows) for k in ("rows", "n", "proof_bytes", "prove_s", "verify_s")}
    print(json.dumps(dict(segments=nseg, links="ok", digest=digest, matches_hashlib=ok, **tot,
                          maxrss_gb=round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6, 2))))
    assert ok


if __name__ == "__main__":
    main()
