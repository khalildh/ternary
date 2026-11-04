"""SHA-256 round-serial through the context (docs/wire_sha256.md, mode b), measured: the NIST vectors and random
messages through the tool net alone (examples/wire/sha_tool_net.tern, tfs/circuit.py's incremental decoder), each
digest against hashlib; forced tokens and decoder time per message.

Python because the runner is. From the repository root:

    nice -n 10 uv run python scripts/research_sha256/tool_run.py [LEN ...]      # default lengths 1 100 300
"""

import hashlib
import json
import sys
import time

import numpy as np

from ternary.paths import BUILD
from tfs import sha_tool as SH

V0 = 70
NIST = [b"", b"abc", b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
        b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"]


def main():
    lens = [int(x) for x in sys.argv[1:]] or [1, 100, 300]
    d = BUILD / "sha256" / "io_chain_net"
    lay = SH.Layout(V0)
    if not (d / "meta.npy").exists():
        print(SH.export(d, lay, V0 + SH.S).strip())
    net = SH.net_of(d, lay, V0 + SH.S)
    print(json.dumps(net.stats()))
    rng = np.random.default_rng(1)
    msgs = [(f"nist{i}", m) for i, m in enumerate(NIST)]
    msgs += [(f"random{n}", bytes(rng.integers(0, 256, n, dtype=np.uint8))) for n in lens]
    bad = 0
    for name, m in msgs:
        t0 = time.time()
        h, k = SH.digest_hex(net, lay, m)
        ok = h == hashlib.sha256(m).hexdigest()
        bad += not ok
        dt = time.time() - t0
        print(json.dumps({"msg": name, "bytes": len(m), "blocks": 1 + (len(m) + 8) // 64, "forced": k, "ok": ok,
                          "seconds": round(dt, 1), "ms_per_token": round(1000 * dt / max(k, 1), 2)}), flush=True)
    print(json.dumps({"messages": len(msgs), "wrong": bad}))


if __name__ == "__main__":
    main()
