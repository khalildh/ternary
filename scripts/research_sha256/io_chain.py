"""The I/O log's hash chain (docs/tfs_io_ops.md) computed by the SHA-256 tool net (docs/wire_sha256.md "One use").

Each entry of an in-forward I/O log carries result_sha256 = SHA-256(canonical JSON of the result) and sha256 =
SHA-256(prev + canonical JSON of the entry without it). Here both hashes of every entry are computed by the compiled
tool net alone (examples/wire/sha_tool_net.tern, run by tfs/circuit.py's decoder): a transcript `<|sha|> BYTES
<|sha_go|>` per hash, the net forcing the rows and the digest. The host only serializes the entry (canonical JSON,
as tfs/io_ops.py does) and hex-encodes the digest the net forced into the next entry's `prev`. The log is then checked
by tfs/io_ops.verify, which recomputes every hash with hashlib.

Python because the runner and io_ops are. Run from the repository root (exports the net under build/sha256/):

    nice -n 10 uv run python scripts/research_sha256/io_chain.py [N_ENTRIES]
"""

import json
import sys
import time

from ternary.paths import BUILD
from tfs import io_ops as IO
from tfs import sha_tool as SH

V0 = 70


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    d = BUILD / "sha256" / "io_chain_net"
    lay = SH.Layout(V0)
    if not (d / "meta.npy").exists():
        print(SH.export(d, lay, V0 + SH.S).strip())
    net = SH.net_of(d, lay, V0 + SH.S)
    ops = [("DiskRead", "read", {"path": "notes/a.txt", "off": 0}, 1234),
           ("NetPipe", "send", {"host": "example.org", "n": 42}, "0d0a"),
           ("DiskRead", "read", {"path": "notes/b.txt", "off": 17}, 77),
           ("NetPipe", "recv", {"host": "example.org", "at": 3}, "485454502f312e3120323030204f4b")]
    entries, head, tokens, t0 = [], IO.GENESIS, 0, time.time()
    for i in range(n):
        tool, op, args, result = ops[i % len(ops)]
        rs, k1 = SH.digest_hex(net, lay, IO.canon(result).encode())
        e = {"i": i, "pos": 100 + 37 * i, "tool": tool, "op": op, "args": args, "status": "ok", "result": result,
             "result_sha256": rs, "prev": head}
        msg = (head + IO.canon(e)).encode()
        h, k2 = SH.digest_hex(net, lay, msg)
        e["sha256"] = h
        entries.append(e)
        head = h
        tokens += k1 + k2
        print(json.dumps({"entry": i, "message_bytes": len(msg), "blocks": 1 + (len(msg) + 8) // 64,
                          "forced_tokens": k1 + k2, "sha256": h}), flush=True)
    IO.verify(entries)
    print(json.dumps({"entries": n, "verify": "ok", "forced_tokens": tokens, "seconds": round(time.time() - t0, 1),
                      "chain_head": head}))


if __name__ == "__main__":
    main()
