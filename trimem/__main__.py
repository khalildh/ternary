"""python -m trimem capacity | context | eval ... | build ... (docs/trimem.md)."""

import sys
import time

import numpy as np


def capacity(argv):
    """Exact recall of random triples vs the number stored: n,p pairs and counts."""
    from trimem.memory import capacity as cap
    specs = argv[0] if argv else "300:10,200:8,150:6"
    counts = [int(c) for c in (argv[1] if len(argv) > 1 else "1000,4000,16000,32000,45000,60000").split(",")]
    for spec in specs.split(","):
        n, p = (int(v) for v in spec.split(":"))
        t0 = time.time()
        for N, rec, cells, nb in cap(n, p, counts):
            print(f"n {n} p {p}  triples {N:6d}  exact recall {rec:.3f}  cells {cells:9d}  ({nb / 2 ** 20:.0f} MiB)",
                  flush=True)
        print(f"  ({time.time() - t0:.0f}s)")


def context(argv):
    """The triadic context memory against the exact dict on book text: agreement by context length."""
    from chat.prompts import Tokenizer

    from trimem.context import ExactContext, TriadicContext, agreement
    tok = Tokenizer("data/mix/tokenizer.json")
    lengths = [int(v) for v in (argv[0] if argv else "1024,4096,16384").split(",")]
    specs = argv[1] if len(argv) > 1 else "300:10:hashed,300:10:split"
    text = open("data/mix/text/gutenberg.valid.txt").read()
    ids = np.array(tok.encode(text[:4 * max(lengths) + 100000]), np.int64)
    for T in lengths:
        w = ids[:T]
        ex = ExactContext().run(w)
        hit = np.mean([q.order > 0 for q in ex])
        acc = np.mean([q.top()[0] == w[i + 1] for i, q in enumerate(ex[:-1])])
        for spec in specs.split(","):
            n, p, key = spec.split(":")
            t0 = time.time()
            tc = TriadicContext(int(n), int(p), key=key)
            tr = tc.run(w)
            same, top = agreement(tr, ex)
            print(f"T {T:6d}  n {n} p {p} {key:6s}  same as exact {same:.4f}  top-1 same {top:.4f}  "
                  f"(memory answers at {hit:.3f} of positions, top-1 right {acc:.3f}; {tc.nbytes() / 2 ** 20:.0f} MiB, "
                  f"{time.time() - t0:.1f}s)", flush=True)


def main():
    cmd, argv = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if cmd == "capacity":
        capacity(argv)
    elif cmd == "context":
        context(argv)
    elif cmd == "eval":
        from trimem.evalctx import main as m
        m(argv)
    elif cmd == "build":
        from trimem.build import main as m
        m(argv)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
