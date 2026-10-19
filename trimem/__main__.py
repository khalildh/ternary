"""python -m trimem capacity | context | recall | eval ... | build ... (docs/trimem.md)."""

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


def recall(argv):
    """The memory alone (no model) on passkey / MQAR at long contexts: exact match of its top-1 at every answer
    token. argv: lengths, n:p specs, seeds."""
    from chat.prompts import Tokenizer

    from trimem.context import TriadicContext
    from trimem.evalctx import mqar, passkey
    tok = Tokenizer("data/mix/tokenizer.json")
    lengths = [int(v) for v in (argv[0] if argv else "4096,16384,32768,65000").split(",")]
    specs = argv[1] if len(argv) > 1 else "300:6"
    seeds = int(argv[2]) if len(argv) > 2 else 3
    filler = np.array(tok.encode(open("data/mix/text/gutenberg.valid.txt").read()), np.int64)
    for T in lengths:
        for spec in specs.split(","):
            n, p = (int(v) for v in spec.split(":"))
            t0 = time.time()
            em = {"passkey": [], "mqar": []}
            for s in range(seeds):
                for task in em:
                    r = np.random.default_rng(1000 * T + s)
                    ids, spans = (passkey(tok, filler, T, float(r.random()), r) if task == "passkey"
                                  else mqar(tok, filler, T, 40, 16, r))
                    pr = TriadicContext(n, p).run(ids)
                    em[task] += [all(pr[t - 1].top()[0] == ids[t] for t in range(a, b)) for a, b in spans]
            print(f"T {T:6d}  n {n} p {p}  memory-alone exact match: passkey {np.mean(em['passkey']):.3f} "
                  f"({len(em['passkey'])}), mqar 40 pairs {np.mean(em['mqar']):.3f} ({len(em['mqar'])})  "
                  f"({time.time() - t0:.0f}s)", flush=True)


def main():
    cmd, argv = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if cmd == "capacity":
        capacity(argv)
    elif cmd == "context":
        context(argv)
    elif cmd == "recall":
        recall(argv)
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
