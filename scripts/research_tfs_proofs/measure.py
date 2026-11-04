"""docs/tfs_proofs.md's measurements (Python: it drives the toy model's Python decoder, tfs/evaluate.py, and spawns the
compiled tfs_proof tool and the Rust wire_stark prover, which tern cannot).

    uv run python scripts/research_tfs_proofs/measure.py toy [STEP] [--n 20]   # toy model sessions
    uv run python scripts/research_tfs_proofs/measure.py scale                 # synthetic sessions up to 16384 positions
    uv run python scripts/research_tfs_proofs/measure.py stark [P...]           # option (a)'s wire part: P positions

toy: sessions of tfs/evaluate.py run_session with the merged, tool-tuned toy model (net beside it, files mounted from
a real image); each transcript is proved and verified, and the same sessions with --no-fs (the model alone) are
verified against the image's root (they must be rejected wherever the model did not produce the forced tokens).
scale: tfs_proof on synthetic sessions of V0 = 32768 with 32 mounted files of up to 510 tokens.
stark: the fs net's ReGLU circuit over P positions, with the 19 heads' outputs as public inputs (not proved), as a
.wnet with its trace, proved by wire_stark: the cost of the wire part of a whole-net proof (option a).
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tern import compiler
from ternary.paths import BUILD, ROOT

SRC = ROOT / "examples" / "tfs_proof.tern"


def tool():
    exe = Path(tempfile.mkdtemp()) / "tfs_proof"
    compiler.build(SRC.read_text(), exe, str(SRC))
    return exe


def timed(*cmd):
    t = time.perf_counter()
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=600)
    return r, 1000 * (time.perf_counter() - t)


def prove_verify(exe, img, toks, d):
    t = d / "t.ids"
    t.write_text(" ".join(map(str, toks)) + "\n")
    r, _ = timed(exe, "commit", img)
    root = r.stdout.split()[1]
    cert = d / "c.cert"
    r, pm = timed(exe, "prove", img, t, cert)
    assert r.returncode == 0, r.stdout + r.stderr
    r, vm = timed(exe, "verify", root, t, cert)
    return dict(positions=len(toks), cert_bytes=cert.stat().st_size, prove_ms=pm, verify_ms=vm,
                accept=r.returncode == 0,
                out=next((x for x in r.stdout.splitlines() if x.startswith(("ACCEPT", "REJECT"))), r.stdout[-200:]))


def toy(step, n):
    from tokenizers import Tokenizer

    from tfs import evaluate as EV
    from tfs import sft
    from tfs.model import FSModel
    exe = tool()
    step = Path(step)
    tj = next(p for p in (step / "tokenizer.json", step.parent / "tokenizer.json") if p.exists())
    tok = Tokenizer.from_file(str(tj))

    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    tm = sft.template(tok)
    m = FSModel(step)
    rows = []
    for use_fs in (True, False):
        rng = np.random.default_rng(777)
        for s in range(n):
            with tempfile.TemporaryDirectory() as td:
                st, toks = EV.run_session(m, rng, enc, tm, use_fs, img_dir=td)
                img = next(Path(td).glob("*.tfs"))
                r = prove_verify(exe, img, toks, Path(td))
                r.update(fs=use_fs, reads=st["recall_n"], forced=st["forced"], forced_ok=st["forced_ok"])
                rows.append(r)
                print(json.dumps(r), flush=True)
    for use_fs in (True, False):
        rs = [r for r in rows if r["fs"] == use_fs]
        print(json.dumps(dict(fs=use_fs, sessions=len(rs), accepted=sum(r["accept"] for r in rs),
                              positions=float(np.mean([r["positions"] for r in rs])),
                              cert_bytes=float(np.mean([r["cert_bytes"] for r in rs])),
                              prove_ms=float(np.median([r["prove_ms"] for r in rs])),
                              verify_ms=float(np.median([r["verify_ms"] for r in rs])))))


def scale():
    sys.path.insert(0, str(ROOT / "tests"))
    from test_tfs_proof import mounted_session

    from tfs import disk as DK
    from tfs import ref
    exe = tool()
    v0 = 32768
    lay = ref.Layout(v0)
    vocab = list(range(1, v0))
    for T, nfiles, tlen in ((1000, 4, 100), (4000, 32, 100), (16000, 32, 510)):
        rng = np.random.default_rng(T)
        seen, files = set(), []
        while len(files) < nfiles:
            p = tuple(int(x) for x in rng.choice(vocab, int(rng.integers(1, 4))))
            if p not in seen:
                seen.add(p)
                files.append((p, tuple(int(x) for x in rng.choice(vocab, tlen))))
        calls = 10
        toks = mounted_session(lay, rng, files, calls, vocab)
        while len(toks) < T:               # more calls until the session is T positions long
            calls = 2 * calls
            toks = mounted_session(lay, np.random.default_rng(T), files, calls, vocab)
        toks = toks[:T]                    # may stop inside a forced response: the verifier notes it
        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "img.tfs"
            DK.save(img, v0, files)
            r = prove_verify(exe, img, toks, Path(td))
            r.update(files=nfiles, text_len=tlen)
            print(json.dumps(r), flush=True)


def stark(positions):
    from tfs import net as N
    from tfs import ref
    crate = ROOT / "wire_stark"
    subprocess.run(["cargo", "build", "--release", "--quiet", "--offline"], cwd=crate, check=True, timeout=900)
    binp = crate / "target" / "release" / "wire_stark"
    with tempfile.TemporaryDirectory() as td:
        N.export(td, 256)
        net = N.Net(td)
        lay = net.lay
        toks = ref.session(lay, np.random.default_rng(5), n_calls=40, vocab=range(1, 12))
        vals = net.forward(toks)["vals"]
        head_out = set(int(w) for h in net.heads for w in h.o)
        defined = set(int(w) for w in net.op_w) | set(int(w) for w in net.cw)
        ins = [w for w in range(net.n) if w not in defined]          # features, positions, head outputs
        assert head_out <= set(ins)
        for P in positions:
            n = net.n
            lines = ["wirenet 1", f"name fs_net_{P}pos", f"wires {n * P}"]
            for p in range(P):
                lines += [f"input {p * n + w}" for w in ins]
            for p in range(P):
                lines += [f"const {p * n + int(w)} {int(c)}" for w, c in zip(net.cw, net.cv)]
            for dd in range(1, net.depth + 1):
                w, (lr, lw, lc), (gr, gw, gc), _ = net.by_depth[dd]
                if not len(w):
                    continue
                lines.append(f"layer {dd}")
                for p in range(P):
                    for i, dst in enumerate(w):
                        L = [(int(a), int(c)) for r_, a, c in zip(lr, lw, lc) if r_ == i]
                        G = [(int(a), int(c)) for r_, a, c in zip(gr, gw, gc) if r_ == i]
                        lines.append(f"op {p * n + int(dst)} L {len(L)} " + " ".join(f"{p * n + a} {c}" for a, c in L) +
                                     f" G {len(G)} " + " ".join(f"{p * n + a} {c}" for a, c in G))
            for p in range(P):
                lines += [f"output {p * n + int(w)}" for w in [*net.out_w, net.fire_w]]
            sel = [int(len(toks) - P + p) for p in range(P)]      # the last P positions of the session
            lines.append("trace")
            lines.append(f"inputs {len(ins) * P} " + " ".join(str(int(vals[w, t])) for t in sel for w in ins))
            lines.append(f"values {n * P} " + " ".join(str(int(vals[w, t])) for t in sel for w in range(n)))
            lines.append("end")
            f = Path(td) / f"fs{P}.wnet"
            f.write_text("\n".join(lines) + "\n")
            r = subprocess.run([str(binp), "bench", str(f)], capture_output=True, text=True, timeout=3600,
                               env={"WIRE_STARK_THREADS": "1", "PATH": "/usr/bin:/bin"})
            print(r.stdout.strip() or r.stderr.strip(), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["toy", "scale", "stark"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    if a.what == "toy":
        toy(a.args[0] if a.args else BUILD / "tfs_toy2" / "tuned" / "step_01465", a.n)
    elif a.what == "scale":
        scale()
    else:
        stark([int(x) for x in a.args] or [1, 4, 16])


if __name__ == "__main__":
    main()
