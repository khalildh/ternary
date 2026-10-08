"""Run the integer-only forward pass three ways and check they agree bit for bit.

Exports the float checkpoint export (data/check/forward/model.npz, written by
phase0.check_forward) as an integer model (tern/intref.py quantize_model) to
data/check/forward_int/, then greedily decodes 20 tokens with

- tern/intref.py (the spec, numpy),
- examples/forward_int.tern in the interpreter (tern/intops.py),
- examples/forward_int.tern compiled to ARM64 (tern/rt_int.c),

and requires identical integer logits at every step. Also reports tokens against the float
model, validation loss of float vs integer logits on --val-windows x 512 validation tokens,
and decode speed. Run from the repository root:

    uv run python -m phase0.check_forward_int [--val-windows 8] [--skip-interp]
"""

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np

from tern import intref
from tern.compiler import build
from tern.interp import Interpreter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SRC = DATA / "check" / "forward" / "model.npz"
OUT = DATA / "check" / "forward_int"
N_NEW = 20  # must match n_new in examples/forward_int.tern
SEQ = 512


def export():
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(SRC)
    np.savez(OUT / "model_int.npz", **intref.quantize_model(z))
    np.save(OUT / "prompt.npy", np.load(DATA / "check" / "forward" / "prompt.npy").astype(np.int64))
    return z


def float_tokens(z, prompt):
    """Greedy float decode (full recompute each step, float64 numpy, same math as MLX)."""
    seq = [int(t) for t in prompt]
    for _ in range(N_NEW):
        seq.append(int(np.argmax(intref.float_forward(z, seq)[-1])))
    return np.array(seq[len(prompt):])


def val_loss(z, M, windows):
    val = np.memmap(DATA / "valid.bin", dtype=np.uint16, mode="r")
    fl, il, agree = [], [], []
    for w in range(windows):
        tok = np.asarray(val[w * SEQ: w * SEQ + SEQ + 1]).astype(np.int64)
        f = intref.float_forward(z, tok[:-1])
        i = intref.forward_seq(M, tok[:-1])
        fl.append(intref.cross_entropy(f, tok[1:]))
        il.append(intref.cross_entropy(i / 2**intref.F_L, tok[1:]))  # float only to measure
        agree.append(np.mean(f.argmax(-1) == i.argmax(-1)))
    return np.mean(fl), np.mean(il), np.mean(agree)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--val-windows", type=int, default=8)
    p.add_argument("--skip-interp", action="store_true")
    args = p.parse_args()
    z = export()
    M = intref.IntModel(dict(np.load(OUT / "model_int.npz")))
    prompt = np.load(OUT / "prompt.npy")
    steps = len(prompt) + N_NEW - 1

    t0 = time.perf_counter()
    ref_tokens, ref_logits = intref.generate(M, prompt, N_NEW)
    ref_s = time.perf_counter() - t0
    ok = True

    def compare(name, secs):
        nonlocal ok
        tokens, logits = np.load(OUT / "tern_tokens.npy"), np.load(OUT / "tern_logits.npy")
        same = np.array_equal(tokens, ref_tokens) and np.array_equal(logits, ref_logits)
        ok &= same
        diff = int(np.abs(logits - ref_logits).max()) if logits.shape == ref_logits.shape else -1
        print(f"{name:12s} logits {'bit-identical to intref' if same else f'DIFFER (max |diff| {diff})'}; "
              f"{steps} steps in {secs:.2f} s = {steps / secs:.1f} tokens/s")

    print(f"{'intref':12s} {steps} steps in {ref_s:.2f} s = {steps / ref_s:.1f} tokens/s")
    src = (ROOT / "examples" / "forward_int.tern").read_text()
    if not args.skip_interp:
        out = []
        t0 = time.perf_counter()
        Interpreter(out=out.append).run(src)
        compare("interpreter", time.perf_counter() - t0)
    exe = ROOT / "build" / "forward_int"
    exe.parent.mkdir(exist_ok=True)
    build(src, exe)
    t0 = time.perf_counter()
    r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe)], capture_output=True, text=True, cwd=ROOT)
    wall = time.perf_counter() - t0
    if r.returncode:
        raise SystemExit(f"compiled program failed: {r.stderr}")
    decode_s = int(r.stdout.split()[1]) / 1e9
    compare("compiled", decode_s)
    print(f"{'':12s} (wall {wall:.2f} s including loading the model)")

    ftok = float_tokens(z, prompt)
    print(f"tokens int:   {ref_tokens.tolist()}")
    print(f"tokens float: {ftok.tolist()}")
    print(f"tokens identical to float: {(ftok == ref_tokens).sum()} / {N_NEW}")
    if args.val_windows:
        fl, il, agree = val_loss(z, M, args.val_windows)
        n = args.val_windows * SEQ
        print(f"validation ({n} tokens): float loss {fl:.4f} (ppl {np.exp(fl):.2f}), integer loss {il:.4f} "
              f"(ppl {np.exp(il):.2f}), gap {il - fl:+.4f} nats; top-1 agreement {agree:.4f}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
