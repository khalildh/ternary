"""Batched integer forward pass for training on the trained 91M model: three implementations,
bit for bit, plus decode consistency, loss and speed.

Uses the integer model of phase0.check_forward_int (data/check/forward_int/model_int.npz,
exported first if missing) and B x (T + 1) tokens from data/valid.bin, then

- tern/intref_train.py forward (the spec, numpy) with the activation tape and loss,
- examples/train_forward_int_tensor.tern (the forward written with tensors, examples/int_tensor.tern) in
  the interpreter (tern/tensor.py),
- the same program compiled to ARM64 (tern/rt_tensor.c, multi-core; TERN_DEVICE=gpu / auto: the tgpu_*
  GPU entry points),

and requires identical tapes (every stored tensor, logits, loss, dlogits). Checks that the
batched logits equal the token-by-token decode logits (intref.Decoder) for every position of
one sequence, reports the integer loss vs float cross-entropy of the integer logits and of the
float model, then times the compiled forward for several batch shapes. From the repo root:

    uv run python -m phase0.check_train_forward_int [--B 2 --T 48] [--skip-interp] [--no-bench]
"""

import argparse
import resource
import subprocess
import time
from pathlib import Path

import numpy as np

from tern import intref, intref_train
from tern.intops_train import load_ragged
from tern.compiler import build
from tern.interp import Interpreter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODEL = DATA / "check" / "forward_int" / "model_int.npz"
OUT = DATA / "check" / "train_forward_int"
BENCH = [(1, 128), (1, 256), (1, 512), (2, 256), (2, 512), (4, 128), (4, 256), (4, 512)]


def batch(B, T, offset=0):
    val = np.memmap(DATA / "valid.bin", dtype=np.uint16, mode="r")
    w = np.stack([np.asarray(val[offset + b * (T + 1): offset + (b + 1) * (T + 1)]) for b in range(B)]).astype(np.int64)
    return w[:, :-1], w[:, 1:]


def write_inputs(tokens, targets, save_tape):
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "tokens.npy", tokens.reshape(-1))
    np.save(OUT / "targets.npy", targets.reshape(-1))
    np.save(OUT / "cfg.npy", np.array([tokens.shape[1], int(save_tape)], dtype=np.int64))


def parse(out):
    return {k: int(v) for k, v in (line.split() for line in out.strip().splitlines() if line.split()[0].endswith(("_ns", "_q16")))}


def prog_args():
    return [str(MODEL), *(str(OUT / f) for f in ("tokens.npy", "targets.npy", "cfg.npy", "tern_tape.npy"))]


def run_compiled(exe):
    """Parsed output, plus cpu_s: user + system CPU seconds of the whole run (all threads)."""
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    r = subprocess.run(["perl", "-e", "alarm 300; exec @ARGV", str(exe), *prog_args()], capture_output=True, text=True,
                       cwd=ROOT)
    ru1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    if r.returncode:
        raise SystemExit(f"compiled program failed: {r.stderr}")
    out = parse(r.stdout)
    out["cpu_s"] = ru1.ru_utime - ru0.ru_utime + ru1.ru_stime - ru0.ru_stime
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--B", type=int, default=2)
    p.add_argument("--T", type=int, default=48)
    p.add_argument("--skip-interp", action="store_true")
    p.add_argument("--no-bench", action="store_true")
    args = p.parse_args()
    if not MODEL.exists():
        from phase0 import check_forward_int
        check_forward_int.export()
    M = intref.IntModel(dict(np.load(MODEL)))
    tokens, targets = batch(args.B, args.T)
    N = tokens.size
    ok = True

    t0 = time.perf_counter()
    tape = intref_train.forward(M, tokens, targets)
    ref_s = time.perf_counter() - t0
    ref = tape.flat(stored_only=True)
    print(f"{'intref_train':12s} B={args.B} T={args.T}: {N} tokens in {ref_s:.2f} s = {N / ref_s:.0f} tokens/s")

    # decode consistency: every position of sequence 0, token by token with the KV cache
    dec = intref.Decoder(M)
    steps = np.stack([dec.step(int(t)) for t in tokens[0]])
    same = np.array_equal(steps, tape.final["logits"][0])
    ok &= same
    print(f"decode path: logits of all {args.T} positions of sequence 0 {'identical' if same else 'DIFFER'} "
          f"to the batched forward")
    # the recomputable fields really are recomputable
    rec = all(np.array_equal(v, tape.layers[i][k]) for i in range(M.n_layers)
              for k, v in intref_train.recompute(M, i, tape.layers[i]).items())
    ok &= rec
    print(f"recomputable tape fields {'match' if rec else 'DIFFER'}")

    lg = tape.final["logits"].reshape(N, -1)
    il = intref_train.loss_mean(tape.final["loss"]) / 2**intref_train.F_LOSS
    fl = intref.cross_entropy(lg / 2**intref.F_L, targets.reshape(-1))  # float, for measurement only
    msg = f"loss: integer {il:.5f}, float CE of the integer logits {fl:.5f} (diff {il - fl:+.2e})"
    if (DATA / "check" / "forward" / "model.npz").exists():
        z = np.load(DATA / "check" / "forward" / "model.npz")
        ff = np.mean([intref.cross_entropy(intref.float_forward(z, tokens[b]), targets[b]) for b in range(args.B)])
        msg += f", float model {ff:.5f}"
    print(msg)

    def compare(name):
        nonlocal ok
        got = load_ragged(OUT / "tern_tape.npy")
        bad = [i for i, (a, b) in enumerate(zip(got, ref)) if not np.array_equal(a, b)]
        same = len(got) == len(ref) and not bad
        ok &= same
        print(f"{name:12s} tape ({len(ref)} tensors) {'bit-identical to intref_train' if same else f'DIFFERS at {bad[:5]}'}")

    src = ROOT / "examples" / "train_forward_int_tensor.tern"
    write_inputs(tokens, targets, True)
    if not args.skip_interp:
        t0 = time.perf_counter()
        Interpreter(out=lambda s: None, argv=prog_args()).run_file(str(src))
        print(f"{'interpreter':12s} {N} tokens in {time.perf_counter() - t0:.2f} s (wall, including loading)")
        compare("interpreter")
    exe = ROOT / "build" / "train_forward_int_tensor"
    exe.parent.mkdir(exist_ok=True)
    build(src.read_text(), str(exe), str(src))
    r = run_compiled(exe)
    compare("compiled")
    print(f"{'compiled':12s} {N} tokens: forward {r['forward_ns'] / 1e6:.1f} ms, loss {r['loss_ns'] / 1e6:.1f} ms")
    if r["loss_sum_q16"] != int(tape.final["loss"].sum()):
        ok = False
        print("compiled loss sum DIFFERS")

    if not args.no_bench:
        print("compiled batch forward (tape kept, loss excluded; best of 2). The machine is shared, so also\n"
              "tokens per CPU-second of the whole run (model load and loss included; all threads):")
        for B, T in BENCH:
            tk, tg = batch(B, T, offset=100_000)
            write_inputs(tk, tg, False)
            best = min((run_compiled(exe) for _ in range(2)), key=lambda d: d["forward_ns"])
            print(f"  B={B} T={T:3d}: {B * T / (best['forward_ns'] / 1e9):7.0f} tokens/s "
                  f"(forward {best['forward_ns'] / 1e6:7.1f} ms, loss {best['loss_ns'] / 1e6:6.1f} ms); "
                  f"{B * T / best['cpu_s']:6.0f} tokens per CPU-second")
    print("RESULT:", "PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
