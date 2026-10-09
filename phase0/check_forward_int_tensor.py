"""Check that examples/forward_int_tensor.tern (the integer forward pass written with tensors)
produces the same logits and tokens as examples/forward_int.tern, bit for bit, and compare their
decode speed.

Needs data/check/forward_int/ (written by `uv run python -m phase0.check_forward_int`). Both
programs are compiled; the tensor one also runs in the interpreter unless --skip-interp. Timing
starts after the first decoder step (the tensor program packs each trit matrix for the kernel at
its first use; forward_int.tern packs them while loading), best of --repeat runs. Run from the
repository root:

    uv run python -m phase0.check_forward_int_tensor [--skip-interp] [--repeat 3]
"""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from tern.compiler import build
from tern.interp import Interpreter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "check" / "forward_int"
STEPS = 12 + 20 - 1  # decoder steps after the first (12-token prompt, 20 generated)


def timed_source(name):
    """The example with its clock started after the first step."""
    src = (ROOT / "examples" / f"{name}.tern").read_text()
    src = src.replace("let t0 = clock_ns()\n", "")
    return src.replace("let logits = step(prompt[0], 0)\n", "let logits = step(prompt[0], 0)\nlet t0 = clock_ns()\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skip-interp", action="store_true")
    p.add_argument("--repeat", type=int, default=3)
    a = p.parse_args()
    if not (DATA / "model_int.npz").exists():
        raise SystemExit(f"{DATA}/model_int.npz is missing: run `uv run python -m phase0.check_forward_int` first")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        runs = {}
        for name in ("forward_int", "forward_int_tensor"):
            exe = tmp / name
            build(timed_source(name), exe)
            best = None
            for _ in range(a.repeat):
                out = tmp / name
                r = subprocess.run([str(exe), str(DATA / "model_int.npz"), str(DATA / "prompt.npy"),
                                    f"{out}_tokens.npy", f"{out}_logits.npy"], capture_output=True, text=True,
                                   timeout=600, check=True)
                ns = int(re.search(r"decode_ns (\d+)", r.stdout).group(1))
                best = ns if best is None else min(best, ns)
            runs[name] = (np.load(f"{out}_tokens.npy"), np.load(f"{out}_logits.npy"), best)
        (t0, l0, ns0), (t1, l1, ns1) = runs["forward_int"], runs["forward_int_tensor"]
        same = np.array_equal(t0, t1) and np.array_equal(l0, l1)
        print(f"compiled: tokens {'identical' if np.array_equal(t0, t1) else 'DIFFER'}, logits "
              f"{'identical' if np.array_equal(l0, l1) else 'DIFFER'} ({l0.shape[0]} steps x {l0.shape[1]})")
        for name, ns in (("forward_int", ns0), ("forward_int_tensor", ns1)):
            print(f"  {name:20s} {STEPS / (ns / 1e9):8.1f} tokens/s  ({ns / STEPS / 1e6:.2f} ms/step)")
        print(f"  tensor / builtin time: {ns1 / ns0:.2f}x")
        if not a.skip_interp:
            src = (ROOT / "examples" / "forward_int_tensor.tern").read_text()
            src = src.replace("data/check/forward_int/tern_", f"{tmp}/interp_")
            src = src.replace("data/check/forward_int/", f"{DATA}/")
            Interpreter(out=lambda s: None).run(src)
            ti, li = np.load(tmp / "interp_tokens_tensor.npy"), np.load(tmp / "interp_logits_tensor.npy")
            ok = np.array_equal(ti, t0) and np.array_equal(li, l0)
            print(f"interpreter: tokens and logits {'identical' if ok else 'DIFFER'}")
            same = same and ok
    print("RESULT:", "PASS" if same else "FAIL")
    raise SystemExit(0 if same else 1)


if __name__ == "__main__":
    main()
