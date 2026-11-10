"""tern compiled vs clang -O2 and clang -O2 -ftrapv: collatz n < 1M, recursive fib(35), a 100k-element
list summed 1000 times (the loop whose bounds checks tern/ranges.py inbounds_indexes removes).
Best of 5 wall-clock runs each. Python: it spawns the compilers and times processes (tern has no
process builtin). Numbers belong to the machine they ran on: on x86 the compiled tern goes through
tern/x86.py's translation (x24..x28 live in TLS memory), so measure on the Mac (ARM64).

    uv run python scripts/research_bounds/bench.py [--reps 5]
"""

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tern.compiler import build  # noqa: E402

HERE = Path(__file__).resolve().parent
PROGRAMS = ["collatz", "fib", "listsum"]


def best(exe, reps):
    times, out = [], None
    for _ in range(reps):
        t = time.perf_counter()
        r = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
        times.append(time.perf_counter() - t)
        out = r.stdout.strip()
    return min(times), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        print(f"{'program':10} {'tern':>9} {'-O2 -ftrapv':>12} {'-O2':>9} {'tern/trapv':>11} {'tern/O2':>8}")
        for name in PROGRAMS:
            exe = d / f"{name}_tern"
            build((HERE / f"{name}.tern").read_text(), exe)
            t, out = best(exe, args.reps)
            cs = {}
            for flags in (["-O2", "-ftrapv"], ["-O2"]):
                ce = d / f"{name}_{'_'.join(f.strip('-') for f in flags)}"
                subprocess.run(["clang", *flags, "-o", str(ce), str(HERE / f"{name}.c")], check=True)
                ct, cout = best(ce, args.reps)
                assert cout == out, (name, flags, cout, out)
                cs[" ".join(flags)] = ct
            trapv, o2 = cs["-O2 -ftrapv"], cs["-O2"]
            print(f"{name:10} {t:9.3f} {trapv:12.3f} {o2:9.3f} {t / trapv:10.2f}x {t / o2:7.2f}x")


if __name__ == "__main__":
    main()
