"""The browser decoder against the tern decoder, token for token (docs/hf_space.md "Exactness").

    uv run python space/web/check_exact.py BLOB CKPT --hybrid build/hybrid_int_gen --run "./test_native BLOB"
    uv run python space/web/check_exact.py BLOB CKPT --hybrid build/hybrid_int_gen --run "node wasm_cli.mjs DIR"

For each case (a short chat prompt; a long prompt past the local heads' 512-token window; greedy, and sampled with
temperature / top-k / seed) both decoders continue the same ids, and the new ids must be equal. --run is the command
taking `ids= n= temp= topk= seed=` and printing "[0] id,...". Python: it spawns the two decoders.
"""

import argparse
import os
import shlex
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def q16(s):
    from tern.intref_hybrid_decode import q16 as f
    return f(s)


def ids_of(out):
    line = [x for x in out.splitlines() if x.startswith("[0]")]
    assert line, out[-2000:]
    return [int(t) for t in line[0].split(" ", 1)[1].split(",") if t]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--hybrid", required=True, help="the compiled examples/hybrid_int_gen.tern")
    p.add_argument("--run", required=True, help="the browser decoder's command line")
    p.add_argument("--tmax", type=int, default=2048)
    p.add_argument("--n", type=int, default=64)
    a = p.parse_args()
    from ternary.tokens import Tokenizer, build_prompt
    tok = Tokenizer(os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "tokenizer.json"))
    short = build_prompt(tok, [{"role": "user", "content": "What is the capital of France?"}])[0]
    text = open(os.path.join(ROOT, "docs", "linux.md")).read()
    long_ = [0] + tok.encode(text)[:900]
    cases = [("short greedy", short, "0", 0, 0), ("short sampled", short, "0.8", 40, 7),
             ("long greedy", long_, "0", 0, 0), ("long sampled", long_, "1.0", 0, 12345),
             ("short top-k 5", short, "0.5", 5, 99)]
    env = dict(os.environ, TERN_DEVICE=os.environ.get("TERN_DEVICE", "cpu"))
    bad = 0
    for name, ids, temp, k, seed in cases:
        args = [f"ids={','.join(map(str, ids))}", f"n={a.n}", f"topk={k}", f"seed={seed}"]
        ref = subprocess.run([a.hybrid, a.ckpt, *args, f"temp={temp}", "stop=-1", "out=ids", f"tmax={a.tmax}"],
                             capture_output=True, text=True, env=env)
        got = subprocess.run([*shlex.split(a.run), *args, f"temp={q16(temp)}"], capture_output=True, text=True)
        r, g = ids_of(ref.stdout), ids_of(got.stdout)
        ok = r == g
        bad += not ok
        print(f"{name}: prompt {len(ids)}, {len(r)} tokens {'equal' if ok else 'DIFFER'}  {got.stderr.strip()}")
        if not ok:
            i = next(i for i in range(min(len(r), len(g))) if r[i] != g[i]) if r[:len(g)] != g[:len(r)] else -1
            print(f"  first difference at {i}: {r[i:i + 5]} vs {g[i:i + 5]}")
    print("RESULT:", "all equal" if not bad else f"{bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
