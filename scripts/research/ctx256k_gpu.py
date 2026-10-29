"""scripts/research/ctx256k.py's measurement on the GPU: the compiled decoder's batched prefill (Metal), so an integer
hybrid checkpoint runs at contexts up to 262144 tokens without the CPU's quadratic cost.

The forward and every number are tern's: build/hybrid_int_gen's `scan=` mode (examples/hybrid_int_decode.tern scan)
feeds the window through the batched prefill's chunks (the step-by-step decoder's integers, attn=recompute: nothing
T x T stored; the global heads' cache is the window's K / V, the local heads read their 512), after each chunk the
trainer's gathered two-level head on its rows (the loss of the next token, Q16: the integers of ctx256k.py's
loss2g), the certified greedy tokens at the answer's positions, and the global heads' rounding statistics on the last
`stats` rows (pf_stat on chunks of stored scores; ctx256k.py's four numbers, the output's error from float32 sums of
the exact remainders). This wrapper only does what tern cannot: the book's tokenization (Hugging Face tokenizers),
the windows (ctx256k.build, the same pass keys), spawning the binary under /usr/bin/time -l (peak memory) and the JSON.
`pbits=` (15..26 or auto) sets the global heads' probabilities' bits (the CPU script has Q15 only).

    uv run python scripts/research/ctx256k_gpu.py CKPT T [yarn=L] [pbits=15|N|auto] [depths=10,50,90] [book=ID]
        [stats=1024] [bin=build/hybrid_int_gen] [out=FILE]
        yarn: the RoPE tables' target length over the checkpoint's base (default: the checkpoint's own rope.npy, as
        ctx256k.py); writes runs/ctx256k/<ckpt>_T<T>_<tables>_gpu[_pbN].json (ctx256k.py's fields, plus pbits,
        per-window seconds and peak memory)
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ctx256k as CX  # noqa: E402
from ternary.paths import ROOT, RUNS  # noqa: E402


def run_scan(bin_, ck, ids, T, k, yarn, pbits, stats, pre):
    """One window through the binary; (loss Q16 (T), greedy (k), stats (NL H, 5), seconds, peak bytes)."""
    np.save(pre + "_ids.npy", np.asarray(ids, np.int64))
    cmd = ["/usr/bin/time", "-l", str(bin_), ck, f"idsfile={pre}_ids.npy", f"tmax={T}", f"scan={pre}",
           f"greedy={k}", f"stats={stats}", f"pbits={pbits}", "rope=yarn", f"yarn={yarn}"]
    env = dict(os.environ, TERN_DEVICE="gpu")
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    sec = time.time() - t0
    if p.returncode != 0:
        sys.exit(f"{' '.join(cmd)} failed ({p.returncode}):\n{p.stdout}\n{p.stderr}")
    print("   ", [ln for ln in p.stdout.splitlines() if ln.startswith(("scan", "note"))], flush=True)
    peak = [int(m) for m in re.findall(r"(\d+)\s+peak memory footprint", p.stderr)]
    rss = [int(m) for m in re.findall(r"(\d+)\s+maximum resident set size", p.stderr)]
    return (np.load(pre + "_loss.npy"), np.load(pre + "_greedy.npy"), np.load(pre + "_stats.npy"), sec,
            max(peak + rss + [0]), p.stdout)


def main():
    from tokenizers import Tokenizer
    ck, T = sys.argv[1], int(sys.argv[2])
    opts = dict(a.split("=", 1) for a in sys.argv[3:])
    run = Path(ck).parent
    t0_, L_own = (int(x) for x in np.load(run / "rope.npy")) if (run / "rope.npy").exists() else (1024, 0)
    yarn = int(opts.get("yarn", L_own or T))
    pbits = opts.get("pbits", "15")
    stats = int(opts.get("stats", CX.STAT_ROWS))
    bin_ = Path(opts.get("bin", ROOT / "build" / "hybrid_int_gen"))
    cfg = np.load(run / "cfg.npy")
    NL, H = int(cfg[2]), int(cfg[3])
    tok = Tokenizer.from_file(str(run / "tokenizer.json"))
    book = CX.book_tokens(tok, opts.get("book", "45368-0"), T + 1)
    assert len(book) > T - 200, f"book has {len(book)} tokens < T"
    print(f"{ck}: T {T}, tables yarn {yarn}/{t0_}, pbits {pbits}, GPU ({bin_})", flush=True)
    T0 = time.time()
    buckets, keys, wins, st = {}, [], [], None
    with tempfile.TemporaryDirectory() as tmp:
        for depth in [int(d) for d in opts.get("depths", "10,50,90").split(",")]:
            seq, keep, ans = CX.build(tok, book, T, depth)
            loss, greedy, st, sec, peak, out = run_scan(bin_, ck, seq, T, len(ans["ids"]), yarn, pbits, stats,
                                                        f"{tmp}/w{depth}")
            nll = loss / 65536.0
            for a, b in zip(CX.BUCKETS, CX.BUCKETS[1:]):
                if a < T:
                    sel = keep[a:min(b, T)]
                    buckets.setdefault(f"{a}-{min(b, T)}", []).append(float(nll[a:min(b, T)][sel].mean()))
            rows = [p - 1 for p in ans["pos"]]
            keys.append({"depth": depth, "distance": ans["distance"], "logp": round(float(-nll[rows].sum()), 3),
                         "correct": bool(list(greedy[:len(rows)]) == list(ans["ids"]))})
            m = re.search(r"pbits=(\d+)", out)
            wins.append({"depth": depth, "seconds": round(sec, 1), "peak_gb": round(peak / 2**30, 2),
                         "pbits": int(m.group(1)) if m else None})
            print(f"  depth {depth}: {keys[-1]} {wins[-1]} ({time.time() - T0:.0f}s)", flush=True)
    buckets = {k: round(float(np.mean(v)), 4) for k, v in buckets.items()}
    names = ("mass_err", "rounded_to_0_mass", "out_rel_err", "keys_nonzero_frac")
    per_head = {}                    # (as ctx256k.py: the last window's)
    for i in range(NL * H):
        if st is not None and st[i, 0] > 0:
            per_head[f"{i // H}.{i % H}"] = {"rows": int(st[i, 0]), **{n: float(st[i, 1 + j] / st[i, 0])
                                                                       for j, n in enumerate(names)}}
    agg = {n: round(float(np.mean([s[n] for s in per_head.values()])), 6) for n in names} if per_head else {}
    res = {"ckpt": ck, "T": T, "yarn": [yarn, t0_], "book": opts.get("book", "45368-0"), "device": "gpu",
           "pbits": wins[-1]["pbits"], "buckets": buckets, "passkey": keys, "rounding_global_heads": agg,
           "rounding_per_head": per_head, "windows": wins, "seconds": round(time.time() - T0)}
    print(json.dumps({k: res[k] for k in ("buckets", "passkey", "rounding_global_heads", "windows", "seconds")}),
          flush=True)
    tables = "own" if "yarn" not in opts else f"yarn{yarn}"
    pb = "" if pbits == "15" else f"_pb{pbits}"
    out = Path(opts.get("out", RUNS / "ctx256k" / f"{run.name}_T{T}_{tables}_gpu{pb}.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
