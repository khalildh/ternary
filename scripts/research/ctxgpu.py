"""Loss by position at long context on the GPU decoder: plain vs YaRN. score= gives the exact per-position log p of
the next token (from the integer logits; a few KB per window instead of check='s 1 GB of logits).

    python ctxgpu.py T N modes        e.g. 8192 8 plain,yarn     (GEN=path/to/hybrid_int_gen to pick the binary)
"""
import json, os, subprocess, sys, tempfile, time
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))  # the repo
from ternary.paths import BUILD, DATA, RUNS
CK = str(RUNS / "mix-d768-l12-v3-decay100m/step_268556")
GEN = os.environ.get("GEN", str(BUILD / "hybrid_int_gen"))
T, N = int(sys.argv[1]), int(sys.argv[2]); MODES = sys.argv[3].split(",")
tok = Tokenizer.from_file(str(DATA / "mix/tokenizer.json"))
ids = np.array(tok.encode(open(DATA / "mix/text/gutenberg.valid.txt").read()).ids, np.int64)
rng = np.random.default_rng(0); wins = [ids[o:o + T + 1] for o in rng.integers(0, len(ids) - T - 1, N)]
B = [(a, b) for a, b in [(0, 256), (256, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 6144), (6144, 8192), (8192, 12288), (12288, 16384)] if b <= T]
res, secs = {}, {}
for mode in MODES:
    nll = np.zeros(T); t0 = time.time()
    for w in wins:
        with tempfile.TemporaryDirectory(dir="/private/tmp/claude-501") as d:
            pre = os.path.join(d, "s")
            np.save(os.path.join(d, "ids.npy"), np.asarray(w, np.int64))
            args = [GEN, CK, f"idsfile={d}/ids.npy", f"tmax={T}", f"score={pre}"] + (["rope=yarn", f"yarn={T}"] if mode == "yarn" else [])
            subprocess.run(args, check=True, capture_output=True)
            nll -= np.load(pre + ".npy")          # log p of w[1:] given the tokens before
    nll /= N
    secs[mode] = round(time.time() - t0, 1)
    res[mode] = {f"{a}-{b}": round(float(nll[a:b].mean()), 4) for a, b in B}
    print(f"{mode:6s} " + "  ".join(f"{k}: {v:.3f}" for k, v in res[mode].items()) + f"   ({secs[mode]:.0f}s)", flush=True)
json.dump({"T": T, "N": N, "res": res, "secs": secs}, open(RUNS / f"ctxlen_gpu_T{T}.json", "w"), indent=1)
