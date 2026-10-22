"""docs/lora.md's experiment: full fine-tuning vs low-rank adapters of the integer hybrid on a new domain (Python: it
spawns the compiled trainer, which tern cannot). From a base checkpoint trained on data/lora-exp/base (corpus.py), each
arm fine-tunes on data/lora-exp/ft (docs/LANGUAGE.md) with build/hybrid_int_train (TERN_DEVICE=cpu), then its last
state is evaluated on both domains' valid sets (the new domain's gain, the base domain's forgetting); adapter arms are
also baked (merged into the base's masters, `bake`) and evaluated again.

    uv run python scripts/research_lora/run.py runs/lx-base/step_02930 [--tokens 150000] [--out runs/lx]
"""
import argparse
import json
import os
import re
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE = os.path.join(ROOT, "build", "hybrid_int_train")
DATA = os.path.join(ROOT, "data", "lora-exp")

ARMS = [
    ("full lr 3e-3", []),
    ("full lr 1e-3", ["lr=4294967"]),
    ("full lr 3e-4", ["lr=1288490"]),
    ("full lr 1e-4", ["lr=429497"]),
    ("lora r4", ["lora=4"]),
    ("lora r16", ["lora=16"]),
    ("lora r16 lr x3", ["lora=16", "lr_lora=3"]),
    ("lora r64 lr x3", ["lora=64", "lr_lora=3"]),
    ("lora r16 attn lr x3", ["lora=16", "lora_sites=qkv,o", "lr_lora=3"]),
    ("lora r16 ffn lr x3", ["lora=16", "lora_sites=xy,C", "lr_lora=3"]),
]


def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=dict(os.environ, TERN_DEVICE="cpu"))
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r.stdout


def evaluate(state):
    out = {}
    for dom in ("ft", "base"):
        n = os.path.getsize(os.path.join(DATA, dom, "valid.bin")) // 2
        o = sh([EXE, "eval", state, f"data={DATA}/{dom}", f"eval_tokens={n}"])
        out[dom] = float(re.findall(r"^eval .* ([0-9.]+)$", o, re.M)[-1])
    return out


def last_state(run):
    return os.path.join(run, sorted(d for d in os.listdir(run) if d.startswith("step_"))[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--tokens", type=int, default=150000)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "lx"))
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res_path = os.path.join(a.out, "results.json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    if "base" not in res:
        res["base"] = evaluate(a.base)
        json.dump(res, open(res_path, "w"), indent=1)
    print("base", res["base"], flush=True)
    for name, opts in ARMS:
        if name in res or (a.only and a.only not in name):
            continue
        run = os.path.join(a.out, re.sub(r"[^a-z0-9]+", "-", name))
        t0 = time.time()
        log = sh([EXE, "train", run, f"from={a.base}", f"data={DATA}/ft", f"tokens={a.tokens}", "eval_tokens=8192",
                  "seed=2"] + opts)
        sec = time.time() - t0
        st = last_state(run)
        r = dict(opts=opts, sec=round(sec), **{f"{k}": v for k, v in evaluate(st).items()})
        m = re.search(r"lora: rank \d+ on \S+ \((\d+) adapters, (\d+) parameters\)", log)
        if m:
            r["params"] = int(m.group(2))
            baked = st + "-baked"
            sh([EXE, "bake", st, baked])
            r["baked"] = evaluate(baked)
        res[name] = r
        json.dump(res, open(res_path, "w"), indent=1)
        print(name, r, flush=True)


if __name__ == "__main__":
    main()
