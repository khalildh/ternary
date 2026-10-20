"""Reproducibility across devices, batch splits and reruns: MLX (float) vs tern (integer).
Results: docs/reproducibility.md.

    # MLX: one run per condition (each in its own process), then the pairwise comparison
    uv run python -m phase2.repro mlx --kind lf --device gpu --micro 1 --out runs/repro/lf_gpu_m1.npz
    uv run python -m phase2.repro compare runs/repro/lf_gpu_m1.npz runs/repro/lf_cpu_m1.npz
    # everything (MLX conditions + tern conditions), smoke preset, short runs
    uv run python -m phase2.repro mlx-all --steps 100
    uv run python -m phase2.repro tern --steps 100

MLX side: phase0's Transformer (smoke preset, f32 compute) trained on TinyStories with the
integer trainer's LCG batch starts. `--kind lf` is phase2's latent-free ternary trainer (trit2
accumulator with stochastic rounding, gamma 3e-3, tau 0.05; AdamW + clip_grad_norm 1.0 for the
float parameters), written as phase2/fused.py's unfused step (bit-identical to the fused one with
an fp32 accumulator) so that the gradient can be accumulated over micro-batches: the step sums
the micro-batches' gradients of their mean losses and divides by their number, which equals the
gradient of the full batch's mean loss in exact arithmetic. `--kind float` is the plain float
model (no ternary layers) with AdamW on everything. Not compiled (mx.compile), so every
condition runs the same op graph apart from the batch split.

tern side: the compiled trainer (examples/train_int_tensor.tern) on the smoke preset (phase2/check_train_int.py's
setup), under TERN_DEVICE = cpu / auto / gpu and TERN_THREADS = 1 / 10, comparing the per-step
log, all model arrays and all trit-update states; plus examples/dp_train_layers.tern (the
data-parallel BitLinear step, docs/data_parallel.md) at 1, 2, 4, 8 workers and 2 + GPU.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ternary.paths import RUNS  # noqa: E402

DATA = ROOT / "data"
OUT = RUNS / "repro"
SNAPS = (1, 2, 5, 10, 20, 50, 100, 200, 300, 500)


def batches(steps, B, T, seed):
    from tern import intref_trainstep as S

    tok = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")
    lcg, n = S.HP(seed=seed + 1).data_seed, len(tok) - T - 1
    for _ in range(steps):
        rows = []
        for _ in range(B):
            lcg = S.lcg(lcg)
            rows.append(np.asarray(tok[lcg % n: lcg % n + T + 1], np.int32))
        yield np.stack(rows)


def cmd_mlx(a):
    import mlx.core as mx
    import mlx.optimizers as mlx_optim
    from mlx.utils import tree_flatten, tree_unflatten

    from phase0 import optim
    from phase0.model import PRESETS, ModelConfig, Transformer, loss_fn
    from phase2.fused import LatentFreeState, make_model

    mx.set_default_device(mx.cpu if a.device == "cpu" else mx.gpu)
    lf_kind = a.kind == "lf"
    cfg = ModelConfig(**PRESETS["smoke"], vocab_size=8192, ternary=lf_kind, latent_free=lf_kind,
                      compute_dtype="float32")
    if lf_kind:
        model = make_model(cfg, a.seed)
    else:
        mx.random.seed(a.seed)
        model = Transformer(cfg)
        mx.eval(model.parameters())
    mx.random.seed(a.seed)  # the stochastic rounding draws of the accumulator
    gamma, lr = optim.cosine(3e-3, a.steps, a.warmup), optim.cosine(1.5e-3, a.steps, a.warmup)
    lf = LatentFreeState(model, "trit2", gamma, 0.05, 0.99) if lf_kind else None
    trit_paths = [f"{n}.weight" for n in lf.names] if lf_kind else []
    trit_set = set(trit_paths)

    def float_params():
        return tree_unflatten([(k, v) for k, v in tree_flatten(model.trainable_parameters()) if k not in trit_set])

    opt = optim.AdamW(learning_rate=lr, weight_decay=0.1)
    opt.init(float_params())

    def loss_with(fparams, w, x, y):
        model.update(fparams)
        model.update(w)
        return loss_fn(model, x, y)

    grad_fn = mx.value_and_grad(loss_with, argnums=(0, 1))
    acc_add = lambda u, v: tree_unflatten([(k, x + y) for (k, x), (_, y) in zip(tree_flatten(u), tree_flatten(v))])  # noqa: E731

    def step(xb, yb, t):
        trits = {k: model.ternary_weights()[k] for k in trit_paths}
        w = tree_unflatten([(k, trits[k].astype(mx.float32)) for k in trit_paths])
        m = a.micro
        assert xb.shape[0] % m == 0
        b = xb.shape[0] // m
        loss = gf = gw = None
        for i in range(m):  # gradient accumulation over micro-batches (m = 1: one pass)
            li, (gfi, gwi) = grad_fn(float_params(), w, mx.array(xb[i * b:(i + 1) * b]), mx.array(yb[i * b:(i + 1) * b]))
            if gf is None:
                loss, gf, gw = li, gfi, gwi
            else:
                loss, gf, gw = loss + li, acc_add(gf, gfi), acc_add(gw, gwi)
            mx.eval(loss, gf, gw)
        if m > 1:
            loss = loss / m
            gf = tree_unflatten([(k, v / m) for k, v in tree_flatten(gf)])
            gw = tree_unflatten([(k, v / m) for k, v in tree_flatten(gw)])
        gf, _ = mlx_optim.clip_grad_norm(gf, 1.0)
        model.update(opt.apply_gradients(gf, float_params()))
        if lf_kind:
            gw = dict(tree_flatten(gw))
            gam = gamma(t - 1)
            new_trits = []
            for n, k in zip(lf.names, trit_paths):
                new, lf.acc[n], lf.g2[n] = lf.update(n, trits[k], gw[k], t, gam)
                new_trits.append((k, new))
            model.update(tree_unflatten(new_trits))
        return loss

    def snapshot():
        p = dict(tree_flatten(model.parameters()))
        return {k: np.array(v) for k, v in p.items()}

    losses, snaps = [], {}
    count = mx.zeros((), mx.float32)
    t0 = time.time()
    for t, wb in enumerate(batches(a.steps, a.batch, a.seq, a.seed), 1):
        count = count + 1
        loss = step(wb[:, :-1], wb[:, 1:], count)
        mx.eval(loss, model.parameters(), opt.state, mx.random.state, *(lf.acc.values() if lf else []))
        losses.append(loss.item())
        if t in SNAPS or t == a.steps:
            snaps[t] = snapshot()
    out = {"loss": np.array(losses, np.float64), "trit_paths": np.array(trit_paths)}
    for t, s in snaps.items():
        for k, v in s.items():
            out[f"s{t}/{k}"] = v
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)
    print(f"{a.out}: {a.steps} steps in {time.time() - t0:.1f} s, loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    return 0


def compare(pa, pb):
    """Divergence between two MLX runs: loss per step, float weights and trits at the snapshots."""
    A, Bz = np.load(pa), np.load(pb)
    la, lb = A["loss"], Bz["loss"]
    d = np.abs(la - lb)
    trits = set(A["trit_paths"].tolist())
    steps = sorted({int(k.split("/")[0][1:]) for k in A.files if k.startswith("s")})
    curve = []
    for t in steps:
        keys = [k for k in A.files if k.startswith(f"s{t}/")]
        diff_f = tot_f = diff_t = tot_t = 0
        maxabs, num, den = 0.0, 0.0, 0.0
        for k in keys:
            x, y = A[k].astype(np.float64), Bz[k].astype(np.float64)
            name = k.split("/", 1)[1]
            if name in trits:
                diff_t += int(np.sum(x != y))
                tot_t += x.size
            else:
                diff_f += int(np.sum(x != y))
                tot_f += x.size
                maxabs = max(maxabs, float(np.max(np.abs(x - y))))
                num += float(np.sum((x - y) ** 2))
                den += float(np.sum(x ** 2))
        curve.append(dict(step=t, loss_absdiff=float(d[t - 1]), loss_reldiff=float(d[t - 1] / abs(la[t - 1])),
                          float_differ=diff_f, float_total=tot_f, float_maxabs=maxabs,
                          float_rel=float(np.sqrt(num / den)) if den else 0.0, trits_differ=diff_t, trits_total=tot_t))
    first = int(np.argmax(d > 0)) + 1 if np.any(d > 0) else None
    return dict(a=str(pa), b=str(pb), steps=len(la), loss_max_absdiff=float(d.max()),
                loss_max_reldiff=float(np.max(d / np.abs(la))), first_loss_diff_step=first,
                final_loss=(float(la[-1]), float(lb[-1])), curve=curve)


def cmd_compare(a):
    r = compare(a.a, a.b)
    print(json.dumps(r, indent=1))
    return 0


def run(cmd, env=None, timeout=900):
    t0 = time.time()
    r = subprocess.run(["perl", "-e", f"alarm {timeout}; exec @ARGV", *cmd], capture_output=True, text=True,
                       cwd=ROOT, env=env)
    if r.returncode:
        raise RuntimeError(f"{cmd} failed ({r.returncode}):\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}")
    return r.stdout, time.time() - t0


MLX_PAIRS = [  # (label, a, b)
    ("GPU vs CPU", "gpu_m1", "cpu_m1"),
    ("GPU: 1 pass vs 2 micro-batches", "gpu_m1", "gpu_m2"),
    ("GPU: 1 pass vs 4 micro-batches", "gpu_m1", "gpu_m4"),
    ("CPU: 1 pass vs 4 micro-batches", "cpu_m1", "cpu_m4"),
    ("GPU run vs GPU rerun", "gpu_m1", "gpu_m1_rerun"),
    ("CPU run vs CPU rerun", "cpu_m1", "cpu_m1_rerun"),
]


def cmd_mlx_all(a):
    OUT.mkdir(parents=True, exist_ok=True)
    conds = {"gpu_m1": ("gpu", 1), "cpu_m1": ("cpu", 1), "gpu_m2": ("gpu", 2), "gpu_m4": ("gpu", 4),
             "cpu_m4": ("cpu", 4), "gpu_m1_rerun": ("gpu", 1), "cpu_m1_rerun": ("cpu", 1)}
    results = {}
    for kind in a.kinds.split(","):
        for name, (dev, m) in conds.items():
            path = OUT / f"{kind}_{name}.npz"
            if not path.exists() or a.force:
                out, _ = run([sys.executable, "-m", "phase2.repro", "mlx", "--kind", kind, "--device", dev, "--micro",
                              str(m), "--steps", str(a.steps), "--batch", str(a.batch), "--seq", str(a.seq),
                              "--out", str(path)], timeout=1800)
                print(out, end="", flush=True)
        for label, x, y in MLX_PAIRS:
            r = compare(OUT / f"{kind}_{x}.npz", OUT / f"{kind}_{y}.npz")
            results[f"{kind}: {label}"] = r
            c = r["curve"][-1]
            print(f"{kind}: {label}: loss max|d| {r['loss_max_absdiff']:.3g} (rel {r['loss_max_reldiff']:.3g}, "
                  f"first at step {r['first_loss_diff_step']}); final floats {c['float_differ']}/{c['float_total']} "
                  f"differ, max|d| {c['float_maxabs']:.3g}, rel {c['float_rel']:.3g}; trits "
                  f"{c['trits_differ']}/{c['trits_total']}", flush=True)
    (OUT / "mlx_results.json").write_text(json.dumps(results, indent=1))
    return 0


def cmd_tern(a):
    """The compiled integer trainer under different devices and thread counts, plus the data-parallel
    BitLinear demo under different worker splits."""
    from phase2 import check_train_int as C
    from tern import intref_init as I
    from tern import intref_trainstep as S

    c = I.PRESETS["smoke"]
    m = I.init_model(8192, c["dim"], c["n_layers"], c["n_heads"], c["ffn_dim"], a.seed)
    hp = S.HP(B=a.batch, T=a.seq, steps=a.steps, warmup=a.warmup, seed=a.seed + 1, eval_every=a.steps,
              eval_windows=8)
    out = C.prepare(OUT / a.name, m, hp)
    exe = C.build(out / "train_int_tensor")
    conds = [("cpu, 1 thread", "cpu", "1"), ("cpu, 10 threads", "cpu", "10"), ("auto, 10 threads", "auto", "10"),
             ("gpu, 10 threads", "gpu", "10"), ("cpu, 10 threads, rerun", "cpu", "10"),
             ("gpu, 10 threads, rerun", "gpu", "10")]
    if a.conds:
        conds = [conds[int(i)] for i in a.conds.split(",")]
    res, base = [], None
    for label, dev, th in conds:
        env = dict(os.environ, TERN_DEVICE=dev, TERN_THREADS=th)
        t0 = time.time()
        log = C.strip_timing(C.run_tern(out, DATA / "train.bin", DATA / "valid.bin", "compiled", env=env, exe=exe,
                                        timeout=a.timeout))
        wall = time.time() - t0
        model = np.load(out / "model_out.npz")
        model = {k: np.asarray(model[k]) for k in model.files}
        states = C.load_ragged(out / "state_out.npy")
        steps, evals, _ = C.parse_log(log)
        r = dict(label=label, wall_s=round(wall, 1), steps=len(steps),
                 losses=[s["loss_sum"] for s in steps], flips=[s["flips"] for s in steps])
        if base is None:
            base = (log, model, states)
            r.update(log_identical=True, model_identical=f"{len(model)}/{len(model)}",
                     states_identical=f"{len(states)}/{len(states)}")
        else:
            bl, bm, bs = base
            same_m = sum(np.array_equal(bm[k], model.get(k)) for k in bm)
            same_s = sum(np.array_equal(x, y) for x, y in zip(bs, states)) if len(bs) == len(states) else 0
            nmod = sum(v.size for v in bm.values())
            ndiff = sum(int(np.sum(bm[k] != model[k])) for k in bm if bm[k].shape == model[k].shape)
            r.update(log_identical=log == bl, model_identical=f"{same_m}/{len(bm)}",
                     states_identical=f"{same_s}/{len(bs)}", values_differ=f"{ndiff}/{nmod}")
        print(json.dumps({k: v for k, v in r.items() if k not in ("losses", "flips")}), flush=True)
        res.append(r)
    (OUT / f"{a.name}_results.json").write_text(json.dumps(res, indent=1))
    if not a.dp:
        return 0
    # data-parallel BitLinear training (docs/data_parallel.md): checksum per worker split
    src = ROOT / "examples" / "dp_train_layers.tern"
    from tern.compiler import build as tern_build

    dexe = OUT / "dp_train_layers"
    tern_build(src.read_text(), str(dexe), str(src))
    dp_out, _ = run([str(dexe)], timeout=600)
    (OUT / "tern_results.json").write_text(json.dumps(dict(train_int=res, dp_train_layers=dp_out), indent=1))
    print(dp_out)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("mlx")
    x.add_argument("--kind", default="lf", choices=["lf", "float"])
    x.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    x.add_argument("--micro", type=int, default=1)
    x.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    m = sub.add_parser("mlx-all")
    m.add_argument("--kinds", default="lf,float")
    m.add_argument("--force", action="store_true")
    t = sub.add_parser("tern")
    t.add_argument("--timeout", type=int, default=900)
    t.add_argument("--name", default="tern")
    t.add_argument("--conds", default="", help="indices into the condition list, e.g. 1,2,3 (default: all)")
    t.add_argument("--dp", type=int, default=1, help="also run examples/dp_train_layers.tern")
    for q in (x, m, t):
        q.add_argument("--steps", type=int, default=100)
        q.add_argument("--batch", type=int, default=8)
        q.add_argument("--seq", type=int, default=128)
        q.add_argument("--warmup", type=int, default=10)
        q.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    return {"mlx": cmd_mlx, "compare": cmd_compare, "mlx-all": cmd_mlx_all, "tern": cmd_tern}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
