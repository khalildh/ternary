"""Float-free training of the integer ternary transformer: checks and runs (docs/integer_trainer.md).

    # bit-exactness: tern/intref_trainstep.py == interpreter == compiled examples/train_int_tensor.tern
    uv run python -m phase2.check_train_int exact --steps 3 [--devices cpu,gpu,auto] [--threads 1,4]
    # learning run of the compiled trainer (smoke preset on TinyStories), val loss at intervals
    uv run python -m phase2.check_train_int train --preset smoke --steps 2000 --name int-smoke
    # a phase2/max_model.py family size on the GPU, with the peak memory (docs/equal_memory.md, "Approximate tern run")
    uv run python -m phase2.check_train_int train --family 320 --batch 1 --seq 512 --eval-windows 256 --device auto ...
    # the MLX phase2 fused trainer on the same preset, batches and validation windows
    uv run python -m phase2.check_train_int mlx --preset smoke --steps 2000 --name mlx-smoke
    # greedy text from the trained checkpoint with examples/forward_int.tern
    uv run python -m phase2.check_train_int generate --name int-smoke

Every run directory (runs/<name>/) gets the init model, cfg.npy, dsilu.npy, the trainer's stdout
(log_<mode>.txt), a JSON summary, the final model (model_out.npz, the load_imodel format) and the
trit-update states (state_out.npy, save_ragged: per BitLinear the accumulators, then train_stats).
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tern import intref_bwd as B  # noqa: E402
from tern import intref_init as I  # noqa: E402
from tern import intref_trainstep as S  # noqa: E402
from tern.intops_step import load_ragged  # noqa: E402
from ternary.paths import RUNS  # noqa: E402

DATA = ROOT / "data"
PROG = ROOT / "examples" / "train_int_tensor.tern"  # the trainer (tensor ops, examples/int_tensor_trainer.tern)


def prepare(out, m, hp):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "init.npz", **m)
    np.save(out / "cfg.npy", S.hp_vector(hp))
    np.save(out / "dsilu.npy", B.DSILU.astype(np.int64))
    return out


def tern_args(out, train, valid):
    out = Path(out)
    return [str(out / "init.npz"), str(out / "cfg.npy"), str(train), str(valid), str(out / "dsilu.npy"),
            str(out / "model_out.npz"), str(out / "state_out.npy")]


def parse_log(text):
    steps, evals, train_ns = [], [], None
    for line in text.splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == "step":
            steps.append(dict(zip(("t", "loss_sum", "tokens", "flips", "sat", "changed"), map(int, f[1:]))))
        elif f[0] == "eval":
            e = dict(zip(("t", "loss_sum", "tokens"), map(int, f[1:4])))
            for kv in f[4:]:  # scales_at_min=n/total max_flips=flips@step
                k, v = kv.split("=")
                if k == "scales_at_min":
                    e["scales_at_min"], e["scales"] = map(int, v.split("/"))
                elif k == "max_flips":
                    e["max_flips"], e["max_flips_t"] = map(int, v.split("@"))
            evals.append(e)
        elif f[0] == "train_ns":
            train_ns = int(f[1])
    return steps, evals, train_ns


def build(exe, prog=PROG):
    from tern.compiler import build as tern_build

    tern_build(Path(prog).read_text(), str(exe), str(prog))
    return exe


def run_tern(out, train, valid, mode, timeout=7200, env=None, exe=None, prog=PROG, rusage=None):
    """Run the trainer (or another program with its arguments; mode "interp" or "compiled"); returns its stdout.
    With rusage (a dict), the run goes through /usr/bin/time (-l on macOS, -v on Linux) and rusage gets its
    maximum resident set size (max_rss_bytes) and, on macOS, its peak memory footprint (peak_footprint_bytes)."""
    args = tern_args(out, train, valid)
    if mode == "interp":
        cmd = [sys.executable, "-m", "tern", str(prog), *args]
    else:
        exe = exe or build(Path(out) / Path(prog).stem, prog)
        cmd = [str(exe), *args]
    cmd = ["perl", "-e", f"alarm {timeout}; exec @ARGV", *cmd]
    if rusage is not None:
        cmd = ["/usr/bin/time", "-v" if sys.platform.startswith("linux") else "-l", *cmd]
    log = Path(out) / f"log_{mode}.txt"
    with open(log, "w") as f:  # streamed, so long runs can be followed
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE, text=True, cwd=ROOT, env=env)
    text = log.read_text()
    if r.returncode:
        raise RuntimeError(f"{mode} run failed ({r.returncode}):\n{text[-2000:]}\n{r.stderr[-4000:]}")
    if rusage is not None:
        for key, pat in (("max_rss_bytes", "maximum resident set size"), ("peak_footprint_bytes", "peak memory footprint")):
            for line in r.stderr.splitlines():
                if line.strip().endswith(pat):
                    rusage[key] = int(line.split()[0])
                elif line.strip().startswith("Maximum resident set size (kbytes):"):   # GNU time -v
                    rusage["max_rss_bytes"] = int(line.split()[-1]) << 10
    return text


def run_reference(out, m, hp, train, valid):
    """tern/intref_trainstep.py with the program's evaluation schedule and output lines."""
    tr = S.Trainer(m, hp, train, valid)
    lines = []
    if hp.eval_every > 0:
        lines.append(f"eval 0 {tr.evaluate()[0]} {hp.eval_windows * hp.T} {tr.eval_monitor()}")
    for t in range(1, hp.steps + 1):
        r = tr.step()
        lines.append(f"step {t} {r['loss_sum']} {r['tokens']} {r['flips']} {r['sat']} {r['changed']}")
        if hp.eval_every > 0 and (t % hp.eval_every == 0 or t == hp.steps):
            lines.append(f"eval {t} {tr.evaluate()[0]} {hp.eval_windows * hp.T} {tr.eval_monitor()}")
    np.savez(Path(out) / "model_ref.npz", **tr.model_dict())
    st = []
    for i in range(tr.M.n_layers):
        for k in S.LINEARS:
            s = tr.states[i, k]
            st += [s.acc.reshape(-1).astype(np.int64), np.array([s.t, s.flips, s.rms_q, s.K, s.S], np.int64)]
    return "\n".join(lines) + "\n", tr, st


def compare_models(a, b):
    za, zb = np.load(a), np.load(b)
    same = lambda k: np.array_equal(np.asarray(za[k], np.int64).reshape(-1), np.asarray(zb[k], np.int64).reshape(-1))  # noqa: E731
    bad = [k for k in za.files if k not in zb.files or not same(k)] + [k for k in zb.files if k not in za.files]
    return bad, len(za.files)


def compare_states(ref, path):
    got = load_ragged(path)
    if len(got) != len(ref):
        return [f"{len(got)} vs {len(ref)} arrays"]
    return [i for i, (x, y) in enumerate(zip(ref, got)) if not np.array_equal(x, y)]


def strip_timing(text):
    return "\n".join(line for line in text.splitlines() if not line.startswith("train_ns")) + "\n"


def micro(vocab, seed):
    c = I.PRESETS["micro"]
    return I.init_model(vocab, c["dim"], c["n_layers"], c["n_heads"], c["ffn_dim"], seed)


def cmd_exact(a):
    hp = S.HP(B=a.batch, T=a.seq, steps=a.steps, warmup=2, eval_every=a.steps, eval_windows=a.batch,
              seed=a.seed + 1, lr_embed=65536, lr_gain=200, lr_scale=8000, err_dw=a.err_dw, acc_frac=a.acc_frac)
    m = micro(a.vocab, a.seed)
    out = prepare(RUNS / a.name, m, hp)
    train, valid = a.train or DATA / "train.bin", a.valid or DATA / "valid.bin"
    t0 = time.time()
    ref_log, _, ref_st = run_reference(out, m, hp, train, valid)
    print(f"reference: {time.time() - t0:.1f} s")
    ok = True
    prog = PROG
    for mode in a.modes.split(","):
        envs = [None]
        if mode == "compiled" and a.threads:
            envs = [dict(os.environ, TERN_THREADS=n) for n in a.threads.split(",")]
        if mode == "compiled" and a.devices:
            envs = [dict(e or os.environ, TERN_DEVICE=d) for e in envs for d in a.devices.split(",")]
        exe = build(out / prog.stem, prog) if mode == "compiled" else None
        for env in envs:
            t0 = time.time()
            log = strip_timing(run_tern(out, train, valid, mode, env=env, exe=exe, prog=prog))
            same_log = log == ref_log
            bad, n = compare_models(out / "model_ref.npz", out / "model_out.npz")
            bad_st = compare_states(ref_st, out / "state_out.npy")
            tag = f"{prog.name} {mode}" + "".join(f" {k}={env[k]}" for k in ("TERN_THREADS", "TERN_DEVICE")
                                                     if env and k in env)
            print(f"{tag}: {time.time() - t0:.1f} s; log (losses, flips, saturations, changes, evals) "
                  f"{'identical' if same_log else 'DIFFERENT'}; model {n - len(bad)}/{n} arrays identical; "
                  f"trit states {len(ref_st) - len(bad_st)}/{len(ref_st)} identical")
            if not same_log:
                print("ref:\n" + ref_log + mode + ":\n" + log)
            if bad or bad_st:
                print("differences:", bad[:10], bad_st[:10])
            ok &= same_log and not bad and not bad_st
    print(ref_log, end="")
    print("RESULT:", "bit-exact" if ok else "MISMATCH")
    return 0 if ok else 1


def summarize(steps, evals, train_ns, wall):
    toks = sum(s["tokens"] for s in steps)
    return dict(
        steps=len(steps), tokens=toks, train_s=train_ns / 1e9 if train_ns else None, wall_s=wall,
        tokens_per_s=toks / (train_ns / 1e9) if train_ns else None,
        first_train_loss=steps[0]["loss_sum"] / steps[0]["tokens"] / 65536 if steps else None,
        last_train_loss=float(np.mean([s["loss_sum"] / s["tokens"] / 65536 for s in steps[-20:]])) if steps else None,
        saturations=sum(s["sat"] for s in steps), flips=sum(s["flips"] for s in steps),
        val=[dict(step=e["t"], val_loss=e["loss_sum"] / e["tokens"] / 65536, scales_at_min=e.get("scales_at_min"),
                  max_flips=e.get("max_flips"), max_flips_t=e.get("max_flips_t")) for e in evals])


def model_dims(a):
    """The preset's dims, or phase2/max_model.py's family(d) with --family d, then --dim/--layers/--heads/--ffn."""
    c = dict(I.PRESETS[a.preset])
    if getattr(a, "family", None):
        from phase2.max_model import family

        c = family(a.family)
    for k, v in (("dim", "dim"), ("n_layers", "layers"), ("n_heads", "heads"), ("ffn_dim", "ffn")):
        if getattr(a, v, None):
            c[k] = getattr(a, v)
    return c


def cmd_train(a):
    c = model_dims(a)
    m = I.init_model(a.vocab, c["dim"], c["n_layers"], c["n_heads"], c["ffn_dim"], a.seed)
    hp = S.HP(B=a.batch, T=a.seq, steps=a.steps, warmup=a.warmup, seed=a.seed + 1, eval_every=a.eval_every,
              eval_windows=a.eval_windows, lr_embed=a.lr_embed, lr_gain=a.lr_gain, lr_scale=a.lr_scale,
              err_dw=a.err_dw, params=a.params, lr=a.lr, nolag=a.nolag, clip=a.clip, scale_group=a.scale_group,
              scale_min=a.scale_min, acc_frac=a.acc_frac, eta=a.eta, gamma=a.tgamma)
    out = prepare(RUNS / a.name, m, hp)
    (out / "config.json").write_text(json.dumps(dict(vars(a), dims=c, hp=vars(hp)), indent=2, default=str))
    env = dict(os.environ, TERN_DEVICE=a.device) if a.device else None
    load0, t0, rusage = os.getloadavg(), time.time(), {}
    log = run_tern(out, a.data / "train.bin", a.data / "valid.bin", "compiled", timeout=a.timeout, env=env,
                   rusage=rusage)
    steps, evals, train_ns = parse_log(log)
    summary = summarize(steps, evals, train_ns, time.time() - t0)
    n_params = sum(int(np.asarray(v).size) for k, v in m.items()  # as tern/intref_init.py counts
                   if k.endswith((".codes", "embed.q", "norm")) or "_norm" in k or "subln" in k)
    summary.update(n_params=n_params, dims=c, device=a.device or os.environ.get("TERN_DEVICE", "cpu"), load_start=load0,
                   load_end=os.getloadavg(), **rusage)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    for e in summary["val"]:
        print(f"step {e['step']:5d} | val {e['val_loss']:.4f}")
    print(json.dumps({k: v for k, v in summary.items() if k != "val"}, indent=1))
    return 0


def cmd_mlx(a):
    """phase2's fused latent-free trainer (trit2 accumulator, AdamW float params, f32) on the same
    preset, batches (the integer trainer's LCG starts) and validation windows."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from phase0 import optim
    from phase0.model import PRESETS, ModelConfig, loss_fn
    from phase2.fused import make_model, setup

    if a.cpu:
        mx.set_default_device(mx.cpu)
    cfg = ModelConfig(**PRESETS[a.preset], vocab_size=a.vocab, ternary=True, latent_free=True,
                      compute_dtype="float32")
    if a.init == "int":  # the integer trainer's init model (tern/intref_init.py), dequantized
        from mlx.utils import tree_unflatten

        from phase2.grad_compare import mlx_model
        from tern import intref as R

        c = I.PRESETS[a.preset]
        M = R.IntModel(I.init_model(a.vocab, c["dim"], c["n_layers"], c["n_heads"], c["ffn_dim"], a.seed))
        model = mlx_model(M, a.preset, a.vocab)
        model.update(tree_unflatten([(k, w.astype(mx.int8)) for k, w in model.ternary_weights().items()]))
        mx.eval(model.parameters())
    else:
        model = make_model(cfg, a.seed)
    total, warmup = a.steps, a.warmup
    if a.fparams == "adamw":
        step_fn, state, lf, _ = setup(model, acc="trit2", gamma=optim.cosine(a.gamma, total, warmup), tau=0.05,
                                      beta=0.99, lr=optim.cosine(a.lr, total, warmup), wd=0.1,
                                      err_dw=a.err, err_dx=a.err)
    else:  # phase2/train_intparams.py's simulation of the integer SR rule (float arithmetic)
        from phase2 import train_intparams as TI

        ns = argparse.Namespace(gamma=a.gamma, tau=0.05, beta=0.99, lr=a.lr, wd=0.1, embed_rule="sr", small_rule="sr",
                                embed_bits=8, embed_norm="row", exact=False, seed=a.seed, ef_gamma=0.0,
                                lion_mult=1.0, mom_q=0.5, beta1=0.9, beta2=0.99)
        sr_step, state, lf, _, _, _ = TI.setup(model, ns, total, warmup)
        ctx = next(iter(lf.layers.values()))._ctx
        ctx["err_dw"], ctx["err_dx"] = a.err, a.err
        step_fn = lambda x, y, t: sr_step(x, y, t)[0]  # noqa: E731
    mx.eval(state)
    tok = np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")
    val = np.memmap(DATA / "valid.bin", dtype=np.uint16, mode="r")
    lcg, n = S.HP(seed=a.seed + 1).data_seed, len(tok) - a.seq - 1
    vw = np.stack([np.asarray(val[j * a.seq: j * a.seq + a.seq + 1], np.int32) for j in range(a.eval_windows)])

    def evaluate():
        ls = [loss_fn(model, mx.array(vw[b:b + a.batch, :-1]), mx.array(vw[b:b + a.batch, 1:])).item()
              for b in range(0, a.eval_windows, a.batch)]
        return float(np.mean(ls))

    out = RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    evals, losses = [dict(step=0, val_loss=evaluate())], []
    print(f"step     0 | val {evals[0]['val_loss']:.4f}", flush=True)
    count = mx.zeros((), mx.float32)
    t_train = 0.0
    for t in range(1, total + 1):
        rows = []
        for _ in range(a.batch):
            lcg = S.lcg(lcg)
            rows.append(np.asarray(tok[lcg % n: lcg % n + a.seq + 1], np.int32))
        w = np.stack(rows)
        t0 = time.perf_counter()
        count = count + 1
        loss = step_fn(mx.array(w[:, :-1]), mx.array(w[:, 1:]), count)
        mx.eval(loss, state)
        t_train += time.perf_counter() - t0
        losses.append(loss.item())
        if t % a.eval_every == 0 or t == total:
            evals.append(dict(step=t, val_loss=evaluate()))
            print(f"step {t:5d} | val {evals[-1]['val_loss']:.4f} | train {np.mean(losses[-20:]):.4f}", flush=True)
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    scales = {k: float(v.item()) for k, v in tree_flatten(model.parameters()) if k.endswith(".scale")}
    print("scales:", " ".join(f"{k.split('.')[1]}.{k.split('.')[-2]}={v:.5f}" for k, v in scales.items()), flush=True)
    summary = dict(steps=total, tokens=total * a.batch * a.seq, train_s=t_train, scales=scales,
                   tokens_per_s=total * a.batch * a.seq / t_train, n_params=n_params, val=evals,
                   last_train_loss=float(np.mean(losses[-20:])), device="cpu" if a.cpu else "gpu",
                   finite=all(math.isfinite(s) for s in losses))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return 0


def cmd_generate(a):
    """Greedy generation (20 tokens) from a trained checkpoint with examples/forward_int.tern (compiled)."""
    from tokenizers import Tokenizer

    from tern.compiler import build as tern_build

    tok = Tokenizer.from_file(str(DATA / "tokenizer.json"))
    out = RUNS / a.name
    src = ROOT / "examples" / "forward_int.tern"
    exe = out / "forward_int"
    tern_build(src.read_text(), str(exe), str(src))
    model = out / "model_out.npz"
    for i, prompt in enumerate(a.prompts):
        ids = tok.encode(prompt).ids
        np.save(out / f"prompt{i}.npy", np.array(ids, np.int64))
        r = subprocess.run(["perl", "-e", "alarm 600; exec @ARGV", str(exe), str(model), str(out / f"prompt{i}.npy"),
                            str(out / f"gen{i}.npy"), str(out / f"gen_logits{i}.npy")], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr)
        gen = np.load(out / f"gen{i}.npy").tolist()
        print(f"{prompt!r} -> {tok.decode(gen)!r}")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("exact")
    e.add_argument("--steps", type=int, default=3)
    e.add_argument("--batch", type=int, default=2)
    e.add_argument("--seq", type=int, default=32)
    e.add_argument("--vocab", type=int, default=8192)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--modes", default="interp,compiled")
    e.add_argument("--threads", default="", help="compiled runs with these TERN_THREADS values, e.g. 1,4")
    e.add_argument("--train")
    e.add_argument("--valid")
    e.add_argument("--name", default="int-exact")
    e.add_argument("--err-dw", type=int, default=0, help="0: int8 dW errors (default), 1: ternary")
    e.add_argument("--devices", default="", help="compiled runs with these TERN_DEVICE values, e.g. cpu,gpu,auto")
    e.add_argument("--acc-frac", type=int, default=0, help="trit accumulators' fractional bits (0: whole levels)")
    for name in ("train", "mlx"):
        q = sub.add_parser(name)
        q.add_argument("--preset", default="smoke", choices=I.PRESETS)
        q.add_argument("--vocab", type=int, default=8192)
        q.add_argument("--steps", type=int, default=2000)
        q.add_argument("--warmup", type=int, default=100)
        q.add_argument("--batch", type=int, default=16)
        q.add_argument("--seq", type=int, default=256)
        q.add_argument("--eval-every", type=int, default=100)
        q.add_argument("--eval-windows", type=int, default=64)
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--name", required=True)
    t = sub.choices["train"]
    t.add_argument("--lr-embed", type=int, default=S.HP.lr_embed)
    t.add_argument("--lr-gain", type=int, default=S.HP.lr_gain)
    t.add_argument("--lr-scale", type=int, default=S.HP.lr_scale)
    t.add_argument("--params", type=int, default=S.HP.params, help="0: integer SR (default), 1: sign-SGD placeholder")
    t.add_argument("--lr", type=int, default=S.HP.lr, help="integer SR step size, Q32")
    t.add_argument("--nolag", type=int, default=S.HP.nolag, help="SR normalizer: 1 no lag (default), 0 one-step lag")
    t.add_argument("--clip", type=int, default=S.HP.clip, help="1: global gradient-norm clipping (default)")
    t.add_argument("--scale-group", type=int, default=S.HP.scale_group,
                   help="1: one normalizer for all BitLinear scales, dL/dscale (default); 0: per tensor")
    t.add_argument("--scale-min", type=int, default=S.HP.scale_min, help="floor of the BitLinear scales, Q24")
    t.add_argument("--data", type=Path, default=DATA, help="directory with train.bin / valid.bin (default data/)")
    t.add_argument("--eta", type=int, default=S.HP.eta, help="trit update pressure gain, Q16")
    t.add_argument("--tgamma", type=int, default=S.HP.gamma, help="trit accumulator decay, Q16")
    t.add_argument("--acc-frac", type=int, default=S.HP.acc_frac,
                   help="trit accumulators' fractional bits (docs/integer_update.md \"Finer accumulators\")")
    t.add_argument("--timeout", type=int, default=10800)
    t.add_argument("--family", type=int, help="phase2/max_model.py's family(d): n_layers = n_heads = d/64, ffn 8d/3")
    t.add_argument("--dim", type=int)
    t.add_argument("--layers", type=int)
    t.add_argument("--heads", type=int)
    t.add_argument("--ffn", type=int)
    t.add_argument("--device", help="TERN_DEVICE for the run (cpu, gpu, auto)")
    t.add_argument("--err-dw", type=int, default=0, help="0: int8 dW errors (default), 1: ternary")
    x = sub.choices["mlx"]
    x.add_argument("--gamma", type=float, default=3e-3)
    x.add_argument("--lr", type=float, default=1.5e-3)
    x.add_argument("--cpu", action="store_true")
    x.add_argument("--init", default="mlx", choices=["mlx", "int"], help="MLX's own init, or the integer init model")
    x.add_argument("--err", default="float", choices=["float", "int8"], help="stochastic int8 errors for dW and dx")
    x.add_argument("--fparams", default="adamw", choices=["adamw", "sr"], help="float params: AdamW, or the SR simulation")
    g = sub.add_parser("generate")
    g.add_argument("--name", required=True)
    g.add_argument("prompts", nargs="*", default=["Once upon a time, there was a little", "Tom and Lily went to the"])
    a = p.parse_args()
    return {"exact": cmd_exact, "train": cmd_train, "mlx": cmd_mlx, "generate": cmd_generate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
