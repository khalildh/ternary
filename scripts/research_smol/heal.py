"""Stage 2: heal a converted SmolLM2-135M by quantization-aware continued training (MLX, the float QAT proxy).

    uv run python scripts/research_smol/heal.py RUN --variant ours_full --tokens 20e6 --lr 3e-4 [--kl 1.0]

The forward is smol.forward with the variant's fake quantizers (straight-through backward) over float32 masters
initialized from SmolLM2's weights; AdamW (b 0.9 / 0.95, wd 0), global clip 1.0, linear warmup then cosine to
10 %. Loss: next-token CE on data/smol-heal/train.bin (prep_data.py), plus --kl x KL(teacher || student) with the
float SmolLM2 as teacher (computed on the fly). Every --eval-every tokens: bits per byte on the 64 modelbench
windows of data/mix-next/valid.bin (the stage-1 eval set; disjoint from the training text). Checkpoints in
runs/smol/RUN/ (masters + optimizer state; a rerun resumes). Log: runs/smol/RUN/log.jsonl.

Run it under scripts/research_smol/memguard.sh (the memory watchdog); MLX is capped (--mem-gb)."""

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

sys.path.insert(0, str(Path(__file__).parent))
import smol  # noqa: E402

TRAIN = smol.ROOT / "data" / "smol-heal" / "train.bin"


def batch_at(data, step, B, T, seed):
    rng = np.random.default_rng((seed, step))
    starts = rng.integers(0, len(data) - T - 1, size=B)
    return np.stack([data[s: s + T + 1] for s in starts]).astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--variant", default="ours_full")
    ap.add_argument("--tokens", type=float, default=20e6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=float, default=0.02, help="share of the steps")
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--kl", type=float, default=0.0, help="weight of KL(float teacher || student)")
    ap.add_argument("--ce", type=float, default=1.0, help="weight of the CE")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"], help="compute dtype")
    ap.add_argument("--eval-every", type=float, default=2e6)
    ap.add_argument("--ckpt-every", type=float, default=10e6)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps this session (tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--init", default="", help="masters from this safetensors (init.py --save), else SmolLM2's")
    ap.add_argument("--rot", action="store_true", help="the rotated forward (the --init must be rotate_weights')")
    ap.add_argument("--mem-gb", type=float, default=9.0)
    a = ap.parse_args()
    smol.setup_memory(a.mem_gb, 1.5)

    out = smol.RUNS / "smol" / a.run
    out.mkdir(parents=True, exist_ok=True)
    cfg = smol.load_config()
    qc = smol.replace(smol.VARIANTS[a.variant], rot=a.rot)
    cdt = mx.bfloat16 if a.dtype == "bfloat16" else mx.float32
    W0 = smol.load_weights()
    if a.init == "rotfloat":     # SmolLM2's float weights in the rotated basis (the same function)
        Wi = smol.rotate_weights(W0, cfg)
    elif a.init:
        Wi = {k: v.astype(mx.float32) for k, v in mx.load(a.init).items()}
    else:
        Wi = W0
    params = {k.replace(".", "/"): v for k, v in Wi.items()}  # flat names (mlx trees split on ".")
    teacher = None
    if a.kl > 0:
        teacher = smol.quantize_weights({k: v.astype(cdt) for k, v in W0.items()}, smol.VARIANTS["float"], cfg)
    del W0

    tokens_per_step = a.batch * a.seq * a.accum
    total_steps = int(a.tokens // tokens_per_step)
    warm = max(int(total_steps * a.warmup), 20)

    def lr_at(s):
        if s < warm:
            return a.lr * (s + 1) / warm
        p = (s - warm) / max(total_steps - warm, 1)
        return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))

    opt = optim.AdamW(learning_rate=a.lr, betas=[0.9, 0.95], eps=1e-8, weight_decay=a.wd)
    step = 0
    st = out / "state.json"
    if st.exists():
        s = json.loads(st.read_text())
        step = s["step"]
        params = dict(mx.load(str(out / "params.safetensors")))
        ostate = dict(mx.load(str(out / "opt.safetensors")))
        opt.state = tree_unflatten(list(ostate.items()))
        print(f"resumed at step {step}", flush=True)
    else:
        opt.init(params)

    def unflat(p):
        return {k.replace("/", "."): v for k, v in p.items()}

    def loss_fn(p, x, y, tch):
        W = unflat(p)
        Q = smol.quantize_weights(W, qc, cfg)
        Q = {k: v.astype(cdt) for k, v in Q.items()}
        h = smol.forward(Q, x, qc, cfg, return_hidden=True)
        logits = (h @ Q["E"].T).astype(mx.float32)
        lse = mx.logsumexp(logits, axis=-1)
        ce = mx.mean(lse - mx.take_along_axis(logits, y[..., None], axis=-1)[..., 0])
        loss = a.ce * ce
        kl = mx.array(0.0)
        if tch:
            ht = mx.stop_gradient(smol.forward(tch, x, smol.VARIANTS["float"], cfg, return_hidden=True))
            lt = (ht @ tch["E"].T).astype(mx.float32)
            lpt = lt - mx.logsumexp(lt, axis=-1, keepdims=True)
            kl = mx.mean(mx.sum(mx.exp(lpt) * (lpt - (logits - lse[..., None])), axis=-1))
            loss = loss + a.kl * kl
        return loss, (ce, kl)

    vg = mx.value_and_grad(loss_fn)
    if a.compile:
        vg = mx.compile(vg)

    def train_step(p, x, y):
        (loss, (ce, kl)), g = vg(p, x, y, teacher or {})
        return loss, ce, kl, g

    data = np.memmap(TRAIN, dtype=np.uint16, mode="r")
    ev = pickle.loads((smol.RUNS / "smol" / "eval_mixnext_256.pkl").read_bytes())
    ev64 = ev[:64]
    log = open(out / "log.jsonl", "a")

    def evaluate(final=False):
        W = unflat(params)
        Q = smol.quantize_weights(W, qc, cfg)
        mx.eval(Q)
        r = smol.eval_bpb(Q, qc, cfg, ev if final else ev64)
        r.pop("per_window_bpb")
        rec = {"eval": True, "step": step, "tokens": step * tokens_per_step, "windows": len(ev if final else ev64),
               "bpb": r["bpb"], "nll_tok": r["nll_tok"]}
        if final:
            rec["bpb64"] = smol.eval_bpb(Q, qc, cfg, ev64)["bpb"]
            rec["tasks"] = smol.eval_tasks(Q, qc, cfg)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps({k: v for k, v in rec.items() if k != "tasks"}), flush=True)
        if final:
            print({k: (round(v["acc"] * 100, 1), round(v["acc_norm"] * 100, 1)) for k, v in rec["tasks"].items()})
        del Q
        mx.clear_cache()

    def save():
        mx.save_safetensors(str(out / "params.safetensors"), params)
        mx.save_safetensors(str(out / "opt.safetensors"), dict(tree_flatten(opt.state)))
        st.write_text(json.dumps({"step": step, "tokens": step * tokens_per_step, "args": vars(a)}))

    if step == 0:
        (out / "args.json").write_text(json.dumps(vars(a), indent=1))
        evaluate()
    eval_steps = max(int(a.eval_every // tokens_per_step), 1)
    ckpt_steps = max(int(a.ckpt_every // tokens_per_step), 1)
    t0 = time.time()
    n0 = step
    session = 0
    while step < total_steps:
        opt.learning_rate = lr_at(step)
        gsum = None
        tl = tce = tkl = 0.0
        for k in range(a.accum):
            b = batch_at(data, step * a.accum + k, a.batch, a.seq, a.seed)
            x, y = mx.array(b[:, :-1]), mx.array(b[:, 1:])
            loss, ce, kl, g = train_step(params, x, y)
            gsum = g if gsum is None else {n: gsum[n] + g[n] for n in g}
            mx.eval(loss, ce, kl, gsum)
            tl += loss.item() / a.accum
            tce += ce.item() / a.accum
            tkl += kl.item() / a.accum
        if a.accum > 1:
            gsum = {n: v / a.accum for n, v in gsum.items()}
        gsum, gnorm = optim.clip_grad_norm(gsum, 1.0)
        params = opt.apply_gradients(gsum, params)
        mx.eval(params, opt.state)
        step += 1
        session += 1
        if step % 20 == 0 or step == total_steps or session <= 3 or (a.max_steps and session % 10 == 0):
            dt = time.time() - t0
            rec = {"step": step, "tokens": step * tokens_per_step, "loss": tl, "ce": tce, "kl": tkl,
                   "gnorm": gnorm.item(), "lr": lr_at(step - 1), "tok_s": (step - n0) * tokens_per_step / dt,
                   "peak_gb": mx.get_peak_memory() / 2**30}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
        if step % eval_steps == 0 and step < total_steps:
            evaluate()
        if step % ckpt_steps == 0 or step == total_steps:
            save()
        if a.max_steps and session >= a.max_steps:
            print(smol.mem_report("test"), flush=True)
            return
    evaluate(final=True)
    save()


if __name__ == "__main__":
    main()
