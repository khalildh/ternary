"""Ternary-Bonsai-2.5-27B (PrismML, Qwen3.8-27B made ternary; MLX 2-bit pack) on next6's windows.

The pack carries its own loader (`runtime/`: packed 2-bit layers whose inputs are rotated online by a signed
Walsh-Hadamard transform over blocks of 1024) on pinned mlx / mlx-lm / mlx-vlm / transformers, so this runs in the
pack's own environment, not the repo's:

    cd data/bonsai && uv venv --python 3.12 venv-25 && VIRTUAL_ENV=$PWD/venv-25 uv pip install \\
        mlx==0.32.0 mlx-lm==0.31.3 mlx-vlm==0.6.3 transformers==5.5.0 "numpy>=2.0" "tokenizers>=0.21" jinja2 pillow
    data/bonsai/venv-25/bin/python scripts/research_bonsai/bonsai25.py sample
    data/bonsai/venv-25/bin/python scripts/research_bonsai/bonsai25.py eval [--windows 64] [--act8]

Python, not tern: MLX evaluation of a pack whose loader is Python. The evaluation text is bonsai.py's (next6's
modelbench windows re-tokenized, bits per byte over the same 70,158 bytes). Each window runs alone through the pack's
own text path (a fresh cache, positions from 0, as quickstart.py's generation does), so there is no padding; the
vision tower is not loaded.

--act8 adds our int8 per-token absmax activations at every packed matrix's input, after its rotation (the arrangement
of smol.py's rotated variants), and reports KL / top-1 against the pack as released.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["PRISM_SHARE_HADAMARD"] = "0"   # every packed layer rotates its own input (the hook below needs that)

import mlx.core as mx  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bonsai  # noqa: E402  (the evaluation windows; its imports need only mlx, numpy, tokenizers)
from ternary.paths import DATA, RUNS  # noqa: E402

PACK = DATA / "bonsai" / "Ternary-Bonsai-2.5-27B-mlx-2bit"
sys.path.insert(0, str(PACK / "runtime"))
import runtime  # noqa: E402  (the pack's loader, read before use: plain MLX, no I/O beyond the pack)

ACT8 = {"on": False}
_orig_call = runtime.Packed.__call__


def _act8(x):
    xf = x.astype(mx.float32)
    s = mx.maximum(mx.max(mx.abs(xf), axis=-1, keepdims=True), 1e-12) / 127.0
    return (mx.round(xf / s) * s).astype(x.dtype)


def packed_call(self, x):
    """runtime.Packed.__call__ with sharing off, and our int8 activations after the rotation when ACT8 is on."""
    if self.embedding or not ACT8["on"]:
        return _orig_call(self, x)
    if self.block:
        x = runtime.fwht(x, self.block, self.signs)
    x = _act8(x)
    return mx.quantized_matmul(x, self.weight, self.scales, self.biases, transpose=True, group_size=128, bits=2)


runtime.Packed.__call__ = packed_call


def load():
    """The language model alone (no vision tower: 7.1 of the file's 8.0 GB): artifact.load_model's text-only path
    (mlx-lm's qwen3_5 TextModel with the pack's Packed layers) on the file's language_model.* tensors, floats cast to
    float16 as vision_artifact.load_vl_model does (the pack's activations are float16)."""
    from mlx.utils import tree_map
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs
    config = json.loads((PACK / "config.json").read_text())
    assert config.get("model_type") == "prism_hadamard_qwen35", config.get("model_type")
    model = TextModel(TextModelArgs.from_dict(config["text_config"]))
    pre = "language_model."
    weights = {k[len(pre):]: v for k, v in mx.load(str(PACK / "model.safetensors")).items() if k.startswith(pre)}
    for record in config["modules"]:
        path = record["path"]
        parts = path.split(".")
        parent = model
        for part in parts[:-1]:
            parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
        arrays = [weights[path + "." + sfx] for sfx in ("weight", "scales", "biases")]
        signs = weights.get(path + ".signs")
        assert record["dtype"] == "float16" and (not record["block"] or signs is not None), path
        setattr(parent, parts[-1], runtime.Packed(arrays, record["block"], signs, record["embedding"], mx.float16))
    model.load_weights(list(weights.items()), strict=True)
    model.update(tree_map(lambda v: v.astype(mx.float16) if mx.issubdtype(v.dtype, mx.floating) else v,
                          model.parameters()))
    model.eval()
    mx.eval(model.parameters())
    return model, config


def window_logprobs(model, ids):
    """log-softmax (float32) of every position of one sequence through the pack's text path (quickstart.py's
    generate_text: model.model with a fresh cache, then lm_head)."""
    h = model.model(mx.array([ids]), cache=model.make_cache())
    lg = model.lm_head(h)[0].astype(mx.float32)
    return lg - mx.logsumexp(lg, axis=-1, keepdims=True)


def sample():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(PACK / "tokenizer.json"))
    model, _ = load()
    for p in ["The capital of France is", "def fibonacci(n):\n    if n < 2:\n        return n\n",
              "Once upon a time, there was a little girl named Lily. She loved to play outside in the"]:
        ids = tok.encode(p, add_special_tokens=False).ids
        gen = []
        for _ in range(12):
            lp = window_logprobs(model, ids + gen)
            gen.append(int(mx.argmax(lp[-1]).item()))
        print(repr(p[-40:]), "->", repr(tok.decode(gen)))


def evaluate(n_windows, act8):
    bonsai.MODEL_DIR = PACK    # bonsai.build_eval re-tokenizes with MODEL_DIR's tokenizer.json
    ev = bonsai.build_eval(n_windows)
    print(f"{len(ev)} windows, {sum(len(t) for _, t, _ in ev)} scored tokens, {sum(b for _, _, b in ev)} bytes",
          flush=True)
    model, _ = load()
    names = ["float"] + (["act8"] if act8 else [])
    res = {n: {"nll": 0.0, "kl": 0.0, "agree": 0.0} for n in names}
    ntok = nbytes = 0
    t0 = time.time()
    for i, (c, t, b) in enumerate(ev):
        ids = c + t
        tgt = mx.array(t)
        sl = slice(len(c) - 1, len(ids) - 1)
        ACT8["on"] = False
        lf = window_logprobs(model, ids)[sl]
        mx.eval(lf)
        for n in names:
            if n == "float":
                lv = lf
            else:
                ACT8["on"] = True
                lv = window_logprobs(model, ids)[sl]
                ACT8["on"] = False
            nll = -mx.sum(mx.take_along_axis(lv, tgt[:, None], axis=-1))
            kl = mx.sum(mx.exp(lf) * (lf - lv))
            ag = mx.sum(mx.argmax(lv, axis=-1) == mx.argmax(lf, axis=-1))
            mx.eval(nll, kl, ag)
            res[n]["nll"] += nll.item()
            res[n]["kl"] += kl.item()
            res[n]["agree"] += ag.item()
        ntok += len(t)
        nbytes += b
        if (i + 1) % 8 == 0 or i + 1 == len(ev):
            print(f"  windows {i + 1}/{len(ev)}  {time.time() - t0:.0f}s  peak {mx.get_peak_memory() / 2**30:.1f} GB  "
                  + "  ".join(f"{n} {res[n]['nll'] / math.log(2) / nbytes:.4f}" for n in names), flush=True)
    out = {n: {"bpb": r["nll"] / math.log(2) / nbytes, "nll_tok": r["nll"] / ntok, "kl_tok": r["kl"] / ntok,
               "top1_agree": r["agree"] / ntok, "tokens": ntok, "bytes": nbytes} for n, r in res.items()}
    d = RUNS / "bonsai"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"eval25_w{n_windows}_{int(time.time())}.json"
    path.write_text(json.dumps({"model": PACK.name, "windows": n_windows, "lm": out}, indent=1))
    print(f"\n{'variant':10s} {'bpb':>7s} {'KL/tok':>8s} {'top1':>6s}")
    for n, r in out.items():
        print(f"{n:10s} {r['bpb']:7.4f} {r['kl_tok']:8.4f} {r['top1_agree']:6.3f}")
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "eval"])
    ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--act8", action="store_true")
    ap.add_argument("--mem", type=float, default=14.0)
    a = ap.parse_args()
    mx.set_memory_limit(int(a.mem * 2**30))
    mx.set_cache_limit(int(1.0 * 2**30))
    if a.cmd == "sample":
        sample()
    else:
        evaluate(a.windows, a.act8)


if __name__ == "__main__":
    main()
