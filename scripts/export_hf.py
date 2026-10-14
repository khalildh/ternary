"""Build a Hugging Face model folder from an integer hybrid checkpoint (examples/hybrid_int_train.tern's step_NNNNN).

    uv run python scripts/export_hf.py runs/RUN/step_NNNNN build/hf-release [--check 8]

Writes (nothing is uploaded):
    model.safetensors        the inference state, integers exactly as the forward reads them: per matrix the int8
                             copy W8 = rshr(P, 8) of the int16 master and the int64 Q32 row scale, int32 Q16 gains
    model_float.safetensors  the same weights as float32 reals (W8 e / 2^32, gain / 2^16): for porting, not bit-exact
    config.json, tokenizer.json, inthybrid.py + generate.py (numpy-only decoder), requirements.txt, README.md
--check K compares the folder's decoder with tern/intref_hybrid_decode.py on the first K tokens of data/valid.bin.
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tern import intref_hybrid as IH  # noqa: E402
from tern import intref_hybrid_decode as HD  # noqa: E402

PKG = os.path.join(ROOT, "scripts", "hf_release")
DT = {np.dtype(np.int8): "I8", np.dtype(np.int16): "I16", np.dtype(np.int32): "I32", np.dtype(np.int64): "I64",
      np.dtype(np.float32): "F32"}


def save_safetensors(path, tensors, meta=None):
    """The safetensors format: u64 header length, JSON header (8-byte aligned), little-endian raw data."""
    hdr, off = {}, 0
    arrs = []
    for name, a in tensors.items():
        a = np.ascontiguousarray(a)
        b = a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()
        hdr[name] = {"dtype": DT[a.dtype], "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        arrs.append(b)
    if meta:
        hdr["__metadata__"] = {k: str(v) for k, v in meta.items()}
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(len(h).to_bytes(8, "little"))
        f.write(h)
        for b in arrs:
            f.write(b)


def fits(a, dt):
    i = np.iinfo(dt)
    return int(a.min()) >= i.min and int(a.max()) <= i.max


def tensors_of(cfg, par):
    """(integer tensors, float tensors) under the release's names."""
    ints, flts = {}, {}

    def mat(name, src):
        W8 = IH.w8(par[src])
        e = par[src + ".e"].astype(np.int64)
        assert np.abs(W8).max() <= 127 and (e > 0).all() and (e < IH.E_MAX).all()
        ints[name + ".weight"] = W8.astype(np.int8)
        ints[name + ".scale"] = e
        flts[name + ".weight"] = (W8 * (e[:, None] / 2.0**32)).astype(np.float32)

    def gain(name, src):
        g = par[src]
        assert fits(g, np.int32)
        ints[name + ".gain"] = g.astype(np.int32)
        flts[name + ".gain"] = (g / 65536.0).astype(np.float32)

    mat("embed", "E")
    for l in range(cfg.NL):
        p = f"layers.{l}."
        gain(p + "attn_norm", f"{l}.ga")
        mat(p + "attn.qkv", f"{l}.qkv")
        mat(p + "attn.o", f"{l}.o")
        gain(p + "ffn_norm", f"{l}.gm")
        mat(p + "ffn.xy", f"{l}.xy")
        mat(p + "ffn.cube", f"{l}.C")
    gain("final_norm", "gf")
    return ints, flts


def load_cfg(ckpt):
    """RUN/cfg.npy without intref_hybrid.Cfg's size asserts (its bounds were written for d <= 512; the tern
    trainer and decoder compute wider models in int64, and --check compares the result)."""
    v = [int(x) for x in np.load(os.path.join(os.path.dirname(os.path.abspath(ckpt)), "cfg.npy"))]
    c = IH.Cfg.__new__(IH.Cfg)
    c.V, c.D, c.NL, c.H, c.F, c.KVQ, c.B, c.T = v[:8]
    c.CQ = v[8] if len(v) > 8 else 127
    if c.CQ != 127:
        raise SystemExit(f"codes with {c.CQ} levels (cfg codeq): inthybrid.py implements 127 only")
    c.N, c.DH = c.B * c.T, c.D // c.H
    return c


def config_of(cfg, n_params, extra):
    c = {
        "model_type": "inthybrid",
        "architectures": ["IntHybridLM"],
        "vocab_size": cfg.V, "d_model": cfg.D, "n_layers": cfg.NL, "n_heads": cfg.H, "head_dim": cfg.DH,
        "ffn_code_dim": cfg.F, "kv_levels": cfg.KVQ, "context_length": cfg.T,
        "rope_base": 10000, "rope_style": "rotate halves (MLX nn.RoPE, traditional=False)",
        "rms_norm_eps": 1e-5, "code_l2norm_eps": 1e-6, "tie_word_embeddings": True,
        "bos_token_id": 0, "eos_token_id": 0, "n_params": n_params,
        "formats": {
            "weights": "int8 W8 (|W8| <= 127) + per-row int64 scale e (Q32): real = W8 * e / 2^32; one row per "
                       "output feature (the cube stored transposed: (d_model, ffn_code_dim^2))",
            "gains": "int32 Q16 (real = g / 65536)",
            "residual": "int32 Q16", "q_k_v": "int32 Q12, clamped to +-(2^20 - 1)",
            "kv_cache": f"per layer, position and head: levels -{cfg.KVQ}..{cfg.KVQ} (int8) and one int32 Q12 scale",
            "attention_probs": "Q15, integer softmax", "logits": "int32 Q16",
            "spec": "inthybrid.py (module docstring)",
        },
        "layout": {
            "attn.qkv.weight": "rows [0, D) q, [D, 2D) k, [2D, 3D) v",
            "ffn.xy.weight": "rows [0, F) the x code, [F, 2F) the y code",
            "ffn.cube.weight": "(D, F^2): column i*F + j multiplies x_i * y_j; out = sqrt(D) * (x (x) y) @ C^T",
        },
    }
    c.update(extra)
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "data", "tokenizer.json"))
    ap.add_argument("--check", type=int, default=0, help="compare K tokens of data/valid.bin with tern's reference")
    ap.add_argument("--readme", default=os.path.join(PKG, "README.md"))
    a = ap.parse_args()

    cfg, par = HD.load_params(a.ckpt, load_cfg(a.ckpt))
    os.makedirs(a.out, exist_ok=True)
    ints, flts = tensors_of(cfg, par)
    n_params = int(sum(v.size for k, v in flts.items()))
    meta = {"format": "pt", "model": "inthybrid", "kv_levels": cfg.KVQ}
    save_safetensors(os.path.join(a.out, "model.safetensors"), ints, meta)
    save_safetensors(os.path.join(a.out, "model_float.safetensors"), flts,
                     dict(meta, note="dequantized reals; NOT bit-exact with the integer model"))
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(config_of(cfg, n_params, {}), f, indent=2)
        f.write("\n")
    shutil.copy(a.tokenizer, os.path.join(a.out, "tokenizer.json"))
    for fn in ("inthybrid.py", "generate.py"):
        shutil.copy(os.path.join(PKG, fn), os.path.join(a.out, fn))
    if os.path.exists(a.readme):
        shutil.copy(a.readme, os.path.join(a.out, "README.md"))
    with open(os.path.join(a.out, "requirements.txt"), "w") as f:
        f.write("numpy\ntokenizers  # text in / out only\n")
    print(f"{a.out}: {n_params} parameters, {len(ints)} integer tensors")

    if a.check:
        sys.dont_write_bytecode = True
        sys.path.insert(0, a.out)
        import inthybrid as PK
        tok = np.fromfile(os.path.join(ROOT, "data", "valid.bin"), dtype=np.uint16)[:a.check].astype(np.int64)
        mine = PK.window_logits(PK.Model(a.out), tok)
        dec = HD.Decoder(cfg, par, rows=1, tmax=len(tok))
        ref = np.stack([dec.step([t])[0] for t in tok])
        ok = np.array_equal(mine, ref)
        print(f"check: {len(tok)} tokens, package == tern/intref_hybrid_decode.py: {ok}")
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
