"""The SigLIP (2) vision tower in MLX, for the image features of phase0/vlm_data.py: HF transformers'
SiglipVisionTransformer (patch embedding, learned positions, pre-norm encoder layers, post_layernorm; the attention-
pooling head is not used), loaded from a model.safetensors (google/siglip2-base-patch16-256 and the like). The
preprocessing is SiglipImageProcessor's: RGB, resized to the model's size (PIL, its `resample`), x / 255, (x - mean) /
std. tests/test_vlm.py compares the features with transformers' when torch is installed.

    m = load("data/vlm/encoder"); f = m(images(["a.jpg"], m.size))   # (1, 256, 768) float32
"""

import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np


def gelu_tanh(x):
    return 0.5 * x * (1 + mx.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x * x * x)))


def layer_norm(x, w, b, eps):
    return mx.fast.layer_norm(x, w, b, eps)


class Tower:
    def __init__(self, w, cfg, pre, dtype=mx.float32):
        v = cfg.get("vision_config", cfg)
        self.d = v.get("hidden_size", 768)
        self.heads = v.get("num_attention_heads", 12)
        self.layers = v.get("num_hidden_layers", 12)
        self.patch = v.get("patch_size", 16)
        self.size = v.get("image_size", 256)
        self.eps = v.get("layer_norm_eps", 1e-6)
        self.mean = np.array(pre.get("image_mean", [0.5] * 3), np.float32)
        self.std = np.array(pre.get("image_std", [0.5] * 3), np.float32)
        self.resample = pre.get("resample", 2)
        p = "vision_model."
        self.dtype = dtype
        self.w = {k[len(p):]: v.astype(dtype) for k, v in w.items() if k.startswith(p)}
        pw = self.w["embeddings.patch_embedding.weight"]            # (d, 3, p, p)
        self.pw = pw.reshape(self.d, -1).T                          # (3 p p, d): the conv as a matrix
        mx.eval(self.w, self.pw)

    def __call__(self, x):
        """x: (n, size, size, 3) float32 normalized pixels -> (n, patches, d) last hidden state (post_layernorm)."""
        n, P, d = x.shape[0], self.patch, self.d
        x = x.astype(self.dtype)
        g = self.size // P
        x = x.reshape(n, g, P, g, P, 3).transpose(0, 1, 3, 5, 2, 4).reshape(n, g * g, 3 * P * P)   # (c, y, x) order
        W = self.w
        h = x @ self.pw + W["embeddings.patch_embedding.bias"] + W["embeddings.position_embedding.weight"]
        H, dh = self.heads, d // self.heads
        for i in range(self.layers):
            L = f"encoder.layers.{i}."
            r = h
            h = layer_norm(h, W[L + "layer_norm1.weight"], W[L + "layer_norm1.bias"], self.eps)
            q, k, v = (h @ W[L + f"self_attn.{s}_proj.weight"].T + W[L + f"self_attn.{s}_proj.bias"] for s in "qkv")
            q, k, v = (t.reshape(n, -1, H, dh).transpose(0, 2, 1, 3) for t in (q, k, v))
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=dh ** -0.5)
            o = o.transpose(0, 2, 1, 3).reshape(n, -1, d)
            h = r + o @ W[L + "self_attn.out_proj.weight"].T + W[L + "self_attn.out_proj.bias"]
            r = h
            h = layer_norm(h, W[L + "layer_norm2.weight"], W[L + "layer_norm2.bias"], self.eps)
            h = gelu_tanh(h @ W[L + "mlp.fc1.weight"].T + W[L + "mlp.fc1.bias"])
            h = r + h @ W[L + "mlp.fc2.weight"].T + W[L + "mlp.fc2.bias"]
        return layer_norm(h, W["post_layernorm.weight"], W["post_layernorm.bias"], self.eps).astype(mx.float32)


def load(d, dtype=mx.float32):
    d = Path(d)
    cfg = json.loads((d / "config.json").read_text())
    pre = json.loads((d / "preprocessor_config.json").read_text()) if (d / "preprocessor_config.json").exists() else {}
    return Tower(mx.load(str(d / "model.safetensors")), cfg, pre, dtype)


def pixels(path, m):
    """One image as the processor's normalized (size, size, 3) float32 array."""
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB").resize((m.size, m.size), resample=m.resample)
        x = np.asarray(im, np.float32) * (1 / 255.0)
    return (x - m.mean) / m.std


def pool(f, k=2):
    """(n, g g, d) patch rows -> (n, (g / k)^2, d): k x k average pooling on the patch grid (raster order)."""
    n, p, d = f.shape
    g = int(round(p ** 0.5))
    return f.reshape(n, g // k, k, g // k, k, d).mean(axis=(2, 4)).reshape(n, -1, d)
