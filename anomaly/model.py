"""MLP autoencoder for anomaly detection, built from phase0's BitLinear.

    x -> L1 -> relu -> L2 (code) -> L3 -> relu -> L4 -> x_hat,   score = mean((x - x_hat)^2)

Every layer is a `phase0.model.Linear` (no bias), so the three training modes are exactly the
project's: "float" (fp32 weights), "bitnet" (fp32 latent weights, absmean ternarized with an STE,
int8 per-row activations) and "latent_free" (trits stored directly plus one float scale per
layer, stepped by phase0.optim.LatentFree). All four layers are ternary in the ternary modes:
there is no embedding or head to keep in float, and the deployed detector is then trits only
(`float_layers` keeps chosen layers fp32, for ablations).
"""

import math

import mlx.core as mx
import mlx.nn as nn

from phase0.model import Linear, ternary_codes


def widths(dim, hidden, code):
    return [dim, hidden, code, hidden, dim]


class AutoEncoder(nn.Module):
    def __init__(self, dim, hidden, code, ternary=None, float_layers=()):
        """float_layers: indices of layers kept fp32 (no activation quantization) in a ternary model."""
        super().__init__()
        w = widths(dim, hidden, code)
        self.layers = [Linear(a, b, None if i in float_layers else ternary, mx.float32, std=1 / math.sqrt(a))
                       for i, (a, b) in enumerate(zip(w, w[1:]))]
        self.ternary = ternary

    def __call__(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i in (0, 2):  # relu after the first layer of the encoder and of the decoder
                x = nn.relu(x)
        return x

    def trit_paths(self):
        return {f"layers.{i}.weight" for i, l in enumerate(self.layers) if l.ternary == "latent_free"}

    def n_weights(self):
        return sum(layer.weight.size for layer in self.layers)


def ternarize_model(model):
    """Post-training ternarization: a latent_free copy whose trits / scales are the absmean
    codes of a trained float model's weights (no retraining)."""
    l0 = model.layers
    dims = [l0[0].weight.shape[1]] + [l.weight.shape[0] for l in l0]
    out = AutoEncoder(dims[0], dims[1], dims[2], ternary="latent_free")
    for src, dst in zip(model.layers, out.layers):
        codes, scale = ternary_codes(src.weight)
        dst.weight, dst.scale = codes, scale.reshape(1)
    return out


def scores(model, x, batch=4096):
    out = []
    for i in range(0, len(x), batch):
        xb = mx.array(x[i : i + batch])
        out.append(mx.mean(mx.square(model(xb) - xb), axis=1))
    return mx.concatenate(out)


def loss_fn(model, x):
    return mx.mean(mx.square(model(x) - x))
