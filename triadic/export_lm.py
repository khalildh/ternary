"""Export a trained all-triadic model (train_memory.py --mixer tri[-tern] --ffn tri[-tern] --token-codes
all-embed --save DIR) for examples/triadic_lm.tern, with an MLX reference, and compare tern's output.

  export:  python -m triadic.export_lm export DIR OUT     weights + config (OUT/model.npz), a prompt
           (OUT/prompt.npy: the first 32 valid tokens), MLX's greedy continuation of 20 tokens
           (OUT/mlx_tokens.npy) and MLX's logits at every position of prompt + continuation
           (OUT/mlx_logits.npy, teacher-forced)
  compare: python -m triadic.export_lm compare OUT       tern's OUT/tern_tokens.npy, OUT/tern_logits.npy
           against MLX: generated tokens, max |logit difference|, and MLX's logits on tern's tokens
  learn:   python -m triadic.export_lm learn DIR OUT ETA PASSES   new / old text (OUT/new.npy: 8 valid
           sequences of 64 tokens at offset 100k, OUT/old.npy: 8 at offset 0) and the reference of
           `triadic_lm OUT learn ...`: the same online cube writes in numpy on MLX's per-token pieces
           (OUT/ref_learn.npy losses, OUT/ref_c.npy the written cube)
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

import triadic.train_memory as T
from ternary.corpus import TokenStream, set_corpus, vocab_size
from phase0.model import ModelConfig

PROMPT, NEW = 32, 20


def load(run):
    args = json.load(open(run / "args.json"))
    assert args["mixer"] in ("tri", "tri-tern") and args["ffn"] in ("tri", "tri-tern"), args
    assert args["token_codes"] == "all-embed", args
    T.THRESH, T.C_INIT, T.LEVELS = args["thresh"], args["ffn_c_init"], args.get("code_levels", 1)
    set_corpus(args.get("corpus"))
    cfg = ModelConfig(vocab_size=vocab_size(), dim=args["dim"], n_layers=args["layers"], n_heads=args["heads"],
                      ffn_dim=int(args["dim"] * 8 / 3) // 32 * 32, compute_dtype="float32")
    m = T.LM(cfg, args["mixer"], args["tern_p"], args["dk"], args["ffn"], args["ffn_dk"], args["token_codes"])
    m.load_weights(str(run / "model.safetensors"))
    mx.eval(m.parameters())
    return m, args


def logits(m, tokens):
    return np.array(m(mx.array(np.asarray(tokens, dtype=np.int32)[None]), 1.0)[0].astype(mx.float32))


def export(run, out, prompt=None, new=NEW):
    out.mkdir(parents=True, exist_ok=True)
    m, args = load(run)
    tern = args["thresh"] > 0
    from mlx.utils import tree_flatten
    unused = (".attn.x_proj.", ".attn.y_proj.", ".mlp.x_proj.")   # replaced by the embedding-derived codes
    w = {k: np.array(v.astype(mx.float32)) for k, v in tree_flatten(m.parameters())
         if not k.startswith("code_") and not any(u in k for u in unused)}
    cfg = np.array([args["dim"], args["layers"], args["heads"], args["dk"], args["ffn_dk"],
                    1 if args["mixer"] == "tri-tern" else 0, 1 if args["ffn"] == "tri-tern" else 0,
                    args.get("code_levels", 1)], dtype=np.int64)
    np.savez(out / "model.npz", cfg=cfg, thresh=np.array([args["thresh"]], dtype=np.float32), **w)
    if prompt is None:
        prompt = np.array(TokenStream("valid").tokens[:PROMPT], dtype=np.int64)
    toks = [int(t) for t in prompt]
    for _ in range(new):
        toks.append(int(np.argmax(logits(m, toks)[-1])))
    np.save(out / "prompt.npy", np.asarray(prompt, dtype=np.int64))
    np.save(out / "mlx_tokens.npy", np.array(toks[len(prompt):], dtype=np.int64))
    np.save(out / "mlx_logits.npy", logits(m, toks))
    print(f"exported {run} ({'ternary' if tern else 'float'} codes) to {out}: {len(w)} tensors, prompt {len(prompt)}, "
          f"MLX continuation {toks[len(prompt):]}")


def compare(out):
    """(tokens equal to MLX, max |logit difference|); prints both."""
    mt, tt = np.load(out / "mlx_tokens.npy"), np.load(out / "tern_tokens.npy")
    ml, tl = np.load(out / "mlx_logits.npy"), np.load(out / "tern_logits.npy")
    same = int(np.argmax(mt != tt)) if (mt != tt).any() else len(mt)
    print(f"generated tokens equal to MLX: {same}/{len(mt)} (tern {tt.tolist()})")
    n = min(len(ml), len(tl))
    d = np.abs(ml[:n] - tl[:n])
    print(f"logits on the first {n} positions: max |tern - MLX| {d.max():.3g}, mean {d.mean():.3g}, "
          f"argmax equal at {(ml[:n].argmax(1) == tl[:n].argmax(1)).sum()}/{n}")
    return same, float(d.max())


def learn_data(out, seqs=8, length=64):
    v = np.asarray(TokenStream("valid").tokens, dtype=np.int64)
    new = v[100_000:100_000 + seqs * length].reshape(seqs, length)
    old = v[:seqs * length].reshape(seqs, length)
    np.save(out / "new.npy", new)
    np.save(out / "old.npy", old)
    return new, old


class _Rec(T.nn.Module):
    """Stands in for the last FFN (records x ⊗ y, returns 0) or for the final norm (records its input)."""
    def __init__(self, real=None):
        super().__init__()
        self.real, self.got = real, None

    def __call__(self, h, alpha=1.0, tc=None):
        if self.real is None:
            self.got = h
            return h
        r = self.real
        code = (lambda a: T.sparse_ternary(a, 0, alpha)) if r.tern else T.l2norm
        x = tc["f"] if tc is not None and tc["use"] in ("both", "ffn", "embed", "mix+embed", "all-embed") else code(r.x_proj(h))
        y = code(r.y_proj(h))
        self.got = (x[..., :, None] * y[..., None, :]).reshape(*h.shape[:-1], r.dk * r.dk)
        return mx.zeros_like(h)


def pieces(m, tokens):
    """Per token: the last layer's FFN code x ⊗ y and the residual before it (neither depends on its cube)."""
    last = m.layers[-1]
    real_mlp, real_norm = last.mlp, m.norm
    last.mlp, m.norm = _Rec(real_mlp), _Rec()
    m(mx.array(np.asarray(tokens, dtype=np.int32)[None]), 1.0)
    xy, res = np.array(last.mlp.got[0]), np.array(m.norm.got[0])
    last.mlp, m.norm = real_mlp, real_norm
    return xy, res


def seq_losses(m, seqs, C=None):
    if C is not None:
        m.layers[-1].mlp.C = mx.array(C)
    tot = []
    for s in seqs:
        lg = m(mx.array(s[None].astype(np.int32)), 1.0)[0, :-1]
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        tot.append(-np.array(mx.take_along_axis(lp, mx.array(s[1:, None].astype(np.int32)), 1))[:, 0])
    return float(np.mean(np.concatenate(tot)))


def learn_ref(run, out, eta, passes, new=None, old=None):
    m, _ = load(run)
    if new is None:
        new, old = learn_data(out)
    else:
        np.save(out / "new.npy", new)
        np.save(out / "old.npy", old)
    D = m.embed.weight.shape[1]
    E = np.array(m.embed.weight, dtype=np.float32)
    g = np.array(m.norm.weight, dtype=np.float32)
    C = np.array(m.layers[-1].mlp.C, dtype=np.float32)
    sq = np.float32(np.sqrt(D))
    P = [pieces(m, s) for s in new]
    losses = [seq_losses(m, new), seq_losses(m, old)]
    for _ in range(passes):
        for (xy, res), s in zip(P, new):
            for t in range(len(s) - 1):
                x = res[t] + (xy[t] @ C) * sq
                r = np.float32(1.0) / np.sqrt(np.mean(x * x) + np.float32(1e-5))
                lg = (x * r * g) @ E.T
                p = np.exp(lg.astype(np.float64) - lg.max())
                p /= p.sum()
                d = p.astype(np.float32)
                d[s[t + 1]] -= 1
                gd = (d @ E) * g
                dx = (gd - x * (r * r * np.sum(x * gd) / D)) * r
                C = C - np.outer(xy[t], dx * np.float32(eta) * sq).astype(np.float32)
        losses += [seq_losses(m, new, C), seq_losses(m, old, C)]
    np.save(out / "ref_learn.npy", np.array(losses))
    np.save(out / "ref_c.npy", C)
    return np.array(losses), C


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "learn":
        L, _ = learn_ref(Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]))
        print("reference losses (new, old) before and after each pass:", np.round(L, 4).tolist())
    else:
        compare(Path(sys.argv[2]))
