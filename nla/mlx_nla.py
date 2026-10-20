"""The MLX side of chat/nla_train.py (docs/nla_train.md): one reader LLM (mlx-lm) with LoRA layers whose weights are
swapped between parameter sets: the AV's (LoRA + the injection adapter), the AR's (LoRA + the linear head) and the
frozen SFT AV (the KL reference of GRPO). Every objective is chat/nla_train.py's numpy function evaluated with
xp = mlx.core; this file only builds the inputs, runs the reader and applies Adam.

    AV prompt   [prefix tokens] [k soft tokens = adapter(z)] [suffix tokens] -> explanation tokens, end token
    AR input    [prefix tokens] [explanation tokens] [suffix tokens] -> final hidden states, pooled (mean over the
                explanation and suffix, or the last token) -> head (E -> D) -> z_hat
"""

import json
import shutil
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from lens import nla_train as N

SYSTEM = "You read the internal states of a small language model and describe them in plain words."
AV_INSTR = ("Below is one internal state (the residual stream at one token) of a small language model, given as {k} "
            "special vectors. In one or two sentences, say what the model is representing there: the current token, "
            "its context, and what it predicts next.\n")
MARK = "<<ACTIVATION>>"
PLAIN_AV = ("Activation:", "\nExplanation:")
AR_PROMPT = ("Explanation of a language model's internal state: ", "\nThe state:")
CHUNK = 32


class ReaderTok:
    """The reader's tokenizer: encode (no special tokens), decode (special tokens dropped), end tokens, and the chat
    template if it has one."""

    def __init__(self, tok, kind):
        self.tok, self.kind = tok, kind
        if kind == "hf":
            self.eos = set(int(t) for t in tok.eos_token_ids)
            self.chat = getattr(tok, "chat_template", None) is not None
            self.pad = int(next(iter(sorted(self.eos))))
        else:                                       # ternary/tokens.py Tokenizer: <|endoftext|> = 0 ends a text
            self.eos, self.chat, self.pad = {0}, False, 0

    def encode(self, s):
        if self.kind == "hf":
            return list(self.tok.encode(s, add_special_tokens=False))
        return list(self.tok.encode(s))

    def decode(self, ids):
        ids = [int(t) for t in ids if int(t) not in self.eos]
        if self.kind == "hf":
            return self.tok.decode(ids, skip_special_tokens=True).strip()
        return self.tok.decode(ids).replace("<|endoftext|>", "").strip()

    def av_prompt(self, k):
        """(prefix ids, suffix ids) around the k soft tokens."""
        if self.chat:
            text = self.tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": AV_INSTR.format(k=k) + MARK}],
                tokenize=False, add_generation_prompt=True)
            pre, suf = text.split(MARK)
        else:
            pre, suf = PLAIN_AV
        return self.encode(pre), self.encode(suf)


def tiny_args(vocab, dim=64, layers=2):
    return {"model_type": "qwen2", "hidden_size": dim, "num_hidden_layers": layers, "intermediate_size": 2 * dim,
            "num_attention_heads": max(2, dim // 16), "num_key_value_heads": max(1, dim // 32),
            "rms_norm_eps": 1e-6, "vocab_size": vocab, "max_position_embeddings": 4096, "tie_word_embeddings": True}


def open_reader(name, tokenizer=None, reader_args=None, seed=0):
    """(model, ReaderTok, reader args or None): an mlx-lm model by HF repo / path, or tiny[:DIM:LAYERS] (random
    init, a Qwen2 config, the target model's tokenizer)."""
    if name.startswith("tiny"):
        from ternary.tokens import Tokenizer
        from mlx_lm.models import qwen2
        tok = Tokenizer(tokenizer)
        if reader_args is None:
            f = name.split(":")
            reader_args = tiny_args(tok.vocab, int(f[1]) if len(f) > 1 else 64, int(f[2]) if len(f) > 2 else 2)
        mx.random.seed(seed)
        model = qwen2.Model(qwen2.ModelArgs.from_dict(reader_args))
        mx.eval(model.parameters())
        return model, ReaderTok(tok, "repo"), reader_args
    import mlx_lm
    model, tok = mlx_lm.load(name)
    return model, ReaderTok(tok, "hf"), None


def _flat(params):
    """{set/group/name: array} of {group: {name: array}}."""
    return {f"{g}/{n}": v for g, d in params.items() for n, v in d.items()}


def _unflat(flat):
    out = {}
    for k, v in flat.items():
        g, n = k.split("/", 1)
        out.setdefault(g, {})[n] = v
    return out


def _f32(x):
    return mx.array(np.asarray(x, np.float32))


class NLA:
    """The AV / AR pair on one reader (chat/nla_train.py's NLA). Z: normalized activations (numpy, (B, D))."""

    def __init__(self, reader, rtok, cfg, av, ar, ref=None):
        from mlx_lm.tuner.utils import linear_to_lora_layers
        self.reader, self.rtok, self.cfg = reader, rtok, cfg
        reader.freeze()
        lo = cfg["lora"]
        n = len(reader.layers) if lo["layers"] < 0 else lo["layers"]
        linear_to_lora_layers(reader, n, {"rank": lo["rank"], "scale": lo["scale"], "dropout": 0.0})
        reader.freeze()
        self.lora_paths = [k for k, _ in tree_flatten(reader.parameters()) if k.endswith(("lora_a", "lora_b"))]
        self.embed = reader.model.embed_tokens
        if "emb_rms" not in cfg:
            e = self.embed(mx.arange(min(4096, cfg["reader_vocab"]))).astype(mx.float32)
            cfg["emb_rms"] = float(mx.sqrt((e * e).mean()).item())
        self.dtype = self.embed(mx.array([0])).dtype
        self.pre, self.suf = rtok.av_prompt(cfg["k"])
        self.ar_pre, self.ar_suf = rtok.encode(AR_PROMPT[0]), rtok.encode(AR_PROMPT[1])
        self.av = av if av is not None else {"lora": self.new_lora(cfg["seed"] + 1), "adapter": self.new_adapter()}
        self.ar = ar if ar is not None else {"lora": self.new_lora(cfg["seed"] + 2), "head": self.new_head()}
        self.ar.setdefault("norm", self.new_norm())
        self.ref = ref
        self.mean = self.std = None
        self.opt_av = self.opt_ar = None

    # -------------------------------------------------------------- construction, files

    @classmethod
    def create(cls, reader, D, layer, k=4, adapter="mlp", hidden=None, lora_rank=16, lora_scale=2.0, lora_layers=-1,
               pool="mean", max_new=64, seed=0, tokenizer=None, model_name=None):
        model, rtok, rargs = open_reader(reader, tokenizer, seed=seed)
        cfg = {"reader": reader, "reader_args": rargs, "reader_tokenizer": str(tokenizer) if rargs else None,
               "reader_vocab": int(model.model.embed_tokens.weight.shape[0]), "E": int(model.args.hidden_size),
               "D": int(D), "layer": int(layer), "k": int(k), "adapter": adapter, "hidden": hidden,
               "lora": {"rank": lora_rank, "scale": lora_scale, "layers": lora_layers}, "pool": pool,
               "max_new": int(max_new), "seed": int(seed), "model": model_name}
        if adapter == "mlp":
            cfg["hidden"] = N.adapter_shapes("mlp", D, 1, 1, hidden)["w1"][1]
        mx.random.seed(seed)
        return cls(model, rtok, cfg, None, None)

    @classmethod
    def load(cls, d):
        d = Path(d)
        cfg = json.loads((d / "config.json").read_text())
        tok = d / cfg["reader_tokenizer"] if cfg.get("reader_args") else None
        if tok is not None:
            cfg["reader_tokenizer"] = str(tok)
        model, rtok, _ = open_reader(cfg["reader"], tok, cfg.get("reader_args"), cfg["seed"])
        w = mx.load(str(d / "weights.safetensors"))
        sets = {}
        for k, v in w.items():
            s, rest = k.split("/", 1)
            sets.setdefault(s, {})[rest] = v
        nla = cls(model, rtok, cfg, _unflat(sets["av"]), _unflat(sets["ar"]),
                  _unflat(sets["ref"]) if "ref" in sets else None)
        if cfg.get("reader_args"):                       # the tiny reader's random base weights
            model.load_weights(list(mx.load(str(d / "reader.safetensors")).items()), strict=False)
        z = np.load(d / "stats.npz")
        nla.set_stats(z["mean"], z["std"])
        return nla

    def save(self, d):
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        cfg = dict(self.cfg)
        if cfg.get("reader_args"):
            src = Path(cfg["reader_tokenizer"])
            if src.resolve() != (d / "reader_tokenizer.json").resolve():
                shutil.copyfile(src, d / "reader_tokenizer.json")
            cfg["reader_tokenizer"] = "reader_tokenizer.json"
            base = {k: v for k, v in tree_flatten(self.reader.parameters()) if not k.endswith(("lora_a", "lora_b"))}
            mx.save_safetensors(str(d / "reader.safetensors"), base)
        w = {f"av/{k}": v for k, v in _flat(self.av).items()}
        w.update({f"ar/{k}": v for k, v in _flat(self.ar).items()})
        if self.ref is not None:
            w.update({f"ref/{k}": v for k, v in _flat(self.ref).items()})
        mx.save_safetensors(str(d / "weights.safetensors"), w)
        np.savez(d / "stats.npz", mean=self.mean, std=self.std)
        (d / "config.json").write_text(json.dumps(cfg, indent=1))

    def set_stats(self, mean, std):
        self.mean, self.std = np.asarray(mean, np.float64), np.asarray(std, np.float64)

    def new_lora(self, seed):
        """Fresh LoRA weights for every LoRA layer: A uniform(+-1/sqrt(in)), B = 0 (the base model unchanged)."""
        key = mx.random.key(seed)
        out = {}
        for p, v in tree_flatten(self.reader.parameters()):
            if p.endswith("lora_a"):
                key, sub = mx.random.split(key)
                s = 1 / np.sqrt(v.shape[0])
                out[p] = mx.random.uniform(-s, s, v.shape, key=sub)
            elif p.endswith("lora_b"):
                out[p] = mx.zeros(v.shape)
        return out

    def new_adapter(self):
        c = self.cfg
        sh = N.adapter_shapes(c["adapter"], c["D"], c["E"], c["k"], c.get("hidden"))
        return {n: mx.array(v) for n, v in N.adapter_init(sh, np.random.default_rng(c["seed"] + 3)).items()}

    def new_head(self):
        rng = np.random.default_rng(self.cfg["seed"] + 4)
        E, D = self.cfg["E"], self.cfg["D"]
        return {"w": _f32(rng.normal(0, 0.1 / np.sqrt(E), (E, D))), "b": mx.zeros((D,))}

    def new_norm(self):
        return {"mu": mx.zeros((self.cfg["E"],)), "sd": mx.ones((self.cfg["E"],))}

    def fit_ar_probe(self, texts, Z, lams=(0.1, 1.0, 10.0, 100.0)):
        """The AR's linear-probe warm start (then LoRA + head fine-tune from it): center the pooled features of the
        texts and scale them to unit RMS (fixed afterwards, no gradient), then set the head to the ridge regression
        of Z on them, its penalty chosen on a fifth of the texts. A reader's pooled states vary little between texts
        next to their common part, so a head trained from a random start by gradient descent alone barely moves.
        Returns the chosen penalty and its held-out FVE in z units."""
        self.set_lora(self.ar["lora"])
        v = np.concatenate([np.array(self._pool(*self._ar_inputs(texts[i:i + CHUNK])), np.float64)
                            for i in range(0, len(texts), CHUNK)])
        mu = v.mean(0)
        sd = max(float(np.sqrt(v.var(0).mean())), 1e-6)            # one scale: no near-constant dimension blown up
        X, Z = (v - mu) / sd, np.asarray(Z, np.float64)
        n = len(X)
        cut = max(1, n - max(1, n // 5)) if n > 4 else n
        best = None
        for lam in lams:
            Xa, Za = X[:cut], Z[:cut]
            W = np.linalg.solve(Xa.T @ Xa + lam * max(1, cut) * np.eye(X.shape[1]), Xa.T @ (Za - Za.mean(0)))
            Xb, Zb = (X[cut:], Z[cut:]) if cut < n else (Xa, Za)
            f = N._fve_local(Xb @ W + Za.mean(0), Zb, Za.mean(0))
            if best is None or f > best[1]:
                best = (lam, f)
        lam = best[0]
        W = np.linalg.solve(X.T @ X + lam * n * np.eye(X.shape[1]), X.T @ (Z - Z.mean(0)))
        self.ar["norm"] = {"mu": _f32(mu), "sd": _f32(np.full(X.shape[1], sd))}
        self.ar["head"] = {"w": _f32(W), "b": _f32(Z.mean(0))}
        return best

    def set_lora(self, lora):
        self.reader.update(tree_unflatten(list(lora.items())))

    def snapshot_ref(self):
        """The current AV, frozen: GRPO's KL reference."""
        self.ref = tree_map(lambda v: mx.array(v), self.av)

    def make_optimizers(self, lr_av, lr_ar, warmup=0):
        """Adam for each half; with warmup, the rate rises linearly from lr / 100 over that many steps (Adam's first
        steps move every LoRA weight by about lr, which shifts the AR's pooled features' common part: a large
        error once they are standardized)."""
        def rate(lr):
            if warmup <= 0:
                return lr
            return optim.join_schedules([optim.linear_schedule(lr / 100, lr, warmup), lambda _: lr], [warmup])
        self.opt_av, self.opt_ar = optim.Adam(learning_rate=rate(lr_av)), optim.Adam(learning_rate=rate(lr_ar))

    # -------------------------------------------------------------- the AV

    def _prompt(self, adapter, z):
        """(B, P, E) prompt embeddings around adapter(z)."""
        B = z.shape[0]
        soft = N.adapter_apply(adapter, z, self.cfg["k"], self.cfg["emb_rms"], xp=mx).astype(self.dtype)
        parts = []
        if self.pre:
            parts.append(mx.broadcast_to(self.embed(mx.array(self.pre))[None], (B, len(self.pre), soft.shape[-1])))
        parts.append(soft)
        if self.suf:
            parts.append(mx.broadcast_to(self.embed(mx.array(self.suf))[None], (B, len(self.suf), soft.shape[-1])))
        return mx.concatenate(parts, axis=1)

    def _av_logprobs(self, params, z, toks):
        """(N, T) log-probabilities of the tokens toks (N, T) after the AV prompt of z (N, D)."""
        self.set_lora(params["lora"])
        h = self._prompt(params["adapter"], z)
        P = h.shape[1]
        x = mx.concatenate([h, self.embed(toks)], axis=1)
        logits = self.reader(mx.zeros(x.shape[:2], mx.int32), input_embeddings=x)
        lg = logits[:, P - 1:P - 1 + toks.shape[1]].astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        return mx.take_along_axis(lp, toks[..., None], axis=-1)[..., 0]

    def truncate_texts(self, texts, p, rng):
        """Each text, with probability p, cut to a random prefix of its tokens (at least one): the AR's SFT
        augmentation, so that it also reads partial and unfinished explanations like the AV's early samples."""
        out = []
        for t in texts:
            ids = self.rtok.encode(t)
            if len(ids) > 1 and rng.random() < p:
                t = self.rtok.decode(ids[:int(rng.integers(1, len(ids)))])
            out.append(t)
        return out

    def _targets(self, texts):
        eos = self.rtok.pad
        return [self.rtok.encode(t)[:self.cfg["max_new"] - 1] + [eos] for t in texts]

    def sft_av_step(self, Z, texts):
        """One SFT step of the AV: cross-entropy on the explanation's tokens (and its end token)."""
        ids, mask = N.pad(self._targets(texts), self.rtok.pad)
        z, toks, m = _f32(Z), mx.array(ids), mx.array(mask)

        def loss(p):
            return -(self._av_logprobs(p, z, toks) * m).sum() / mx.maximum(m.sum(), 1.0)

        v, g = mx.value_and_grad(loss)(self.av)
        g, _ = optim.clip_grad_norm(g, 1.0)
        self.av = self.opt_av.apply_gradients(g, self.av)
        mx.eval(self.av, self.opt_av.state)
        return float(v.item())

    def _sample(self, params, Z, G, max_new, temperature):
        """G samples per row of Z (row-major: activation i's samples are rows i*G .. i*G + G - 1), token lists cut
        after the first end token."""
        from mlx_lm.models.cache import make_prompt_cache
        self.set_lora(params["lora"])
        z = mx.repeat(_f32(Z), G, axis=0)
        h = self._prompt(params["adapter"], z)
        cache = make_prompt_cache(self.reader)
        logits = self.reader(mx.zeros(h.shape[:2], mx.int32), cache=cache, input_embeddings=h)[:, -1]
        eos = mx.array(sorted(self.rtok.eos))
        done = mx.zeros((h.shape[0],), mx.bool_)
        out = []
        for _ in range(max_new):
            lg = logits.astype(mx.float32)
            tok = mx.argmax(lg, axis=-1) if temperature <= 0 else mx.random.categorical(lg / temperature)
            tok = mx.where(done, eos[0], tok)
            out.append(tok)
            done = done | (tok[:, None] == eos[None]).any(-1)
            mx.eval(tok, done)
            if bool(done.all().item()):
                break
            logits = self.reader(tok[:, None], cache=cache)[:, -1]
        seqs = np.stack([np.array(t) for t in out], 1) if out else np.zeros((h.shape[0], 0), np.int64)
        return [N.truncate_at_eos(s, self.rtok.eos) for s in seqs]

    def verbalize(self, Z, n=1, temperature=1.0, max_new=None):
        """n explanations per row of Z: [[str] * n] * B."""
        Z = np.asarray(Z).reshape(-1, self.cfg["D"])
        out = []
        for i in range(0, len(Z), CHUNK):
            s = self._sample(self.av, Z[i:i + CHUNK], n, max_new or self.cfg["max_new"], temperature)
            texts = [self.rtok.decode(t) for t in s]
            out += [texts[j:j + n] for j in range(0, len(texts), n)]
        return out

    # -------------------------------------------------------------- the AR

    def _ar_inputs(self, texts):
        rows, spans = [], []
        for t in texts:
            e = self.rtok.encode(t)[:4 * self.cfg["max_new"]]
            rows.append(self.ar_pre + e + self.ar_suf)
            spans.append((len(self.ar_pre), len(rows[-1])))
        ids, mask = N.pad(rows, self.rtok.pad)
        pm = np.zeros_like(mask)
        last = np.zeros(len(rows), np.int32)
        for i, (a, b) in enumerate(spans):
            pm[i, a:b] = 1
            last[i] = b - 1
        return mx.array(ids), mx.array(pm), mx.array(last)

    def _pool(self, ids, pm, last):
        h = self.reader.model(ids).astype(mx.float32)            # (N, T, E): the final norm's output
        if self.cfg["pool"] == "last":
            return mx.take_along_axis(h, last[:, None, None], axis=1)[:, 0]
        return (h * pm[..., None]).sum(1) / mx.maximum(pm.sum(1, keepdims=True), 1.0)

    def _ar_predict(self, params, ids, pm, last):
        self.set_lora(params["lora"])
        nm = mx.stop_gradient(params["norm"]["mu"]), mx.stop_gradient(params["norm"]["sd"])
        v = (self._pool(ids, pm, last) - nm[0]) / nm[1]
        return v @ params["head"]["w"] + params["head"]["b"]

    def reconstruct(self, texts):
        """z_hat (N, D) numpy of the texts."""
        out = []
        for i in range(0, len(texts), CHUNK):
            zh = self._ar_predict(self.ar, *self._ar_inputs(texts[i:i + CHUNK]))
            mx.eval(zh)
            out.append(np.array(zh, np.float64))
        return np.concatenate(out) if out else np.zeros((0, self.cfg["D"]))

    def ar_step(self, texts, Z):
        """One regression step of the AR: MSE of z_hat to z (normalized units)."""
        ids, pm, last = self._ar_inputs(texts)
        z = _f32(Z)

        def loss(p):
            return ((self._ar_predict(p, ids, pm, last) - z) ** 2).mean()

        v, g = mx.value_and_grad(loss)(self.ar)
        g, _ = optim.clip_grad_norm(g, 1.0)
        self.ar = self.opt_ar.apply_gradients(g, self.ar)
        mx.eval(self.ar, self.opt_ar.state)
        return float(v.item())

    # -------------------------------------------------------------- GRPO

    def grpo_step(self, Z, A, mean, std, G=6, max_new=64, temperature=1.0, clip=0.2, beta=0.02, len_penalty=0.05,
                  kl_kind="k3", ppo_epochs=1, train_ar=True):
        """One GRPO step on the activations Z (B, D) (A: the same in real units). Returns the step's statistics."""
        B = len(Z)
        seqs = self._sample(self.av, Z, G, max_new, temperature)
        ids, mask = N.pad(seqs, self.rtok.pad)
        z = mx.repeat(_f32(Z), G, axis=0)
        toks, m = mx.array(ids), mx.array(mask)
        lp_old = self._av_logprobs(self.av, z, toks)
        lp_ref = self._av_logprobs(self.ref, z, toks) if self.ref is not None else lp_old
        mx.eval(lp_old, lp_ref)
        texts = [self.rtok.decode(s) for s in seqs]
        Ar = np.repeat(np.asarray(A), G, 0)
        f = N.fve_rows(N.denormalize(self.reconstruct(texts), mean, std), Ar, mean)
        kl = N.kl_estimate(np.array(lp_old), np.array(lp_ref), mask, kl_kind)
        lengths = mask.sum(1)
        r = N.rewards(f, lengths, kl, max_new, len_penalty, beta).reshape(B, G)
        adv = mx.array(N.grpo_advantages(r).reshape(-1).astype(np.float32))

        def loss(p):
            return N.clipped_pg_loss(self._av_logprobs(p, z, toks), lp_old, adv, m, clip, xp=mx)

        losses = []
        for _ in range(max(1, ppo_epochs)):
            v, g = mx.value_and_grad(loss)(self.av)
            g, _ = optim.clip_grad_norm(g, 1.0)
            self.av = self.opt_av.apply_gradients(g, self.av)
            mx.eval(self.av, self.opt_av.state)
            losses.append(float(v.item()))
        ar_loss = self.ar_step(texts, np.repeat(np.asarray(Z), G, 0)) if train_ar else None
        div = N.diversity(texts)
        return {"reward": float(r.mean()), "fve": float(f.mean()), "fve_best": float(f.reshape(B, G).max(1).mean()),
                "kl": float(kl.mean()), "len": float(lengths.mean()), "loss": losses[-1], "ar_loss": ar_loss,
                "unique": div["unique"], "degenerate": div["degenerate"], "example": texts[0]}
