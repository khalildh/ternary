"""A compiled, checked patch inside the integer ternary model (docs/wire_patch.md).

The model is tern/intref.py's integer transformer: the format and the bit-exact arithmetic of the exported
91M model, here with random weights from tern/intref_init.py, since the trained weights are not in this
checkout. The patch (examples/wire/patch_adder.tern, exported as trit matrices) adds 3-digit addition:
`ddd+ddd=` and the 4 digits of the sum. It is three parts, all integer and all in the model's formats:

- **Patch embedding.** 6 integer features per token (is a digit, its value scaled by 1, 10 and 100, is '+',
  is '='): an extra embedding table, kept out of the model's norms.
- **Patch attention.** One head per window slot (12) reads the features of the token j positions back, with the
  model's own integer softmax (intref.iattend). Keys are a one-hot of the position and queries a one-hot of
  position - j: a trit shift of the position features, at a score gap where every other weight is exactly 0.
- **Patch network.** The 5-layer ReGLU net, and a trit readout that adds B to the logit of the answer digit.

The model's own weights are not changed, and the model's own activations never read the patch dims, so the
patched logits are base logits + B * readout(bits). Where the patch's 40 output bits are all 0, the
patched model's logits are the base model's, bit for bit.

    uv run python -m wire_patch.patch               # every check (export the net first, below)
"""

import argparse
import itertools
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from tern import intref as R
from tern import intref_init as I

ROOT = Path(__file__).resolve().parent.parent
I64 = np.int64
W = 12            # window slots
F = 6             # features per slot
P_MAX = 128       # contexts the patch attention covers (one-hot positions)
B = 1 << 28       # the readout's scale: added to the answer digit's logit (Q16), far above any base logit here
A = 1 << 16       # key / query amplitude of the patch attention


# ------------------------------------------------------------------ the compiled net


def export_net(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/patch_adder.tern"), str(out_dir)],
                       capture_output=True, text=True, cwd=ROOT, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    return r.stdout


class Net:
    def __init__(self, d):
        d = Path(d)
        self.n, n_layers, w, f = (int(x) for x in np.load(d / "meta.npy"))
        assert (w, f) == (W, F)
        self.inputs = np.load(d / "inputs.npy").astype(I64)
        self.cwires = np.load(d / "cwires.npy").astype(I64)
        self.cvals = np.load(d / "cvals.npy").astype(I64)
        self.outs = np.load(d / "outs.npy").astype(I64)
        self.layers = []
        for i in range(n_layers):
            wl, wg = (np.load(d / f"l{i}_{k}.npy").astype(I64) for k in ("wl", "wg"))
            idx = np.load(d / f"l{i}_idx.npy").astype(I64)
            # sparse rows: (row, col, trit) of each matrix, for an exact integer product over many inputs
            self.layers.append((self._sparse(wl), self._sparse(wg), idx, len(idx)))
        self.trits = sum(int(np.count_nonzero(np.load(d / f"l{i}_{k}.npy"))) for i in range(n_layers)
                         for k in ("wl", "wg"))

    @staticmethod
    def _sparse(m):
        r, c = np.nonzero(m)
        return r, c, m[r, c]

    @staticmethod
    def _mul(sp, v, rows):
        r, c, w = sp
        out = np.zeros((rows, v.shape[1]), dtype=I64)
        np.add.at(out, r, w[:, None] * v[c])
        return out

    def run(self, X):
        """X: (W * F, N) inputs -> (40, N) output bits. Exact int64: per layer v[idx] = (Wl v) * relu(Wg v)."""
        N = X.shape[1]
        v = np.zeros((self.n, N), dtype=I64)
        v[self.cwires] = self.cvals[:, None]
        v[self.inputs] = X
        for wl, wg, idx, rows in self.layers:
            v[idx] = self._mul(wl, v, rows) * np.maximum(self._mul(wg, v, rows), 0)
        return v[self.outs]


# ------------------------------------------------------------------ the meaning (plain Python)


def answer_digit(tokens, tok):
    """The next digit the patch must give after `tokens` (a list of ids), or None: the context ends in
    `ddd+ddd=` (a not preceded by a digit) and j < 4 correct-length digits of the answer."""
    is_d = [t in tok.digit_of for t in tokens]
    n = len(tokens)
    for j in range(4):
        e = n - 1 - j                     # position of '='
        if e - 8 < -1 or e < 0:
            continue
        need = [e - 7, e - 6, e - 5, e - 3, e - 2, e - 1] + list(range(e + 1, n))
        if tokens[e] != tok.eq or e - 4 < 0 or tokens[e - 4] != tok.plus:
            continue
        if any(p < 0 or not is_d[p] for p in need):
            continue
        if e - 8 >= 0 and is_d[e - 8]:
            continue
        d = lambda p: tok.digit_of[tokens[p]]  # noqa: E731
        s = 100 * d(e - 7) + 10 * d(e - 6) + d(e - 5) + 100 * d(e - 3) + 10 * d(e - 2) + d(e - 1)
        return (s // [1000, 100, 10, 1][j]) % 10
    return None


# ------------------------------------------------------------------ the model and the patch


class Tokens:
    """The patch's view of the vocabulary: which ids are digits, '+' and '=' (BOS is id 0)."""

    def __init__(self, vocab, seed):
        rng = np.random.default_rng(seed)
        ids = rng.choice(np.arange(1, vocab), size=12, replace=False)
        self.digits = [int(x) for x in ids[:10]]
        self.plus, self.eq = int(ids[10]), int(ids[11])
        self.digit_of = {t: v for v, t in enumerate(self.digits)}
        self.vocab = vocab
        feats = np.zeros((vocab, F), dtype=I64)   # the patch embedding: isd, dv, 10 dv, 100 dv, isp, ise
        for v, t in enumerate(self.digits):
            feats[t] = [1, v, 10 * v, 100 * v, 0, 0]
        feats[self.plus, 4] = 1
        feats[self.eq, 5] = 1
        self.feats = feats
        # readout: logit of digit token v += B * sum over steps j of bit (j, v)   (a trit matrix, scale B)
        self.readout = np.zeros((vocab, 40), dtype=I64)
        for j in range(4):
            for v, t in enumerate(self.digits):
                self.readout[t, j * 10 + v] = 1


HD = P_MAX + 1    # patch head dim: the position one-hot and one constant dim


def patch_key(pos):
    k = np.zeros(HD, dtype=I64)
    k[pos] = A
    if pos == 0:
        k[P_MAX] = A // 2          # position 0 (BOS) answers queries for slots before the context's start
    return np.tile(k, W)


def patch_query(pos):
    q = np.zeros((W, HD), dtype=I64)
    for h in range(W):              # head h reads the token at pos - (W - 1 - h): slot h of the window
        back = pos - (W - 1 - h)
        if back >= 0:
            q[h, back] = A
        q[h, P_MAX] = A
    return q.reshape(-1)


def patch_value(tok, token):
    v = np.zeros((W, HD), dtype=I64)
    v[:, :F] = tok.feats[token]
    return v.reshape(-1)


def patch_read(tok, toks, Ks, Vs, pos):
    """The window features at pos through intref.iattend (the model's integer softmax): (W * F,).
    Checked exact: every attention output is 32 * the feature (probability exactly 2^15 on one key)."""
    o = R.iattend(patch_query(pos), np.stack(Ks), np.stack(Vs), W, exact=True).reshape(W, HD)[:, :F]
    assert np.all(o % 32 == 0), "patch attention: not an exact read"
    x = o // 32
    want = np.stack([tok.feats[toks[pos - (W - 1 - h)]] if pos - (W - 1 - h) >= 1 else np.zeros(F, I64)
                     for h in range(W)])
    assert np.array_equal(x, want), "patch attention read the wrong tokens"
    return x.reshape(-1)


class PatchedDecoder(R.Decoder):
    """intref.Decoder (the model, unchanged) plus the patch. step returns (patched logits, base logits, bits)."""

    def __init__(self, M, tok, net):
        super().__init__(M)
        self.tok, self.net = tok, net
        self.toks, self.Ks, self.Vs = [], [], []

    def step(self, token, exact=True):
        pos = self.pos
        base = super().step(token, exact)
        self.toks.append(token)
        self.Ks.append(patch_key(pos))
        self.Vs.append(patch_value(self.tok, token))
        x = patch_read(self.tok, self.toks, self.Ks, self.Vs, pos)
        bits = self.net.run(x[:, None])[:, 0]
        bump = B * (self.tok.readout @ bits)
        return R.sat(base + bump, 32), base, bits


# ------------------------------------------------------------------ checks


def check_exhaustive(net, chunk=20000, a_values=range(1000)):
    """Every problem a, b in 0..999 at every answer step j: the net's 40 bits are exactly the one-hot of
    (j, the next digit). 4,000,000 cases (a_values narrows a, for a quick run)."""
    t0 = time.time()
    ab = np.array(list(itertools.product(a_values, range(1000))), dtype=I64)
    digits = lambda x: np.stack([x // 100, x // 10 % 10, x % 10], 1)  # noqa: E731
    ok = 0
    for j in range(4):
        for lo in range(0, len(ab), chunk):
            a, b = ab[lo:lo + chunk, 0], ab[lo:lo + chunk, 1]
            s = a + b
            n = len(a)
            X = np.zeros((W, F, n), dtype=I64)
            e = W - 1 - j
            slots = list(range(e - 7, e - 4)) + list(range(e - 3, e))
            vals = np.concatenate([digits(a), digits(b)], 1)
            for k, sl in enumerate(slots):
                X[sl, 0] = 1
                X[sl, 1], X[sl, 2], X[sl, 3] = vals[:, k], 10 * vals[:, k], 100 * vals[:, k]
            X[e - 4, 4] = 1
            X[e, 5] = 1
            ans = np.stack([s // 1000, s // 100 % 10, s // 10 % 10, s % 10], 1)
            for k in range(j):          # the answer digits already emitted
                sl = e + 1 + k
                X[sl, 0], X[sl, 1], X[sl, 2], X[sl, 3] = 1, ans[:, k], 10 * ans[:, k], 100 * ans[:, k]
            bits = net.run(X.reshape(W * F, n))
            want = np.zeros((40, n), dtype=I64)
            want[j * 10 + ans[:, j], np.arange(n)] = 1
            assert np.array_equal(bits, want), f"exhaustive: wrong bits at j = {j}, chunk {lo}"
            ok += n
    return ok, time.time() - t0


def random_text(rng, tok, n, p_special=0.35):
    """Random tokens, with digits, '+' and '=' frequent (near misses), and some real problems inserted."""
    out = [0]
    specials = tok.digits + [tok.plus, tok.eq]
    while len(out) < n:
        r = rng.random()
        if r < 0.08:                    # a real problem and its answer
            a, b = rng.integers(0, 1000, 2)
            s = f"{a:03d}+{b:03d}={a + b:04d}"
            out += [tok.digits[int(ch)] if ch.isdigit() else (tok.plus if ch == "+" else tok.eq) for ch in s]
        elif r < 0.08 + p_special:
            out.append(int(rng.choice(specials)))
        else:
            out.append(int(rng.integers(1, tok.vocab)))
    return out[:n]


def check_model(M, tok, net, n_seqs, length, seed):
    """Teacher forcing on random text: at every position, the patched logits equal the base logits bit for bit
    unless the context is a problem; at a problem, the argmax is the right digit. Returns counts."""
    rng = np.random.default_rng(seed)
    same = fired = 0
    max_base = 0
    for _ in range(n_seqs):
        toks = random_text(rng, tok, length)
        dec = PatchedDecoder(M, tok, net)
        for p, t in enumerate(toks):
            logits, base, bits = dec.step(t)
            max_base = max(max_base, int(np.abs(base).max()))
            want = answer_digit(toks[:p + 1], tok)
            if want is None:
                assert not bits.any(), f"patch fired outside a problem at {p}"
                assert np.array_equal(logits, base), "patched logits differ from the base outside a problem"
                same += 1
            else:
                assert bits.sum() == 1, "patch did not fire on a problem"
                assert int(np.argmax(logits)) == tok.digits[want], "wrong answer digit"
                fired += 1
    return same, fired, max_base


def generate(M, tok, net, prompt, n_new):
    dec = PatchedDecoder(M, tok, net)
    for t in prompt:
        logits, base, _ = dec.step(t)
    out = []
    for _ in range(n_new):
        t = int(np.argmax(logits))
        out.append(t)
        logits, base, _ = dec.step(t)
    return out


def show(tok, ts):
    inv = {t: str(v) for v, t in enumerate(tok.digits)} | {tok.plus: "+", tok.eq: "=", 0: "<bos>"}
    return " ".join(inv.get(t, f"#{t}") for t in ts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", default=str(ROOT / "build/wire_patch/net"))
    ap.add_argument("--export", action="store_true", help="compile and export the net first")
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--seqs", type=int, default=40)
    ap.add_argument("--length", type=int, default=P_MAX)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-exhaustive", action="store_true")
    a = ap.parse_args()
    if a.export or not (Path(a.net) / "meta.npy").exists():
        print(export_net(Path(a.net)).strip())
    net = Net(a.net)
    print(f"net: {len(net.layers)} layers, {net.n} wires, {net.trits} nonzero trits")
    if not a.no_exhaustive:
        n, dt = check_exhaustive(net)
        print(f"exhaustive: all {n} (a, b, answer step) cases right ({dt:.0f} s)")
    M = R.IntModel(I.init_model(a.vocab, a.dim, a.layers, 4, a.dim * 11 // 4, a.seed))
    tok = Tokens(a.vocab, a.seed)
    t0 = time.time()
    same, fired, max_base = check_model(M, tok, net, a.seqs, a.length, a.seed + 1)
    print(f"model: {a.layers} layers, dim {a.dim}, vocab {a.vocab}; {a.seqs} random texts x {a.length} tokens: "
          f"{same} positions bit-identical to the base model, {fired} problem positions answered right "
          f"(max |base logit| {max_base} vs B = {B}; {time.time() - t0:.0f} s)")
    for a_, b_ in [(123, 456), (987, 654), (999, 999), (0, 0)]:
        prompt = [0] + [int(x) for x in np.random.default_rng(a_).integers(1, a.vocab, 5)]
        prompt += [tok.digits[int(ch)] if ch.isdigit() else tok.plus for ch in f"{a_:03d}+{b_:03d}"] + [tok.eq]
        out = generate(M, tok, net, prompt, 6)
        print(f"  {show(tok, prompt[6:])}  ->  {show(tok, out)}")


if __name__ == "__main__":
    main()
