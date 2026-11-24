"""The integer backward of lol/intref.py against autodiff (JAX) of its float twin: the same forward with the
rounding removed (each q8r a multiplication by the integer pass's 2^-k, FiLM a g / 64 + b, softmaxes in floats,
the same windows and router choices). Prints per parameter the cosine of the integer gradient with the float one.

    uv run --with jax python -m lol.gradcheck [key=value ...]   (JAX on CPU, as linear/ and bytelevel/)
"""

import sys

import jax
import jax.numpy as mx
import numpy as np

jax.config.update("jax_enable_x64", True)

from lol import intref as R


def float_forward(net, tok, ks, sels, params):
    c = net.c
    B, T = tok.shape
    N, D = B * T, c.D
    it = iter(ks)

    def q(x):
        k = next(it)
        return x * mx.asarray((2.0 ** -k.astype(np.float64)).astype(np.float64))

    def film(x, slot, which):
        return q(x) * params["G"][slot, which] / 64.0 + params["B"][slot, which]

    def lin(x, i):
        return x @ params[str(i)].T

    def softmax_masked(s, mask):
        s = mx.where(mask, s, -1e30)
        return jax.nn.softmax(s, axis=-1)

    def block(b, slot, x, valid):
        blk = net.blk[b]
        nw, W, _ = x.shape
        H, hd = c.H, D // c.H
        a = film(x, slot, 0)
        qq, kk, vv = q(lin(a, blk[0])), q(lin(a, blk[1])), q(lin(a, blk[2]))
        hs = lambda t: t.reshape(nw, W, H, hd).transpose(0, 2, 1, 3)
        i = np.arange(W)
        mask = (i[None, :] <= i[:, None])[None, None] & (valid[:, None, None, :] | (i[None, :] == i[:, None]))
        P = softmax_masked(hs(qq) @ hs(kk).transpose(0, 1, 3, 2) * (2.0 ** (c.AS - 16)), mx.asarray(mask))
        o = (P @ hs(vv)).transpose(0, 2, 1, 3).reshape(nw, W, D)
        att = lin(o, blk[3])
        h1 = x + att
        u = q(mx.maximum(lin(film(h1, slot, 1), blk[4]), 0))
        return att + lin(u, blk[5])

    s = (params[str(net.iE)][mx.asarray(tok.reshape(-1))] + mx.concatenate([params[str(net.iP)]] * B)) * c.emb
    ones = np.ones((B, T), bool)
    for b in range(c.NP):
        s = s + block(b, b, s.reshape(B, T, D), ones).reshape(N, D)
    for d in range(net.depth()):
        pos, valid, K = net.windows(d)
        idx = np.where(valid[None], np.arange(B)[:, None, None] * T + pos[None], N)
        ext = mx.concatenate([s, mx.zeros((1, D))])
        r_first = (params["e"][d][None] + jax.lax.stop_gradient(s[mx.asarray(np.arange(B) * T)])) / 2   # stop-gradient
        mu = [jax.lax.stop_gradient(ext[mx.asarray(idx[:, k])].sum(1) / valid[k].sum()) for k in range(K)]
        rs = [r_first] + [jax.lax.stop_gradient(sum(mu[:k]) / k) for k in range(1, K)]
        rr = mx.stack(rs, 1)
        z = lin(q(rr), net.rtr[d])
        A = jax.nn.softmax(z * (2.0 ** (c.RZ - 16)), axis=-1)
        sel = sels[d]
        alpha = mx.take_along_axis(A, mx.asarray(sel[..., None]), -1)[..., 0]
        upd = mx.zeros((N + 1, D))
        for m in range(c.LIB):
            ws = np.nonzero(sel.reshape(-1) == m)[0]
            if len(ws) == 0:
                continue
            rows = idx.reshape(B * K, c.W)[ws]
            dl = block(c.NP + m, c.NP + d, ext[mx.asarray(rows)], valid[ws % K])
            add = alpha.reshape(-1)[mx.asarray(ws)][:, None, None] * dl
            upd = upd.at[mx.asarray(rows.reshape(-1))].add(add.reshape(-1, D))
        s = s + upd[:N]
    for j in range(c.NC):
        s = s + block(c.NP + c.LIB + j, c.NP + c.DEPTH + j, s.reshape(B, T, D), ones).reshape(N, D)
    h = film(s, c.nslots() - 1, 0)
    return lin(h, net.iO) * (2.0 ** (c.ZS - 16))


def check(c, warm=0, log=print):
    net = R.IntLoL(c)
    for t in range(warm):
        tok, tgt, mask, _ = R.batch(c.B, c.n, c.M, c.seed, 1000 + t)
        net.step(tok, tgt, mask)
    tok, tgt, mask, _ = R.batch(c.B, c.n, c.M, c.seed, 77)
    ks = []
    orig = R.q8r

    def rec(x):
        y, k = orig(x)
        ks.append(k)
        return y, k

    R.q8r = rec
    try:
        z, sels, tape = net.forward(tok)
    finally:
        R.q8r = orig
    G, *_ = net.readout(z, tgt.reshape(-1), mask.reshape(-1))
    ge = net.backward(tape, (G, 40 - c.ZS))

    params = {str(i): mx.asarray(net.W[i].astype(np.float64)) for i in range(len(net.W))}
    params["G"] = mx.asarray(net.G.astype(np.float64))
    params["B"] = mx.asarray(net.Bf.astype(np.float64))
    params["e"] = mx.asarray(net.e.astype(np.float64))
    tg = mx.asarray(tgt.reshape(-1))
    mk = mx.asarray(mask.reshape(-1).astype(np.float64))

    def loss(p):
        lg = float_forward(net, tok, list(ks), sels, p)
        lp = lg - jax.scipy.special.logsumexp(lg, axis=-1, keepdims=True)
        return -(mx.take_along_axis(lp, tg[:, None], -1)[:, 0] * mk).sum()

    L, grads = jax.value_and_grad(loss)(params)
    log(f"float loss {float(L) / mask.sum():.4f} per answer token")

    def cos(a, b):
        a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

    out = {}
    for i in range(len(net.W)):
        if i in net.grads:
            g, e = net.grads[i]
            out[net.names[i]] = cos(g.astype(np.float64), np.array(grads[str(i)]))
    for (slot, which), (g, e) in sorted(net.ggain.items()):
        out[f"gain{slot}.{which}"] = cos(g, np.array(grads["G"])[slot, which])
    for (slot, which), (g, e) in sorted(net.gbias.items()):
        out[f"bias{slot}.{which}"] = cos(g, np.array(grads["B"])[slot, which])
    for d in range(net.depth()):
        if ge[d] is not None:
            out[f"e{d}"] = cos(ge[d][0], np.array(grads["e"])[d])
    for k, v in out.items():
        log(f"{k:12s} {v:+.4f}")
    return out


if __name__ == "__main__":
    kw, warm = {}, 0
    for a in sys.argv[1:]:
        k, v = a.split("=")
        if k == "warm":
            warm = int(v)
        else:
            kw[k] = int(v)
    check(R.Config(**kw), warm)
