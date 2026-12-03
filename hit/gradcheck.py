"""The integer backward of HiT's grouping (hit/intref.py `group_bwd`) against JAX autodiff of its float twin.

The twin takes the integer pass's discrete choices as given (the hard partition, the merge tree, the q8r shifts) and
computes everything else in float64: the normalized projections, the affinity, the soft weights, pooling, ungrouping,
the skip and the compression loss's sigmoids. The scalar loss is <gR, R + skip> + <gZ, Z> + the compression loss in
the integer pass's loss units, with gR, gZ random upstream gradients. Prints the cosine of every parameter's
gradient (and H's) with the float one.

    uv run --with jax python -m hit.gradcheck
"""

import numpy as np

from hit import intref as R
from lol.intref import fit, rand32

I64 = np.int64


def check(c, upstream=True, log=print):
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    net = R.IntHiT(c)
    net.calibrate(1)
    xt, cls, j, _, _ = net.train_batch(1000)
    s, valid = net.embed(xt, j, cls)
    s = net.blocks_fwd(range(c.NE), s, valid, [])
    H = s[:, 2:].copy()
    gt = net.group_fwd(H)
    B, N, D = H.shape
    K = gt["Z"].shape[1]
    Mz = gt["Z"] + (rand32((B, K, D), 3, 1) % 2001 - 1000)
    gt.update(H=H, Mz=Mz)
    a, ka = R.q8r(H)
    gt.update(a=a, ka=ka)
    gR = (rand32((B, N, D), 3, 2) % 20001 - 10000, 20)
    gZ = (rand32((B, K, D), 3, 3) % 20001 - 10000, 20)
    if not upstream:                                        # the compression loss alone
        gR, gZ = (gR[0] * 0, 20), (gZ[0] * 0, 20)
    net.grads = {}
    gH = net.group_bwd(None, gR, gZ, gt)
    ints = {"gq": net.grads[net.iGQ], "gk": net.grads[net.iGK], "skip": net.grads[net.iSK], "H": gH}

    Mem = jnp.asarray(gt["Mem"], jnp.float64)
    gv = jnp.asarray(gt["gv"])
    U, V = jnp.asarray(gt["U"], jnp.float64), jnp.asarray(gt["V"], jnp.float64)
    sk = 2.0 ** jnp.asarray(ka, jnp.float64)
    SK, SN = float(gt["Kb"].sum()), float(B * N)
    rho = 1.0 / c.r
    fh = SK / SN
    P = N * c.PD
    lamf = 2.0 ** -c.lam

    def loss(Wq, Wk, Wsk, Hf):
        af = Hf / sk
        q, k = af @ Wq.T, af @ Wk.T
        qn = 128 * q / jnp.linalg.norm(q, axis=-1, keepdims=True)
        kn = 128 * k / jnp.linalg.norm(k, axis=-1, keepdims=True)
        S = qn @ kn.transpose(0, 2, 1) + kn @ qn.transpose(0, 2, 1)
        e = (S @ Mem) / jnp.maximum(Mem.sum(1), 1)[:, None, :]
        lg = jnp.where(gv[:, None, :], e * 2.0 ** (c.TR + 1) / 65536, -1e30)
        A = 32768 * jax.nn.softmax(lg, axis=-1)
        cA = jnp.where(gv, A.sum(1), 1.0)
        Z = (A.transpose(0, 2, 1) @ Hf) / cA[:, :, None]
        Rr = (A @ Mz) / 32768
        skip = (af @ Wsk.T) * sk
        out = (jnp.asarray(gR[0]) * 2.0 ** -gR[1] * (Rr + skip)).sum() + (jnp.asarray(gZ[0]) * 2.0 ** -gZ[1] * Z).sum()
        if c.lam < 40:
            uv = U.sum(-1) * V.sum(-1)
            h23 = 256 * jnp.einsum("bmi,bij,bmj->bm", U, S, V) / uv
            x = (h23 - net.tau) * 2.0 ** (c.TB - 7) / 65536
            fs = (N * B - jax.nn.sigmoid(x).sum()) / SN
            out = out + B * P * 2048 * lamf * (1 + (fh - rho) * (fs - rho) / (rho * (1 - rho)))
        return out

    args = [jnp.asarray(net.w(i), jnp.float64) for i in (net.iGQ, net.iGK, net.iSK)] + [jnp.asarray(H, jnp.float64)]
    fl = jax.grad(loss, argnums=(0, 1, 2, 3))(*args)
    out = {}
    for (name, (g, e)), f in zip(ints.items(), fl):
        gi = np.asarray(g, np.float64).reshape(-1) * 2.0 ** -e
        f = np.asarray(f).reshape(-1)
        cos = float(gi @ f / (np.linalg.norm(gi) * np.linalg.norm(f) + 1e-300))
        ratio = float(np.linalg.norm(gi) / (np.linalg.norm(f) + 1e-300))
        out[name] = cos
        log(f"{name}: cos {cos:.4f} norm ratio {ratio:.4f}")
    return out


if __name__ == "__main__":
    for lam, up in ((60, True), (4, True), (4, False)):
        print(f"lam {lam}" + ("" if up else ", the compression loss alone"))
        check(R.Config(B=4, lam=lam), up)
