"""Integer-only RL with trit policies: block ES and the ES + population policy-gradient hybrid on an integer
MountainCar. The numpy reference of examples/evo_rl_hybrid.tern (same bits: tests/test_evo.py compares them).

No floats anywhere: the car's state is Q20 fixed point, cos is an integer polynomial, the policy's logits,
softmax (iexp, docs/integer_spec.md), action sampling, ranks, the policy gradient, the vote mixing and the
accumulator are integers. It restates evo/rl.py's methods (docs/neuroevolution.md rounds 6 and 6b):

    task       MountainCar-v0 in Q20 (S = 2^20): v += (a - 1) POWER - GR cos(3 p) / S, clamped to +-VMAX;
               p += v, clamped; v = 0 at the left wall; done at p >= GOAL; -1 per step, at most T steps.
               cos: |x| reduced to [0, pi/2] by cos x = -cos(pi - |x|), then Horner on the Taylor series
               to x^10 (error < 1 in Q20). Observations: two ints in about [-127, 127].
    policy     W1 (H, 2) trits, W2 (3, H) trits. pre = W1 obs; c = H pre - sum(pre) (centered: H (pre - mean));
               h = max(c, 0); y = W2 h. Greedy action: the first argmax of y (the float policy's: the
               standardization divides a row by a positive scale). Sampled: logits Q16 zq = y 2^16 / (sd sqrt(H)),
               sd = isqrt(mean c^2) (= the float standardization; H a perfect square), e = iexp(zq - max zq),
               action = the number of cumulative sums e_0, e_0 + e_1 with cum 2^16 <= u Se, u a 16-bit uniform.
    generation P members (antithetic pairs), each with trit steps of probability A / 2^32 (block mode: only on
               the U hidden units u0 .. u0 + U - 1, u0 = g U mod H: their W1 rows and W2 columns); one episode each
               (es: greedy actions; hybrid: sampled). Ranks: w = 2 rank - (P - 1) (ties: lower index first);
               ES vote v = sum_j w_j (C_j - W).
    hybrid     the population policy gradient: rtg the return-to-go, adv = (P rtg - sum over members of rtg)
               while alive (the per-time-step population baseline, times P); per step and member
               dz = (p8 - 256 onehot(a)) adv with p8 = floor(256 e / Se); g2 = sum dz^T h,
               dh = W2_m^T dz, dc = dh [c > 0], dpre = H dc - sum(dc), g1 = sum dpre obs^T (each member at its
               own weights; the standardization's scale treated as a constant). g is shifted right until
               |g| < 2^20, so that its squares fit.
    mix        both votes normalized to RMS 256 (Q8), r = isqrt(mean v^2) (ES: over the probed trits):
               q = floor(v_es (256 - L) / r_es) + floor(-g L / r_pg); L = 128 is lambda 0.5. es, or g = 0:
               q = floor(256 v_es / r_es).
    update     where updated (es: the block; hybrid: every trit): a = rshr((256 - G) a + G q, 8);
               W = clip(W + [a > TAU] - [a < -TAU]); a = 0 where a trit moved. G follows the float version's
               cosine schedule from G0 to G0 / 10 over GENS generations (cos by the same polynomial).

PRNG streams (tern's rand32(shape, seed, ctr)): init W1 (seed, 0), W2 (seed + 1, 0); generation g's noise
(seed, 1 + g) and (seed + 1, 1 + g) shaped (P / 2, H, 2), (P / 2, 3, H); its starts (seed + 2, g); its action
draws (seed + 3, g T + t); evaluation episode starts (seed + 4, 0).

    uv run python evo/int_rl.py run --gens 20 --method hybrid       # trace + trits (the tern program's output)
    uv run python evo/int_rl.py full --method hybrid --gens 400      # a study run: curve, json in runs/evo
"""

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ternary.paths import RUNS  # noqa: E402
from evo.int_es import rand32, steps  # noqa: E402  (tern's rand32; +-1 steps with probability a / 2^32)
from tern.intref import iexp  # noqa: E402  (tern's iexp: Q16 <= 0 -> Q30)

S = 1 << 20                      # Q20
PI = 3294199                     # round(pi S)
PI_2 = 1647099                   # round(pi S / 2)
GR = 2621                        # round(0.0025 S)
VMAX = 73400                     # round(0.07 S)
PMIN, PMAX, GOAL = -1258291, 629146, 524288     # -1.2, 0.6, 0.5
P0, PSPAN = -629146, 209715      # starts uniform in [-0.6, -0.4)
OFF, SPAN = 314573, 943718       # observation 1: 127 (p + 0.3) / 0.9
A0 = 2863311531                  # 2/3 * 2^32: init density of nonzero trits


def rshr(v, s):
    return (v + (1 << (s - 1))) >> s


def icos(x):
    """cos(x / S) in Q20 for an int64 array x (any |x| <= 2 pi S)."""
    ax = np.abs(x)
    far = ax > PI_2
    y = np.where(far, PI - ax, ax)
    y2 = (y * y) >> 20
    r = np.full(x.shape, S, np.int64)
    for k in (5, 4, 3, 2, 1):
        r = S - (y2 * r) // ((2 * k - 1) * (2 * k) * S)
    return np.where(far, -r, r)


class Car:
    def __init__(self, power=1049):
        self.power = power

    def reset(self, r):
        self.p = P0 + (r * PSPAN >> 32)
        self.v = np.zeros_like(self.p)

    def obs(self):
        o1 = (self.p + OFF) * 127 // SPAN
        o2 = self.v * 127 // VMAX
        return np.stack([o1, o2], -1)

    def step(self, a):
        v = np.clip(self.v + (a - 1) * self.power - (GR * icos(3 * self.p)) // S, -VMAX, VMAX)
        p = np.clip(self.p + v, PMIN, PMAX)
        self.v = np.where((p <= PMIN) & (v < 0), 0, v)
        self.p = p
        return p >= GOAL


def forward(o, W1s, W2s, H):
    """o (M, 2); W1s (M, H, 2), W2s (M, 3, H) -> c, h (M, H), y (M, 3)."""
    pre = (o[:, None, :] * W1s).sum(-1)
    c = H * pre - pre.sum(-1, keepdims=True)
    h = np.maximum(c, 0)
    return c, h, (h[:, None, :] * W2s).sum(-1)


def probs(c, y, H):
    """Integer softmax of the scaled logits: e (Q30) and its row sums."""
    sd = np.maximum(isqrt((c * c).sum(-1) // H), 1)
    zq = (y << 16) // (sd * int(np.sqrt(H)))[:, None]
    e = iexp(zq - zq.max(-1, keepdims=True))
    return e, e.sum(-1)


def isqrt(n):
    """Floor square roots of an int64 array (exact: float estimate, then corrected)."""
    n = np.asarray(n, np.int64)
    r = np.sqrt(n.astype(np.float64)).astype(np.int64)
    r = np.where(r * r > n, r - 1, r)
    r = np.where(r * r > n, r - 1, r)
    r = np.where((r + 1) * (r + 1) <= n, r + 1, r)
    return r


def sample(e, Se, u):
    """Actions from e (M, 3) by 16-bit uniforms u: #{k < 2 : cum_k 2^16 <= u Se}."""
    cum = np.cumsum(e, -1)[:, :2]
    return ((cum << 16) <= (u * Se)[:, None]).sum(-1)


class IntRL:
    def __init__(self, H=64, P=64, A=214748365, U=0, method="es", L=128, G0=77, TAU=64, T=200, power=1049,
                 gens=400, seed=1):
        assert int(np.sqrt(H)) ** 2 == H and (U == 0 or H % U == 0)
        self.H, self.P, self.A, self.U, self.method, self.L = H, P, A, U, method, L
        self.G0, self.TAU, self.T, self.gens, self.seed = G0, TAU, T, gens, seed
        self.car = Car(power)
        self.W1 = steps(rand32((H, 2), seed, 0), A0)
        self.W2 = steps(rand32((3, H), seed + 1, 0), A0)
        self.a1 = np.zeros((H, 2), np.int64)
        self.a2 = np.zeros((3, H), np.int64)
        self.g, self.env_steps = 0, 0

    def rollout(self, W1s, W2s, starts, sampled, g=0, record=False):
        """One episode per member; returns (M,) returns (negative step counts) and the trace."""
        H, M = self.H, len(W1s)
        self.car.reset(starts)
        alive = np.ones(M, np.int64)
        ret = np.zeros(M, np.int64)
        trace = []
        for t in range(self.T):
            o = self.car.obs()
            c, h, y = forward(o, W1s, W2s, H)
            if sampled:
                e, Se = probs(c, y, H)
                a = sample(e, Se, rand32((M,), self.seed + 3, g * self.T + t) >> 16)
            else:
                a = y.argmax(-1)
            if record:
                trace.append((o, a, alive.copy()))
            done = self.car.step(a)
            self.env_steps += int(alive.sum())
            ret -= alive
            alive = alive * (1 - done)
            if not alive.any():
                break
        return ret, trace

    def pg(self, trace, C1, C2):
        """The population policy gradient (g1 (H, 2), g2 (3, H)), descent direction -g."""
        H, P = self.H, self.P
        alive = np.stack([t[2] for t in trace])                      # (T', P)
        rtg = -np.cumsum(alive[::-1], 0)[::-1]
        adv = (P * rtg - rtg.sum(-1, keepdims=True)) * alive
        g1 = np.zeros((H, 2), np.int64)
        g2 = np.zeros((3, H), np.int64)
        for (o, a, _), ad in zip(trace, adv):
            if not ad.any():
                continue
            c, h, y = forward(o, C1, C2, H)
            e, Se = probs(c, y, H)
            p8 = (e << 8) // Se[:, None]
            dz = (p8 - 256 * (a[:, None] == np.arange(3))) * ad[:, None]          # (P, 3)
            g2 += dz.T @ h
            dh = (dz[:, :, None] * C2).sum(1)                                       # (P, H)
            dc = dh * (c > 0)
            dpre = H * dc - dc.sum(-1, keepdims=True)
            g1 += dpre.T @ o
        return g1, g2

    def step(self):
        P, half, H, U, g = self.P, self.P // 2, self.H, self.U, self.g
        hyb = self.method == "hybrid"
        m1 = np.ones((H, 2), np.int64)
        m2 = np.ones((3, H), np.int64)
        if U:
            u0 = g * U % H
            m1[:] = 0
            m2[:] = 0
            m1[u0:u0 + U] = 1
            m2[:, u0:u0 + U] = 1
        d1 = steps(rand32((half, H, 2), self.seed, 1 + g), self.A) * m1
        d2 = steps(rand32((half, 3, H), self.seed + 1, 1 + g), self.A) * m2
        C1 = np.clip(self.W1 + np.concatenate([d1, -d1]), -1, 1)
        C2 = np.clip(self.W2 + np.concatenate([d2, -d2]), -1, 1)
        ret, trace = self.rollout(C1, C2, rand32((P,), self.seed + 2, g), hyb, g, record=hyb)
        rank = np.empty(P, np.int64)
        rank[np.argsort(ret, kind="stable")] = np.arange(P)
        w = 2 * rank - (P - 1)
        v1 = np.tensordot(w, C1 - self.W1, 1)
        v2 = np.tensordot(w, C2 - self.W2, 1)
        n_es = int(m1.sum() + m2.sum())
        r_es = max(int(isqrt(((v1 * v1).sum() + (v2 * v2).sum()) // n_es)), 1)
        q1, q2 = (v1 << 8) // r_es, (v2 << 8) // r_es
        u1, u2 = m1, m2
        if hyb:
            g1, g2 = self.pg(trace, C1, C2)
            mx = max(int(np.abs(g1).max()), int(np.abs(g2).max()))
            if mx > 0:
                k = max(int(mx).bit_length() - 20, 0)
                g1, g2 = rshr(g1, k) if k else g1, rshr(g2, k) if k else g2
                r_pg = max(int(isqrt(((g1 * g1).sum() + (g2 * g2).sum()) // (g1.size + g2.size))), 1)
                L = self.L
                q1 = (v1 * (256 - L)) // r_es + (-g1 * L) // r_pg
                q2 = (v2 * (256 - L)) // r_es + (-g2 * L) // r_pg
                u1, u2 = np.ones_like(m1), np.ones_like(m2)
        G = self.G0 * (2 * S + 9 * (S + int(icos(np.array([PI * g // self.gens]))[0]))) // (20 * S)
        flips = 0
        for W, a, q, u in ((self.W1, self.a1, q1, u1), (self.W2, self.a2, q2, u2)):
            na = np.where(u == 1, rshr((256 - G) * a + G * q, 8), a)
            new = np.clip(W + (na > self.TAU) - (na < -self.TAU), -1, 1)
            moved = new != W
            a[:] = np.where(moved, 0, na)
            W[:] = new
            flips += int(moved.sum())
        self.g += 1
        return int(ret.max()), int(ret.sum()), flips

    def evaluate(self, n=100):
        """Mean greedy return over n episodes (fixed starts: stream (seed + 4, 0)), as a sum of ints."""
        W1s = np.broadcast_to(self.W1, (n,) + self.W1.shape)
        W2s = np.broadcast_to(self.W2, (n,) + self.W2.shape)
        steps0 = self.env_steps
        ret, _ = self.rollout(W1s, W2s, rand32((n,), self.seed + 4, 0), False)
        self.env_steps = steps0
        return int(ret.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "full"])
    ap.add_argument("--method", choices=["es", "hybrid"], default="hybrid")
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--a", type=int, default=214748365, help="step probability * 2^32 (0.05)")
    ap.add_argument("--units", type=int, default=0)
    ap.add_argument("--lam", type=int, default=128, help="Q8 weight of the policy-gradient vote")
    ap.add_argument("--g0", type=int, default=77)
    ap.add_argument("--tau", type=int, default=64)
    ap.add_argument("--steps", type=int, default=200, help="episode length T")
    ap.add_argument("--power", type=int, default=1049, help="engine power, Q20 (0.001)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(RUNS, "evo", "int_rl_ref"))
    args = ap.parse_args()
    rl = IntRL(H=args.hidden, P=args.pop, A=args.a, U=args.units, method=args.method, L=args.lam, G0=args.g0,
               TAU=args.tau, T=args.steps, power=args.power, gens=args.gens, seed=args.seed)
    if args.cmd == "run":       # the tern program's output, line for line
        for g in range(args.gens):
            best, total, flips = rl.step()
            print(f"gen {g} best {best} total {total} flips {flips}")
        print(f"eval {rl.evaluate()} / 100 episodes")
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        np.save(args.out + "_w1.npy", rl.W1.astype(np.int8))
        np.save(args.out + "_w2.npy", rl.W2.astype(np.int8))
        return
    t0, curve = time.time(), []
    while rl.g < args.gens:
        if rl.g % args.eval_every == 0:
            curve.append(dict(t=round(time.time() - t0, 1), gen=rl.g, env_steps=rl.env_steps, ret=rl.evaluate() / 100))
            print(curve[-1], flush=True)
        rl.step()
    final = rl.evaluate() / 100
    curve.append(dict(t=round(time.time() - t0, 1), gen=rl.g, env_steps=rl.env_steps, ret=final))
    res = dict(method="int-" + args.method, seed=args.seed, final=final, gens=rl.g, env_steps=rl.env_steps,
               seconds=round(time.time() - t0, 1), curve=curve, settings=vars(args))
    os.makedirs(os.path.join(RUNS, "evo"), exist_ok=True)
    name = f"intrl_{args.method}{args.tag}_s{args.seed}.json"
    with open(os.path.join(RUNS, "evo", name), "w") as f:
        json.dump(res, f)
    print(f"FINAL int-rl {args.method}{args.tag} return={final:.2f} env_steps={rl.env_steps:.3g} -> {name}")


if __name__ == "__main__":
    main()
