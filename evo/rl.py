"""Reinforcement learning with ternary policies: evolution strategies against policy gradients.

ES is classically competitive in RL (Salimans et al. 2017): the return arrives at the end of an episode, so
every method estimates its gradient from rollouts anyway. Here a trit-weight policy (obs -> H hidden, trits,
standardized + relu -> actions, trits; no float parameters) is trained on two classic-control tasks,
simulated in numpy for many episodes at once:

  cartpole   CartPole-v1 dynamics (Barto et al. 1983; gym's constants), reward 1 per step, at most 500 steps
  mountaincar  MountainCar-v0 dynamics, -1 per step until the flag, at most 200 steps: the sparsest
  acrobot    Acrobot-v1 dynamics (Sutton 1996, gym's "book" equations, RK4, dt 0.2), reward -1 per step until
             the tip swings above the bar, at most 500 steps: a sparse, delayed signal

Methods (same wall-clock budget, one thread):

  es   member i = the policy with each trit stepped +-1 with probability q (antithetic pairs); fitness = the
       return of one episode with greedy actions; centered ranks weight the steps into a vote per trit, which
       feeds an accumulator (a = (1 - g) a + g v / rms(v); a trit moves one notch where |a| > tau; reset)
  pg   REINFORCE: a batch of episodes with sampled actions, advantage = (return-to-go - batch mean) / std,
       the policy gradient by backprop through the ternary policy, fed to the latent-free accumulator
       (evo/ternary_evo.py LF: the same rule the supervised trainer uses)
  hybrid  ES whose members sample their actions; the ES rank vote and a population policy-gradient vote
       (REINFORCE over all members' episodes, baseline per time step over the population: pop_pg_gradient),
       mixed (1 - lam) : lam, into the ES accumulator (docs/neuroevolution.md round 6); --lam -1: adaptive
  --units U  block ES (es, hybrid): members step only the trits of U hidden units per generation

Reported: the greedy policy's mean return over 100 fresh episodes, against time and environment steps.

    OMP_NUM_THREADS=1 uv run python evo/rl.py --env cartpole --method es --seconds 120 --seed 0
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
from evo.ternary_evo import LF, centered_ranks, cosine, init_trits, standardize, std_backward  # noqa: E402

MAX_STEPS = 500


# ---------------------------------------------------------------- environments (vectorized)

class CartPole:
    obs_dim, n_actions, name = 4, 2, "cartpole"
    scale = np.array([2.4, 3.0, 0.21, 3.0])

    def reset(self, rng, n):
        self.s = rng.uniform(-0.05, 0.05, (n, 4))
        return self.s / self.scale

    def step(self, a):
        x, xd, th, thd = self.s.T
        force = np.where(a == 1, 10.0, -10.0)
        ct, st = np.cos(th), np.sin(th)
        temp = (force + 0.05 * thd ** 2 * st) / 1.1
        thacc = (9.8 * st - ct * temp) / (0.5 * (4.0 / 3.0 - 0.1 * ct ** 2 / 1.1))
        xacc = temp - 0.05 * thacc * ct / 1.1
        tau = 0.02
        self.s = np.stack([x + tau * xd, xd + tau * xacc, th + tau * thd, thd + tau * thacc], 1)
        done = (np.abs(self.s[:, 0]) > 2.4) | (np.abs(self.s[:, 2]) > 12 * 2 * np.pi / 360)
        return self.s / self.scale, np.ones(len(a)), done


class Acrobot:
    obs_dim, n_actions, name = 6, 3, "acrobot"

    def reset(self, rng, n):
        self.s = rng.uniform(-0.1, 0.1, (n, 4))
        return self.obs()

    def obs(self):
        t1, t2, d1, d2 = self.s.T
        return np.stack([np.cos(t1), np.sin(t1), np.cos(t2), np.sin(t2), d1 / (4 * np.pi), d2 / (9 * np.pi)], 1)

    @staticmethod
    def dsdt(s, a):
        m1 = m2 = l1 = 1.0
        lc1 = lc2 = 0.5
        I1 = I2 = 1.0
        g = 9.8
        t1, t2, d1, d2 = s.T
        dd1 = m1 * lc1 ** 2 + m2 * (l1 ** 2 + lc2 ** 2 + 2 * l1 * lc2 * np.cos(t2)) + I1 + I2
        dd2 = m2 * (lc2 ** 2 + l1 * lc2 * np.cos(t2)) + I2
        phi2 = m2 * lc2 * g * np.cos(t1 + t2 - np.pi / 2)
        phi1 = (-m2 * l1 * lc2 * d2 ** 2 * np.sin(t2) - 2 * m2 * l1 * lc2 * d2 * d1 * np.sin(t2)
                + (m1 * lc1 + m2 * l1) * g * np.cos(t1 - np.pi / 2) + phi2)
        ddt2 = (a + dd2 / dd1 * phi1 - m2 * l1 * lc2 * d1 ** 2 * np.sin(t2) - phi2) / (m2 * lc2 ** 2 + I2 - dd2 ** 2 / dd1)
        ddt1 = -(dd2 * ddt2 + phi1) / dd1
        return np.stack([d1, d2, ddt1, ddt2], 1)

    def step(self, a):
        torque = a.astype(np.float64) - 1.0
        s, h = self.s, 0.2
        k1 = self.dsdt(s, torque)
        k2 = self.dsdt(s + h / 2 * k1, torque)
        k3 = self.dsdt(s + h / 2 * k2, torque)
        k4 = self.dsdt(s + h * k3, torque)
        s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        s[:, 0] = (s[:, 0] + np.pi) % (2 * np.pi) - np.pi
        s[:, 1] = (s[:, 1] + np.pi) % (2 * np.pi) - np.pi
        s[:, 2] = np.clip(s[:, 2], -4 * np.pi, 4 * np.pi)
        s[:, 3] = np.clip(s[:, 3], -9 * np.pi, 9 * np.pi)
        self.s = s
        done = -np.cos(s[:, 0]) - np.cos(s[:, 1] + s[:, 0]) > 1.0
        return self.obs(), -np.ones(len(a)), done


class MountainCar:
    """MountainCar-v0 (Moore 1990; gym's constants): reward -1 per step until the car reaches x >= 0.5, at
    most 200 steps. The engine is too weak to climb directly: the car must rock back and forth, and a
    random policy almost never reaches the flag (the sparsest of the three). --power / --max-steps make it
    harder: a weaker engine needs more swings (power 0.0005, 400 steps: the pumping policy takes ~200)."""
    obs_dim, n_actions, name, max_steps, power = 2, 3, "mountaincar", 200, 0.001

    def reset(self, rng, n):
        self.s = np.stack([rng.uniform(-0.6, -0.4, n), np.zeros(n)], 1)
        return self.obs()

    def obs(self):
        return np.stack([(self.s[:, 0] + 0.3) / 0.9, self.s[:, 1] / 0.07], 1)

    def step(self, a):
        p, v = self.s.T
        v = np.clip(v + (a - 1) * self.power - 0.0025 * np.cos(3 * p), -0.07, 0.07)
        p = np.clip(p + v, -1.2, 0.6)
        v = np.where((p <= -1.2) & (v < 0), 0.0, v)
        self.s = np.stack([p, v], 1)
        return self.obs(), -np.ones(len(a)), p >= 0.5


ENVS = {"cartpole": CartPole, "acrobot": Acrobot, "mountaincar": MountainCar}


# ---------------------------------------------------------------- policy

TEMP = 1.0   # pg: logits are multiplied by this (--temp): larger = less random sampling


def policy_logits(obs, W1, W2):
    """obs (..., N, obs_dim); W1 (..., obs_dim, H); W2 (..., H, A) -> logits (..., N, A)."""
    h = np.maximum(standardize(obs @ W1)[0], 0)
    return TEMP * h @ W2 / np.sqrt(W2.shape[-2])


def rollout(env, rng, W1s, W2s, episodes, greedy=True, record=True):
    """Run `episodes` episodes per member. W1s (M, d, H), W2s (M, H, A). Returns returns (M, episodes) and the
    number of environment steps. With greedy=False also the per-step obs, actions, alive masks and rewards
    (for the policy gradient; one member); with record="all", those of every member (M, E, ...)."""
    M = len(W1s)
    obs = env.reset(rng, M * episodes).reshape(M, episodes, -1)
    alive = np.ones((M, episodes), bool)
    ret = np.zeros((M, episodes))
    steps = 0
    trace = []
    for _ in range(getattr(env, "max_steps", MAX_STEPS)):
        z = policy_logits(obs, W1s, W2s)                                    # (M, E, A)
        if greedy:
            a = z.argmax(-1)
        else:
            p = np.exp(z - z.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
            u = rng.random(p.shape[:-1] + (1,))
            a = (p.cumsum(-1) < u).sum(-1).clip(0, p.shape[-1] - 1)
        o2, r, done = env.step(a.reshape(-1))
        r, done = r.reshape(M, episodes), done.reshape(M, episodes)
        if record == "all":
            trace.append((obs.copy(), a.copy(), alive.copy(), r * alive))
        elif not greedy and record:
            trace.append((obs[0].copy(), a[0].copy(), alive[0].copy(), r[0] * alive[0]))
        steps += int(alive.sum())
        ret += r * alive
        alive &= ~done
        obs = o2.reshape(M, episodes, -1)
        if not alive.any():
            break
    return ret, steps, trace


def pg_gradient(trace, W1, W2):
    """REINFORCE gradient of -E[sum_t A_t log pi(a_t | s_t)] with A_t the normalized return-to-go."""
    T = len(trace)
    rew = np.stack([t[3] for t in trace])                                     # (T, E)
    rtg = np.cumsum(rew[::-1], 0)[::-1]
    mask = np.stack([t[2] for t in trace]).astype(np.float64)
    m = mask.sum()
    mu = (rtg * mask).sum() / m
    sd = np.sqrt((((rtg - mu) * mask) ** 2).sum() / m) + 1e-8
    adv = (rtg - mu) / sd * mask
    obs = np.concatenate([t[0] for t in trace])                               # (T E, d)
    act = np.concatenate([t[1] for t in trace])
    adv = adv.reshape(-1)
    keep = adv != 0
    obs, act, adv = obs[keep], act[keep], adv[keep]
    y1, sd1 = standardize(obs @ W1)
    h = np.maximum(y1, 0)
    s = TEMP / np.sqrt(W2.shape[0])
    z = h @ W2 * s
    p = np.exp(z - z.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    dz = p.copy()
    dz[np.arange(len(act)), act] -= 1                                         # d(-log p_a)/dz
    dz *= adv[:, None] / m
    gW2 = h.T @ dz * s
    dh = dz @ W2.T * s
    dp1 = std_backward(dh * (y1 > 0), y1, sd1)
    return obs.T @ dp1, gW2


def pop_pg_gradient(trace, W1s, W2s):
    """The hybrid's policy gradient: REINFORCE on the episodes of the whole ES population, each member's
    gradient taken at its own weights, summed (they differ from the center by a few trit steps).
    The baseline is per time step, the mean return-to-go of all the population's episodes at that step
    (finished ones count 0 from then on), so the advantage is zero while every episode fares the same, and
    the members that reach the goal sooner get positive advantages: the population's diversity supplies the
    exploration that a single sampled policy lacks on sparse rewards."""
    rew = np.stack([t[3] for t in trace])                                     # (T, M, E)
    rtg = np.cumsum(rew[::-1], 0)[::-1]
    mask = np.stack([t[2] for t in trace])
    adv = (rtg - rtg.mean((1, 2), keepdims=True)) * mask
    m = mask.sum()
    sd = np.sqrt((adv ** 2).sum() / m)
    if sd < 1e-8:
        return np.zeros(W1s.shape[1:]), np.zeros(W2s.shape[1:])
    adv /= sd
    M, A = W1s.shape[0], W2s.shape[-1]
    obs = np.stack([t[0] for t in trace], 1).reshape(M, -1, W1s.shape[1])   # (M, T E, d)
    act = np.stack([t[1] for t in trace], 1).reshape(M, -1)
    adv = adv.transpose(1, 0, 2).reshape(M, -1)
    y1, sd1 = standardize(obs @ W1s)
    h = np.maximum(y1, 0)
    s = TEMP / np.sqrt(W2s.shape[1])
    z = h @ W2s * s
    p = np.exp(z - z.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    dz = p - np.eye(A)[act]                                                   # d(-log p_a)/dz
    dz *= adv[..., None] / m
    gW2 = (h.transpose(0, 2, 1) @ dz).sum(0) * s
    dh = dz @ W2s.transpose(0, 2, 1) * s
    dp1 = std_backward(dh * (y1 > 0), y1, sd1)
    return (obs.transpose(0, 2, 1) @ dp1).sum(0), gW2


# ---------------------------------------------------------------- training

def evaluate(env, rng, T, n=100):
    ret, _, _ = rollout(env, rng, T[0][None].astype(np.float64), T[1][None].astype(np.float64), n)
    return float(ret.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=list(ENVS), default="cartpole")
    ap.add_argument("--method", choices=["es", "pg", "hybrid"], required=True)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--episodes", type=int, default=1, help="es: episodes per member")
    ap.add_argument("--q", type=float, default=0.05)
    ap.add_argument("--gamma", type=float)
    ap.add_argument("--tau", type=float)
    ap.add_argument("--batch", type=int, default=16, help="pg: episodes per update")
    ap.add_argument("--stochastic", action="store_true", help="es: members act by sampling, not greedily")
    ap.add_argument("--temp", type=float, default=1.0, help="pg: logit scale of the sampled policy")
    ap.add_argument("--lam", type=float, default=0.5,
                    help="hybrid: weight of the policy-gradient vote (0: stochastic ES, 1: population PG; < 0: "
                         "adaptive, each vote weighted by the RMS of its EMA, i.e. its consistency across generations)")
    ap.add_argument("--units", type=int, default=0,
                    help="es / hybrid: block ES, probing only the trits of this many hidden units per generation "
                         "(their incoming and outgoing trits; units cycle through a permutation)")
    ap.add_argument("--power", type=float, help="mountaincar: engine power (default 0.001)")
    ap.add_argument("--max-steps", type=int, help="episode length (default: the task's)")
    ap.add_argument("--log-every", type=float, default=10)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    global TEMP
    TEMP = args.temp
    if args.gamma is None:
        args.gamma = 0.05 if args.method == "pg" else 0.3
    if args.tau is None:
        args.tau = 0.05 if args.method == "pg" else 0.25
    rng = np.random.default_rng(args.seed)
    erng = np.random.default_rng(10_000 + args.seed)          # evaluation episodes: their own stream
    env, eenv = ENVS[args.env](), ENVS[args.env]()
    for e in (env, eenv):
        if args.power is not None:
            e.power = args.power
        if args.max_steps is not None:
            e.max_steps = args.max_steps
    name_env = args.env + (f"-p{args.power:g}" if args.power is not None else "") + \
        (f"-T{args.max_steps}" if args.max_steps is not None else "")
    T = [init_trits(rng, (env.obs_dim, args.hidden)), init_trits(rng, (args.hidden, env.n_actions))]
    acc = [np.zeros(t.shape) for t in T]
    opt = [LF(t.shape, args.gamma, args.tau) for t in T]
    t0, nxt, env_steps, gens, curve = time.time(), 0.0, 0, 0, []
    order, pos = rng.permutation(args.hidden), 0                  # --units: the hidden units' visiting order
    ema_es, ema_pg = [np.zeros(t.shape) for t in T], [np.zeros(t.shape) for t in T]   # --lam < 0
    lam_hist = []
    while True:
        el = time.time() - t0
        if el >= nxt:
            curve.append(dict(t=round(el, 1), ret=evaluate(eenv, erng, T), env_steps=env_steps, gens=gens,
                              lam=round(float(np.mean(lam_hist[-20:])), 3) if lam_hist else None))
            print(f"  t={el:6.1f}s  return={curve[-1]['ret']:7.1f}  env_steps={env_steps:.3g}  gens={gens}", flush=True)
            nxt += args.log_every
        if el >= args.seconds:
            break
        frac = el / args.seconds
        if args.method in ("es", "hybrid"):
            hyb = args.method == "hybrid"
            P, half = args.pop, args.pop // 2
            if args.units:                                   # block: probe only the trits of a few hidden units
                if pos + args.units > args.hidden:
                    order, pos = rng.permutation(args.hidden), 0
                cols = order[pos:pos + args.units]
                pos += args.units
                blk = [np.zeros(T[0].shape, bool), np.zeros(T[1].shape, bool)]
                blk[0][:, cols] = True
                blk[1][cols, :] = True
            else:
                blk = [np.ones(T[0].shape, bool), np.ones(T[1].shape, bool)]
            members = []
            for W, b in zip(T, blk):
                st = ((rng.random((half,) + W.shape) < args.q) * rng.choice(np.array([-1, 1]), (half,) + W.shape)) * b
                st = np.concatenate([st, -st])
                members.append(np.clip(W[None] + st, -1, 1) - W[None])          # actual changes
            W1s, W2s = T[0][None] + members[0], T[1][None] + members[1]
            ret, n, trace = rollout(env, rng, W1s, W2s, args.episodes, greedy=not (args.stochastic or hyb),
                                    record="all" if hyb else False)
            env_steps += n
            w = centered_ranks(ret.mean(1))
            gam = cosine(args.gamma, frac)
            if hyb:
                gpg = pop_pg_gradient(trace, W1s.astype(np.float64), W2s.astype(np.float64))
            lams = []
            for j in range(2):
                v = np.tensordot(w, members[j], 1)
                vn = v / (np.sqrt(np.mean(v[blk[j]] ** 2)) + 1e-12)
                upd = blk[j]
                if hyb and gpg[j].any():                       # no PG signal (all episodes alike): ES alone
                    u = -gpg[j]
                    un = u / np.sqrt(np.mean(u * u))
                    lam = args.lam
                    if lam < 0:                                # adaptive: weight each vote by its consistency
                        r = 0.1
                        ema_es[j][blk[j]] = (1 - r) * ema_es[j][blk[j]] + r * vn[blk[j]]
                        ema_pg[j] = (1 - r) * ema_pg[j] + r * un
                        c_es, c_pg = np.sqrt(np.mean(ema_es[j] ** 2)), np.sqrt(np.mean(ema_pg[j] ** 2))
                        lam = c_pg / (c_es + c_pg + 1e-12)
                    lams.append(lam)
                    vn = (1 - lam) * vn + lam * un
                    upd = np.ones(T[j].shape, bool)
                a = np.where(upd, (1 - gam) * acc[j] + gam * vn, acc[j])
                new = np.clip(T[j] + (a > args.tau) - (a < -args.tau), -1, 1).astype(np.int8)
                acc[j] = np.where(new != T[j], 0, a)
                T[j] = new
            if lams:
                lam_hist.append(float(np.mean(lams)))
        else:
            _, n, trace = rollout(env, rng, T[0][None].astype(np.float64), T[1][None].astype(np.float64),
                                  args.batch, greedy=False)
            env_steps += n
            g1, g2 = pg_gradient(trace, T[0].astype(np.float64), T[1].astype(np.float64))
            gam = cosine(args.gamma, frac)
            T[0], _ = opt[0].step(T[0], g1, gam)
            T[1], _ = opt[1].step(T[1], g2, gam)
        gens += 1
    final = evaluate(eenv, erng, T)
    res = dict(env=name_env, method=args.method, seed=args.seed, seconds=args.seconds, final=final,
               env_steps=env_steps, gens=gens, curve=curve, settings=vars(args))
    os.makedirs(os.path.join(RUNS, "evo"), exist_ok=True)
    name = f"rl_{name_env}_{args.method}{args.tag}_s{args.seed}.json"
    with open(os.path.join(RUNS, "evo", name), "w") as f:
        json.dump(res, f)
    print(f"FINAL rl {name_env} {args.method}{args.tag} return={final:.1f} env_steps={env_steps:.3g} gens={gens} -> {name}")


if __name__ == "__main__":
    main()
