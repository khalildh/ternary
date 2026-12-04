"""CPU integer-only shared triadic FFN recurrence and controlled benchmark.

Uses intref_hybrid's actual quantized forward, straight-through integer backward,
and SRM integer optimizer. No float tensor training and no GPU backend.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import resource
import time
from pathlib import Path

import numpy as np
from tern import intref_hybrid as IH


class LoopedTrainer(IH.Trainer):
    """Attention once; shared norm/xy/C repeated on the evolving residual.

    alpha is Q16 1/sqrt(K), rounded DOWN via isqrt. Each iteration has its own
    tape and stochastic-error stream; shared gradients sum before ONE update.
    K=1 delegates verbatim, including the baseline's RNG stream and clamps.
    Experimental reference path only; no native/Metal decoder change.
    """
    def __init__(self, cfg, par, *, iterations=1, **kwargs):
        if iterations not in (1, 2, 4):
            raise ValueError('iterations must be 1, 2, or 4')
        if cfg.FK or cfg.NE or kwargs.get('lora') or kwargs.get('rot'):
            raise ValueError('loop experiment supports dense triadic FFNs only')
        super().__init__(cfg, par, **kwargs)
        self.iterations = iterations
        self.alpha_q16 = math.isqrt((1 << 32) // iterations)

    def _ffn_forward(self, L, l, xm):
        if self.iterations == 1:
            return super()._ffn_forward(L, l, xm)
        tape = []
        state = xm
        for _ in range(self.iterations):
            local = {}
            full = super()._ffn_forward(local, l, state)
            state = IH.clampc(state + IH.rshr((full - state) * self.alpha_q16, 16), IH.I32MAX)
            local['loop_output'] = state
            tape.append(local)
        L['loop_tape'] = tape
        return state

    def _ffn_backward(self, G, L, l, dx, se, ctr, tr, sl, t, S):
        if self.iterations == 1:
            return super()._ffn_backward(G, L, l, dx, se, ctr, tr, sl, t, S)
        total = {}
        for r in reversed(range(self.iterations)):
            local = {}
            scaled = IH.rshr(dx * self.alpha_q16, 16)
            propagated = super()._ffn_backward(local, L['loop_tape'][r], l, scaled,
                                               se + (r << 40), ctr, tr, sl, t, S)
            # Preserve the unscaled identity skip; only the FFN delta is scaled.
            dx = IH.satc(dx + (propagated - scaled))
            for name, grad in local.items():
                total[name] = total.get(name, 0) + grad
        G.update({name: IH.satc(grad) for name, grad in total.items()})
        return dx


def wider_width(width, iterations):
    """Nearest integer Fw matching K*D*(F^2+2F) dense forward MACs."""
    target = iterations * (width * width + 2 * width)
    root = math.isqrt(target + 1) - 1
    return min((max(1, root), max(1, root + 1)),
               key=lambda f: abs(f * f + 2 * f - target))


def integer_init(cfg, seed):
    """Integer uniform initialization; stable per-name seeds align common weights.

    Embedding/attention/cube real range about +/- 1/32; code projections about
    +/- 1/sqrt(D). Norms start at exactly 1. All masters, scales and RNG draws ints.
    """
    par = {}
    for name, rows, cols in IH.mat_names(cfg):
        key = int.from_bytes(hashlib.sha256(f'{seed}:{name}'.encode()).digest()[:8], 'little')
        rng = np.random.default_rng(key)
        par[name] = rng.integers(-16384, 16385, (rows, cols), dtype=np.int64)
        amplitude_q32 = ((1 << 48) // math.isqrt(cfg.D << 32)) if name.endswith('.xy') else (1 << 27)
        par[name + '.e'] = np.full(rows, max(1, amplitude_q32 // 64), dtype=np.int64)
    for name in IH.gain_names(cfg):
        par[name] = np.full(cfg.D, 1 << 16, dtype=np.int64)
    return par


def variant(name, width):
    if name == 'current': return width, 1, IH.Trainer
    if name.startswith('loop'): return width, int(name[4:]), LoopedTrainer
    if name.startswith('wide'): return wider_width(width, int(name[4:])), 1, IH.Trainer
    raise ValueError(name)


def make_trainer(name, *, width=16, dim=32, batch=2, length=32, seed=0, steps=400):
    f, k, cls = variant(name, width)
    cfg = IH.Cfg(256, dim, 1, 2, f, 4, batch, length, CQ=45)
    kwargs = dict(seed=seed, steps=steps, warmup=min(20, max(1, steps // 10)))
    if cls is LoopedTrainer: kwargs['iterations'] = k
    return cls(cfg, integer_init(cfg, seed), **kwargs)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(',', ':'), sort_keys=True).encode()).hexdigest()


def boolean_data(seed=20261129, per_label=256):
    """Disjoint balanced examples by depth, held out by whole prompt, no eval()."""
    rng = np.random.default_rng(seed)
    used = set()
    def expression(depth, bits):
        if depth == 0:
            i = int(rng.integers(8))
            return chr(97 + i), int(bits[i])
        a, av = expression(depth - 1, bits)
        b, bv = expression(depth - 1, bits)
        op = '&|^'[int(rng.integers(3))]
        val = (av & bv) if op == '&' else (av | bv) if op == '|' else (av ^ bv)
        return f'({a}{op}{b})', val
    def split(depths, n):
        out = []
        for depth in depths:
            counts = [0, 0]
            while min(counts) < n:
                bits = rng.integers(0, 2, 8)
                expr, ans = expression(depth, bits)
                prompt = ''.join(map(str, bits)) + ':' + expr + '='
                if prompt in used or counts[ans] == n: continue
                used.add(prompt); counts[ans] += 1
                out.append((prompt, str(ans), depth))
        rng.shuffle(out)
        return out
    return {'train': split((1, 2, 3), per_label),
            'test': split((1, 2, 3), 64), 'ood_depth4': split((4,), 128)}


def bool_batch(rows, batch, length):
    x = np.zeros((batch, length), dtype=np.int64)
    y = np.full_like(x, -1)
    for i, (prompt, answer, _) in enumerate(rows):
        bs = list(prompt.encode())
        if len(bs) > length: raise ValueError('Boolean prompt exceeds context')
        x[i, :len(bs)] = bs
        y[i, len(bs) - 1] = ord(answer)
    return x.ravel(), y.ravel()


def evaluate(tr, batches):
    loss = count = correct = 0
    for x, y in batches:
        f = tr.forward(x, y)
        keep = y >= 0
        loss += int(f['loss'].sum()); count += int(keep.sum())
        correct += int((f['logits'].argmax(-1)[keep] == y[keep]).sum())
    return dict(loss_q16_sum=loss, targets=count, nats=loss / count / 65536,
                correct=correct, accuracy=correct / count)


def state_trace(tr, x, y):
    f = tr.forward(x, y)
    rows = []
    for l, tape in enumerate(f['layers']):
        local = tape.get('loop_tape', [tape])
        output = f['layers'][l + 1]['x'] if l + 1 < tr.cfg.NL else f['x']
        for r, item in enumerate(local):
            a = item['xm'].astype(np.float64) / 65536
            b = item.get('loop_output', output).astype(np.float64) / 65536
            rows.append(dict(layer=l, iteration=r + 1, state_rms=float(np.sqrt(np.mean(b*b))),
                             update_rms=float(np.sqrt(np.mean((b-a)**2))),
                             changed_fraction=float(np.mean(b != a))))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', choices=['current', 'loop1', 'loop2', 'loop4', 'wide2', 'wide4'], required=True)
    p.add_argument('--task', choices=['text', 'boolean'], required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--dim', type=int, default=32)
    p.add_argument('--width', type=int, default=16)
    p.add_argument('--batch', type=int, default=2)
    p.add_argument('--text-length', type=int, default=32)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if min(a.steps, a.dim, a.width, a.batch, a.text_length) <= 0 or a.dim % 4:
        p.error('positive sizes required; dim must be divisible by four')
    if a.out.exists(): p.error('output already exists; retain prior results')
    length = a.text_length if a.task == 'text' else 72
    tr = make_trainer(a.variant, width=a.width, dim=a.dim, batch=a.batch, length=length,
                      seed=a.seed, steps=a.steps)
    rng = np.random.default_rng(10000 + a.seed)
    if a.task == 'text':
        data = {}
        for name, limit in [('train', 4 << 20), ('valid', 256 << 10)]:
            with (a.data / f'TinyStoriesV2-GPT4-{name}.txt').open('rb') as f:
                data[name] = f.read(limit)
        metadata = {n: dict(bytes=len(v), sha256=hashlib.sha256(v).hexdigest()) for n, v in data.items()}
        train = np.frombuffer(data['train'], np.uint8).astype(np.int64)
        valid = np.frombuffer(data['valid'], np.uint8).astype(np.int64)
        def batch():
            starts = rng.integers(0, len(train) - length - 1, a.batch)
            w = np.stack([train[s:s+length+1] for s in starts])
            return w[:, :-1].ravel(), w[:, 1:].ravel()
        ev = np.random.default_rng(901)
        windows = [valid[s:s+length+1] for s in ev.integers(0, len(valid)-length-1, 64*a.batch)]
        tests = {'heldout': [(np.stack(windows[i:i+a.batch])[:, :-1].ravel(),
                              np.stack(windows[i:i+a.batch])[:, 1:].ravel())
                             for i in range(0, len(windows), a.batch)]}
    else:
        data = boolean_data()
        metadata = {n: dict(examples=len(v), sha256=digest(v)) for n, v in data.items()}
        def batch():
            rows = [data['train'][i] for i in rng.integers(len(data['train']), size=a.batch)]
            return bool_batch(rows, a.batch, length)
        tests = {}
        for n in ('test', 'ood_depth4'):
            tests[n] = [bool_batch(data[n][i:i+a.batch], a.batch, length)
                        for i in range(0, len(data[n]), a.batch)]
        for depth in (1, 2, 3):
            rows = [r for r in data['test'] if r[2] == depth]
            tests[f'depth{depth}'] = [bool_batch(rows[i:i+a.batch], a.batch, length)
                                    for i in range(0, len(rows), a.batch)]
    initial = {n: evaluate(tr, bs) for n, bs in tests.items() if n in ('heldout', 'test', 'ood_depth4')}
    history = []; sats = {'sat': 0, 'sat_fwd': 0, 'sat_g': 0}; targets = 0
    seen = hashlib.sha256(); start = time.perf_counter()
    for step in range(a.steps):
        x, y = batch(); seen.update(x.astype('<i8').tobytes()); seen.update(y.astype('<i8').tobytes())
        info = tr.step(x, y); targets += info['n']
        for key in sats: sats[key] += info[key]
        if step == 0 or (step + 1) % 50 == 0 or step + 1 == a.steps:
            row = dict(step=step+1, loss_nats=info['loss']/max(1, info['n'])/65536,
                       elapsed=time.perf_counter()-start)
            history.append(row); print(json.dumps(row), flush=True)
    seconds = time.perf_counter()-start
    final = {n: evaluate(tr, bs) for n, bs in tests.items()}
    x, y = next(iter(tests.values()))[0]
    for _ in range(2): tr.forward(x, y)
    timings = []
    for _ in range(9):
        st = time.perf_counter(); tr.forward(x, y); timings.append(time.perf_counter()-st)
    count = sum(tr.st[n].P.size for n in tr.st)
    f, k, _ = variant(a.variant, a.width)
    mac = k * a.dim * (f*f + 2*f)
    match = int(a.variant[-1]) if a.variant.startswith('wide') else k
    raw_states = tr.state()
    for key, value in raw_states.items():
        arr = np.asarray(value)
        if arr.dtype.kind not in 'iuO': raise AssertionError((key, arr.dtype))
    sd = hashlib.sha256()
    for key in sorted(raw_states):
        sd.update(key.encode()); sd.update(np.asarray(raw_states[key], dtype='<i8').tobytes())
    result = dict(config=vars(a) | {'out':str(a.out), 'data':str(a.data), 'length':length},
        device='cpu', arithmetic='integer fixed point forward/backward/SRM; floating point only for reports',
        platform=platform.platform(), numpy=np.__version__, initial=initial, final=final, data=metadata,
        batch_sha256=seen.hexdigest(), state_sha256=sd.hexdigest(), parameters=count,
        optimizer_state_array_bytes=sum(np.asarray(v).nbytes for v in raw_states.values()),
        ffn_width=f, iterations=k, ffn_forward_macs_per_token=mac,
        ffn_mac_match_ratio=mac/(match*a.dim*(a.width*a.width+2*a.width)),
        alpha_q16=getattr(tr, 'alpha_q16', 65536), training_seconds=seconds,
        supervised_targets=targets, input_token_positions=a.steps*tr.cfg.N,
        targets_per_second=targets/seconds, forward_batch_ms_median=1000*float(np.median(timings)),
        peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system()=='Darwin' else 1024),
        saturation_counts=sats, state_trace=state_trace(tr,x,y), history=history)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'out':str(a.out), 'final':final, 'seconds':seconds}), flush=True)


if __name__ == '__main__': main()
