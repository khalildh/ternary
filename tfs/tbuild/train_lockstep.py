"""The trainer's own train() (examples/int_tensor_trainer.tern), compiled by tlower in fn mode at a tiny shape,
against the interpreter running the same source (examples/train_int_tensor.tern): the printed step lines, the
saved model (save_imodel) and the trit-update states (save_ragged), compared exactly. The model is a builtin
imodel parameter (tlower.tern _imodel), the data a tensor of the token file's values.

Python: it writes the model / data / configuration files, spawns tlower and the interpreter, and runs the
executor (tlower_exec.py)."""
import subprocess
import sys
from pathlib import Path

import numpy as np

from tfs.tbuild import harness, tlower_exec as X
from tern import intops_step
from tern import intref_bwd as BW
from tern import intref_init as I
from tern import intref_trainstep as S

ROOT = harness.ROOT
import os
TRAINER = Path(os.environ['TL_TRAINER']) if os.environ.get('TL_TRAINER') else ROOT / 'examples' / 'int_tensor_trainer.tern'
PROG = TRAINER.parent / 'train_int_tensor.tern'
NORMS = ['attn_norm', 'attn_subln', 'mlp_norm', 'mlp_subln']
LINS = ['q', 'k', 'v', 'o', 'gate', 'up', 'down']
GAIN = (0, 1 << 17)            # the gains' declared domain (writes outside it count into dom)
ESCALE = (1, (1 << 32) - 1)    # the embedding's row scales (within iembed_put's [1, 2^40))
WSCALE = (1, (1 << 19) - 1)    # the BitLinear scales (within clamp_scale's [1, 2^24 - 1])


def setup(out, vocab=8, dim=8, layers=1, heads=2, ffn=8, B=1, T=2, steps=1, ntok=64, seed=1, **kw):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    m = I.init_model(vocab, dim, layers, heads, ffn, seed=seed)
    hp = S.HP(B=B, T=T, steps=steps, warmup=1, eval_every=0, eval_windows=B, seed=3, **kw)
    rng = np.random.default_rng(seed)
    tok = (np.arange(ntok) % vocab + rng.integers(0, 2, ntok)) % vocab
    tok.astype('<u2').tofile(out / 'tok.bin')
    np.savez(out / 'init.npz', **m)
    np.save(out / 'cfg.npy', S.hp_vector(hp))
    np.save(out / 'dsilu.npy', BW.DSILU.astype(np.int64))
    return m, hp, tok


def describe(out, m):
    """the model description for tlower's IM parameter, and the register values"""
    out = Path(out)
    lines, regs = [f"n_heads {int(m['n_heads'])}"], {}
    for k in ('rope', 'silu'):
        np.savetxt(out / f'{k}.txt', np.asarray(m[k], np.int64).reshape(-1), fmt='%d')
        lines.append(f"cints {k} {np.asarray(m[k]).size} {out / f'{k}.txt'}")
    lines.append(f"ints norm {np.asarray(m['norm']).size} {GAIN[0]} {GAIN[1]}")
    regs['M.norm'] = np.asarray(m['norm'], np.int64)
    V, D = m['embed.q'].shape
    lines.append(f"embed {V} {D} {ESCALE[0]} {ESCALE[1]}")
    regs['M.embed.q'] = np.asarray(m['embed.q'], np.int64).reshape(-1)
    regs['M.embed.scale'] = np.asarray(m['embed.scale'], np.int64)
    for i in range(int(m['n_layers'])):
        lines.append('layer')
        for k in NORMS:
            a = np.asarray(m[f'layers.{i}.{k}'], np.int64)
            lines.append(f"lints {k} {a.size} {GAIN[0]} {GAIN[1]}")
            regs[f'M.layers.{i}.{k}'] = a
        for k in LINS:
            c = np.asarray(m[f'layers.{i}.{k}.codes'], np.int64)
            sh, bits = int(m[f'layers.{i}.{k}.shift']), int(m[f'layers.{i}.{k}.bits'])
            lines.append(f"lin {k} {c.shape[0]} {c.shape[1]} {WSCALE[0]} {WSCALE[1]} {sh} {bits}")
            regs[f'M.layers.{i}.{k}.codes'] = c
            regs[f'M.layers.{i}.{k}.scale'] = int(m[f'layers.{i}.{k}.scale'])
    (out / 'model.desc').write_text('\n'.join(lines) + '\n')
    return out / 'model.desc', regs


def compile_train(out, m, hp, tok):
    desc, regs = describe(out, m)
    params = [('M', ('IM', str(desc))), ('cfg', ('L', [int(x) for x in S.hp_vector(hp)])),
              ('train_path', ('T', 'int64', [len(tok)], 0, m['embed.q'].shape[0] - 1)), ('valid_path', ('S',)),
              ('dsilu', ('C', 'int64', [65536], [int(x) for x in BW.DSILU])),
              ('out_model', ('S',)), ('out_state', ('S',))]
    regs['train_path'] = np.asarray(tok, np.int64)
    tp = 'examples' if not os.environ.get('TL_TRAINER') else str(TRAINER.parent) + ':examples'
    p = X.compile_tick(TRAINER, 'train', params, Path(out) / 'tl', fn=True, timeout=7200,
                       env=dict(os.environ, TERN_PATH=tp))
    return p, regs


def run_interp(out):
    out = Path(out)
    args = [str(out / n) for n in ('init.npz', 'cfg.npy', 'tok.bin', 'tok.bin', 'dsilu.npy', 'model_out.npz',
                                   'state_out.npy')]
    tp = 'examples' if not os.environ.get('TL_TRAINER') else str(TRAINER.parent) + ':examples'
    r = subprocess.run([sys.executable, '-m', 'tern', str(PROG), *args], capture_output=True, text=True, cwd=ROOT,
                       timeout=7200, env=dict(os.environ, TERN_PATH=tp))
    if os.environ.get('TL_TRAINER'):
        (out / 'interp_stdout.txt').write_text(r.stdout)
    if r.returncode:
        raise RuntimeError(f'interpreter failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}')
    steps = [[int(x) for x in ln.split()[1:]] for ln in r.stdout.splitlines() if ln.startswith('step ')]
    return steps, dict(np.load(out / 'model_out.npz')), intops_step.load_ragged(out / 'state_out.npy')


def check_timing(p, state_prefixes=()):
    """the compared outputs (step lines, saves, the compared state) must not depend on clock_ns"""
    t = X.timing_outputs(p)
    bad = sorted(n for n in t if n.startswith('print.0.') or n.startswith('save.') or
                 any(n.startswith(q) for q in state_prefixes))
    if bad:
        raise RuntimeError(f'compared outputs depend on clock_ns: {bad[:10]}')
    return t


def run_circuit(p, regs):
    check_timing(p)
    ex = X.TickExec(p)
    for k, v in regs.items():
        ex.set_reg(k, v)
    o = ex.tick()
    assert not ex.faults.any(), dict(zip(X.FAULTS, ex.faults.tolist()))
    dom = int(ex.regs[ex.ri['dom']])
    return o, dom


def compare(o, dom, steps, model, states):
    """the differences (empty: exact)"""
    bad = []
    if dom != 0:
        bad.append(f'dom {dom}')
    prints = {}
    for k, v in o.items():
        if k.startswith('print.'):
            _, i, j = k.split('.')
            prints.setdefault(int(i), {})[int(j)] = int(np.asarray(v).reshape(-1)[0])
    got_steps = [[prints[i][j] for j in sorted(prints[i])] for i in sorted(prints) if len(prints[i]) == 6]
    if steps is not None and got_steps != steps:
        bad.append(f'steps {got_steps} vs {steps}')
    saves = {}
    for k, v in o.items():
        if k.startswith('save.'):
            _, n, key = k.split('.', 2)
            saves.setdefault(int(n), {})[key] = np.asarray(v).reshape(-1)
    sm, ss = saves[min(saves)], saves[max(saves)]
    for key, a in model.items():
        if key not in sm:
            bad.append(f'model {key} missing')
        elif not np.array_equal(np.asarray(a, np.int64).reshape(-1), sm[key]):
            w = np.asarray(a, np.int64).reshape(-1)
            bad.append(f'model {key}: {sm[key][:6].tolist()} vs {w[:6].tolist()}')
    st = [ss[str(i)] for i in range(len(states))] if all(str(i) in ss for i in range(len(states))) else []
    if len(st) != len(states):
        bad.append(f'states: {len(st)} vs {len(states)}')
    for i, (a, b) in enumerate(zip(st, states)):
        if not np.array_equal(a, b):
            bad.append(f'state {i}: {a[:8].tolist()} vs {np.asarray(b)[:8].tolist()}')
    return bad


if __name__ == '__main__':
    out = Path(sys.argv[1])
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    m, hp, tok = setup(out, steps=steps)
    p, regs = compile_train(out, m, hp, tok)
    print('gates', p['gates'], flush=True)
    o, dom = run_circuit(p, regs)
    ref = run_interp(out)
    print(compare(o, dom, *ref) or 'exact')


# ---- the tick form: one training step per tick, the state in registers ---------------------------

def compile_train_tick(out, m, hp, tok, state_file=None):
    desc, regs = describe(out, m)
    params = [('M', ('IM', str(desc))), ('cfg', ('L', [int(x) for x in S.hp_vector(hp)])),
              ('train_path', ('T', 'int64', [len(tok)], 0, m['embed.q'].shape[0] - 1)), ('valid_path', ('S',)),
              ('dsilu', ('C', 'int64', [65536], [int(x) for x in BW.DSILU])),
              ('out_model', ('S',)), ('out_state', ('S',))]
    regs['train_path'] = np.asarray(tok, np.int64)
    if state_file is None:
        # the embedding's row scales as the step keeps them (the model's declared domain): ES and TM's copy
        state_file = Path(out) / 'state.doms'
        state_file.write_text(f'ES {ESCALE[0]} {ESCALE[1]}\nTM.ES {ESCALE[0]} {ESCALE[1]}\n')
    extra = [f'budget={hp.steps + 1}', f'state={state_file}']
    tp = 'examples' if not os.environ.get('TL_TRAINER') else str(TRAINER.parent) + ':examples'
    p = X.compile_tick(TRAINER, 'train', params, Path(out) / 'tlt', fn=False, timeout=7200,
                       env=dict(os.environ, TERN_PATH=tp), extra=extra)
    return p, regs


def model_regs(ex, m):
    """the model as the circuit's state registers hold it (the npz's keys)"""
    def r(name):
        return np.asarray(ex.regs[ex.ri[name]:ex.ri[name] + ex.rsize[name]], np.int64)
    # (the embedding the step trains is E8 / ES: put into the model once, at the end)
    out = {'embed.q': r('s.E8'), 'embed.scale': r('s.ES'), 'norm': r('s.M.norm')}
    for i in range(int(m['n_layers'])):
        for k in NORMS:
            out[f'layers.{i}.{k}'] = r(f's.M.layers[{i}].{k}')
        for k in LINS:
            out[f'layers.{i}.{k}.codes'] = r(f's.M.layers[{i}].{k}.w')
            out[f'layers.{i}.{k}.scale'] = r(f's.M.layers[{i}].{k}.scale')
    return out


def tick_lockstep(out, m, hp, tok, p, regs):
    """runs the ticks; after every step the model, the trit-update states and the step line against the Python
    reference stepped as many times (tern/intref_trainstep.py, bit-identical to the interpreter by
    tests/test_train_int_tensor.py), and at the end the saves against the interpreter's files"""
    check_timing(p, ('s.M.', 's.states'))
    ex = X.TickExec(p)
    for k, v in regs.items():
        ex.set_reg(k, v)
    tr = S.Trainer(m, hp, Path(out) / 'tok.bin', Path(out) / 'tok.bin')
    bad, t = [], 0
    for _tick in range(hp.steps + 3):
        o = ex.tick()
        assert not ex.faults.any(), dict(zip(X.FAULTS, ex.faults.tolist()))
        if o['go'] == 1:
            t += 1
            r = tr.step()
            want = [t, r['loss_sum'], r['tokens'], r['flips'], r['sat'], r['changed']]
            got = [int(np.asarray(o[f'print.0.{j}']).reshape(-1)[0]) for j in range(6)]
            if got != want:
                bad.append(f'step {t}: {got} vs {want}')
            ref = tr.model_dict()
            for key, a in model_regs(ex, m).items():
                if not np.array_equal(a, np.asarray(ref[key], np.int64).reshape(-1)):
                    bad.append(f'step {t}: model {key}')
            for i in range(int(m['n_layers'])):
                for jj, k in enumerate(LINS):
                    s0 = tr.states[i, k]
                    site = 7 * i + jj
                    acc = np.asarray(ex.regs[ex.ri[f's.states[{site}].acc[0]']:ex.ri[f's.states[{site}].acc[0]'] +
                                             ex.rsize[f's.states[{site}].acc[0]']])
                    sv = [int(ex.regs[ex.ri[f's.states[{site}].s[{q}]']]) for q in range(5)]
                    if not np.array_equal(acc, s0.acc.reshape(-1)) or sv != [s0.t, s0.flips, s0.rms_q, s0.K, s0.S]:
                        bad.append(f'step {t}: state {i}.{k}')
        if o['done'] == 1:
            dom = int(ex.regs[ex.ri['dom']])
            steps, model, states = run_interp(out)
            for b in compare(o, dom, None, model, states):     # (the step lines: per tick above)
                bad.append('end: ' + b)
            return t, bad
    bad.append('no done tick')
    return t, bad

