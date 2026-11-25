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


def run_circuit(p, regs):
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
    if got_steps != steps:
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
