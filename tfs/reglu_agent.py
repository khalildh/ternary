"""The agent's control in the unified tick (docs/reglu_incircuit_learn.md, "The unified program"): the part of
tfs/recurrent_actor.compile_graph that is not the transformer block, in the tick's gates. It covers the actor
controller, the clock's decision (argmax, forced copies, the token / owner / position memories, the mask), the
six-phase microtick machine, the inline skill with its result port and projection, and the latches. The compiled nets
(examples/wire/*.tern, exported as ReGLU levels) are imported gate for gate; the glue between them (packs, takes,
muxes, the projection) is written as compile_graph writes it, op for op.

The transformer block is the tick's F unit, and the logits are the H unit's forward. The cache is addressed by (layer,
owner block, local position), so attention is over the actor's own keys by construction. The delivery mode (inline /
token / zero), one program per mode in the shipped artifacts, is a register here.

Python: it drives the Python lowering (tfs/reglu_block_ops.py) and reads the agent's compiled nets.
"""
from pathlib import Path

import numpy as np

from . import actor_mid_data as D
from . import region
from .compiled_clock import SIGNALS
from .reglu_block_ops import IV, cat, stack

REGS = region.REGS
DMODES = ('inline', 'token', 'zero')


OUT = 1 << 16          # an imported net's outputs are held to +-2^16 (assume: counted in dom)


def import_net(L, net, bind, outs):
    """net (tfs/circuit.Circuit, head-free) evaluated in gates: bind {feature name: IV (scalar)}; outs {key: [net
    output names]} -> {key: IV (len,)}. Unbound features and the position features take the values the net's own
    runner gives them (token 0, position 0: tfs/region.NumericCircuit), and so do its constant wires.

    The nets' own wires carry no intervals: interval arithmetic can't see their bits are bits (eq tests built from
    relu differences), and the bounds it gives explode within a few levels. Their arithmetic is checked at run time
    instead (checked int64, as in the shipped program), and every output is held to +-2^16 by an assume (a value
    outside counts in dom), or to its own domain where given as (names, lo, hi): the enables the glue multiplies by
    are held to bits, so its selects are compile_graph's muxes exactly. This gives the rest of the tick sound
    intervals."""
    v0 = net.inputs(np.zeros(1, np.int64))[:, 0]
    ids = np.empty(net.n, np.int64)
    b = L.b
    fw = dict(zip(net.fnames, net.fw))
    bound = {}
    for name, x in bind.items():
        bound[int(fw[name])] = int(np.asarray(x.w).reshape(-1)[0])
    consts = b.const(v0)
    for w in range(net.n):
        ids[w] = bound.get(w, consts[w])
    for dd in range(1, net.depth + 1):
        w, (lr, lw, lc), (gr, gw, gc), _ = net.by_depth[dd]
        n = len(w)
        if not n:
            continue
        forms = []
        for r_, w_, c_ in ((lr, lw, lc), (gr, gw, gc)):
            k = max(1, int(np.bincount(r_, minlength=n).max(initial=0)))
            W = np.full((n, k), int(b.zero), np.int64)
            C = np.ones((n, k), np.int64)
            order = np.argsort(r_, kind='stable')
            rs = r_[order]
            pos = np.arange(len(rs)) - np.searchsorted(rs, rs)
            W[rs, pos], C[rs, pos] = ids[w_[order]], c_[order]
            forms.append((W, C))
        (LW, LC), (GW, GC) = forms
        ids[w] = b.gate(LW, LC, GW, GC)
    res = {}
    for key, spec in outs.items():
        names, lo, hi = spec if isinstance(spec, tuple) else (spec, -OUT, OUT)
        ws = [net.names[n] for n in names]
        res[key] = L.assume(IV(ids[ws], -(1 << 61), 1 << 61), lo, hi)
    return res


def sources():
    from . import reglu_lens as RL
    from .actor_mid import Skill
    from .compiled_clock import Nets
    actors = region.Nets(RL.source('data') / 'actors', D.V)
    skill = Skill(RL.source('data'))
    clock = Nets(RL.source('clock'))
    ph = Path(RL.source('phase'))
    phase = region.NumericCircuit(ph, 2).net
    result = region.NumericCircuit(ph / 'result', 2).net
    return dict(control=actors.control.net, decision=clock.decision.net, phase=phase, result=result,
                skill=skill.net.net, projection=np.asarray(skill.projection, np.int64), capacity=clock.capacity,
                inline_stage=skill.inline_stage)


def state_spec(N, V, L):
    """the agent's recurrent state outside the transformer: (name, shape, lo, hi), every value as compile_graph's
    state names it (prefix a.). The domains are the values' meanings (tokens, positions and owners within the
    capacity, bits); the executor checks them at every tick, and a value outside stops the run."""
    sig = dict(argmax=(0, V - 1), active=(0, 1), fault=(0, 1), bad_copy=(0, 1), bad_prompt=(0, 1), token=(0, V - 1),
               address=(0, N), owner=(0, N), local=(0, N), next_at=(0, N + 1), forced=(0, 1), skill_forced=(0, 1),
               from_prompt=(0, 1), from_model=(0, 1))
    out = [('phase', (), 0, L + 1), ('at', (), 0, N), ('fault', (), 0, 1), ('budget', (), 0, N),
           ('prompt_length', (), 0, N), ('p', (N,), 0, V - 1), ('t', (N,), 0, V - 1), ('o', (N,), 0, N),
           ('j', (N,), 0, N), ('c', (N,), 0, N), ('regs', (len(REGS),), 0, N), ('pending', (2,), 0, V - 1)]
    out += [('ctx_' + k, (), *sig[k]) for k in SIGNALS]
    out += [('ctx_k', (N,), 0, 1), ('ctx_tail', (7,), 0, V - 1), ('ctx_candidate', (len(REGS),), 0, N),
            ('ctx_before', (len(REGS),), 0, N), ('ctx_live', (), 0, 1), ('ctx_skill', (35,), 0, V - 1),
            ('intervention_target', (), 0, N), ('intervention_delta', (), -31, 31), ('tlast', (), 0, V - 1)]
    return out


def agent_part(L, R_, port, src, logits, dmode, answering, NL, D_):
    """compile_graph's state machine without the transformer. R_ declares a register (name, lo, hi, shape); port
    reads memory; logits: the logits register (V,) IV; dmode: the delivery mode register; answering: this tick
    answers (else every state value holds). Returns (next state {name: IV}, info: the begin / finish / block
    one-hot / next phase / the skill's projected shift)."""
    N, V = src['capacity'], D.V
    s = {}
    for name, shape, lo, hi in state_spec(N, V, NL):
        s[name] = R_('a.' + name, lo, hi, shape)
    zero = L.zeros(())

    def take(x, i):
        return IV(x.w.reshape(-1)[i], x.lo, x.hi)

    def mux(old, new, en):                  # compile_graph's mux: old + en (new - old)
        return L.select(en, new, old)
    regs = {k: take(s['regs'], i) for i, k in enumerate(REGS)}
    ctl = src['control']
    bits = {'forced', 'copy', 'skill_live', 'skill_publish', 'registry_eval', 'registry_close', 'halt'}
    ctl_out = {k: ([k], 0, 1) if k in bits else ([k], 0, V - 1) if k in ('literal', 'registry_token') else
               ([k], 0, N) for k in ctl.names}
    read = import_net(L, ctl, {**regs, 'token': zero, 'at': s['at']}, ctl_out)
    dec_in = {**{f'{p}{i}': take(s[p], i) for p in ('p', 't', 'o', 'j', 'c') for i in range(N)},
              **{f'l{i}': take(logits, i) for i in range(V)}, 'at': s['at'], 'halt': regs['halt'], 'fault': s['fault'],
              'owner': regs['owner'], 'budget': s['budget'], 'prompt_length': s['prompt_length'],
              'pending_valid': take(s['pending'], 0), 'pending_token': take(s['pending'], 1),
              **{k: read[k] for k in ('forced', 'copy', 'source', 'literal')}}
    dom = {nm: (lo, hi) for nm, _, lo, hi in state_spec(N, V, NL)}
    dec = import_net(L, src['decision'], dec_in,
                     {**{k: ([k], *dom['ctx_' + k]) for k in SIGNALS},
                      **{p: ([f'{p}{i}' for i in range(N)], *dom[p]) for p in ('t', 'o', 'j', 'c')},
                      'k': ([f'k{i}' for i in range(N)], 0, 1), 'tail': ([f'tail{i}' for i in range(7)], 0, V - 1)})
    dec = {k: (v.reshape(()) if k in SIGNALS else v) for k, v in dec.items()}
    ph = import_net(L, src['phase'], dict(phase=s['phase'], fault=s['fault'], active=dec['active'],
                                         address=s['ctx_address'], local=s['ctx_local'], token=dec['token']),
                    {**{k: ([k], 0, 1) for k in ('begin', 'finish', 'ready', 'stopped')},
                     'step': (['step'], -OUT, OUT), 'next_phase': (['next_phase'], 0, NL + 1),
                     'block': ([f'block{i}' for i in range(NL)], 0, 1)})
    begin, finish = ph['begin'].reshape(()), ph['finish'].reshape(())
    ready, next_phase = ph['ready'].reshape(()), ph['next_phase'].reshape(())
    block = ph['block']
    is_tok = L.eq(dmode, 1)
    cand = import_net(L, ctl, {**regs, 'token': dec['token'], 'at': s['at']}, ctl_out)
    live = L.select(is_tok, cand['skill_live'], cand['skill_publish']).reshape(())
    newctx = {**{k: dec[k] for k in SIGNALS}, 'k': dec['k'], 'tail': dec['tail'],
              'candidate': stack([cand[k].reshape(()) for k in REGS]), 'before': s['regs'], 'live': live}
    sk = src['skill']
    skillout = import_net(L, sk, {'live': s['ctx_live'], 'token_mode': is_tok,
                                  **{f't{i}': take(s['ctx_tail'], i) for i in range(7)}},
                        {k: ([k], 0, 1) if k == 'valid' else ([k], 0, V - 1) for k in sk.names})
    target, amount = s['intervention_target'], s['intervention_delta']
    rp = src['result']
    delivered = import_net(L, rp, dict(valid=skillout['valid'].reshape(()), value=skillout['sum'].reshape(()),
                                      owner=s['ctx_owner'], target=target, delta=amount),
                         {k: ([k], 0, 1) if k in ('valid', 'rejected') or k.startswith('y') else ([k], 0, V - 1)
                          for k in rp.names})
    y = stack([delivered[f'y{i}'].reshape(()) for i in range(31)])
    delta = L.matmul(y.reshape(1, 31), L.const(src['projection'])).reshape(D_)
    delta = L.mul(delta, bc0(L, L.eq(dmode, 0), D_))                 # (zero mode: x 0; token mode: no shift)
    skillvec = cat([delivered['valid'].reshape(1), skillout['sum'].reshape(1), delivered['delivered'].reshape(1),
                    delivered['token'].reshape(1), y])
    skillphase = L.select(is_tok, finish, take(block, D.CUT))
    nxt = {}
    for k in SIGNALS + ('k', 'tail', 'candidate', 'before', 'live'):
        nxt['ctx_' + k] = mux(s['ctx_' + k], newctx[k], begin)
    nxt['ctx_skill'] = mux(s['ctx_skill'], skillvec, skillphase)
    for k in ('p', 'budget', 'prompt_length', 'intervention_target', 'intervention_delta'):
        nxt[k] = s[k]
    for k in ('t', 'o', 'j', 'c'):
        nxt[k] = mux(s[k], dec[k], begin)
    nxt['phase'] = next_phase
    nxt['fault'] = L.maximum(mux(s['fault'], dec['fault'], ready), L.mul(skillphase, delivered['rejected'].reshape(())))
    nxt['at'] = mux(s['at'], s['ctx_next_at'], finish)
    nxt['regs'] = mux(s['regs'], s['ctx_candidate'], finish)
    pend = stack([delivered['valid'].reshape(()), delivered['token'].reshape(())])
    pend = L.mul(pend, bc0(L, is_tok, 2))
    nxt['pending'] = mux(s['pending'], pend, finish)
    nxt['tlast'] = mux(s['tlast'], s['ctx_token'], finish)
    out = {}
    for name, shape, lo, hi in state_spec(N, V, NL):
        v = mux(s[name], nxt[name], answering)
        out['a.' + name] = L.assume(v, lo, hi) if (v.lo < lo or v.hi > hi) else v
    info = dict(begin=begin, finish=finish, block=block, next_phase=next_phase, stopped=ph['stopped'].reshape(()),
                delta=delta, s=s)
    return out, info


def bc0(L, bit, n):
    return IV(np.broadcast_to(bit.w, (n,)).copy(), bit.lo, bit.hi)

