"""Case study: where the learned root loses an out-of-range operand (docs/reglu_lens.md).

For nested(0 + 16, book A) the root writes the child question with 4 instead of 16
(docs/results/actor_mid_cpu/ood_counterexample.json). This drives tfs/reglu_lens.py on the shipped inline circuit:
a survey of the 60 out-of-range cases, clean (0 + 12) vs corrupted (0 + 16) runs, activation patching of K/V
cache entries, source ops and heads in both directions, attention patterns, an exact residual decomposition, exact
attributions, and the static learned-to-compiled boundary. Python: it drives the C/NumPy executors (see reglu_lens).

    python -m tfs.reglu_lens_case [--out build/reglu_lens/case] [--no-survey]
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from . import actor_mid_data as D
from . import reglu_lens as RL

OUT = RL.OUT / 'case'
CLEAN = ['nested', 0, 12, 0]
CORRUPT = ['nested', 0, 16, 0]
WRITE_AT = 13          # the position of the operand token in the child question the root writes
TPT = 6                # microticks per token


def name(t):
    t = int(t)
    if D.NUM <= t < D.LABEL:
        return str(t - D.NUM)
    if t >= D.LABEL:
        return f'label{t - D.LABEL}'
    names = ('BOS ASK GO PUBLISH RET RESULT DONE ERROR QUOTE QEND PAD UNKNOWN BOOK_A BOOK_B BOOK_RAW + = DELEGATE '
             'NEST SIBLINGS CHAIN THEN DEEP').split()
    return names[t]


def ood_cases():
    return [list(c) for c in D.cases()[1]['ood_nested']]


def survey(net, cases):
    """The child question each out-of-range case's root writes (positions 10..14: BOOK a + b QEND)."""
    rows = []
    for case in cases:
        r = RL._Run(net)
        r.run(D.prompt(case), 16)
        child = [name(t) for t in r.tokens[10:15]]
        _, a, b, _ = case
        rows.append(dict(case=case, written=[child[1], child[3]], intended=[str(a), str(b)],
                         in_range_operand_kept=all(w == str(x) for w, x in zip([child[1], child[3]], [a, b]) if x <= 15)))
    return rows


def logits_after(run):
    return run.state['logits'].astype(np.int64)


def summary_logits(lg, clean_tok, corrupt_tok, intended):
    return dict(argmax=name(int(np.argmax(lg))), clean=int(lg[clean_tok]), corrupt=int(lg[corrupt_tok]),
                intended=int(lg[intended]), clean_minus_corrupt=int(lg[clean_tok] - lg[corrupt_tok]))


def through_by_component(prov, through):
    """attribute()'s per-node `through` summed by component (largest magnitude first)."""
    out = {}
    for n, v in through.items():
        c = prov.nodes[n]['component']
        out[c] = out.get(c, 0) + v
    return dict(sorted(out.items(), key=lambda kv: -abs(kv[1])))


def timeline(run, prov):
    """Per microtick of a LensRun: phase, position, changed wires per component and per kind (vs the previous
    microtick)."""
    rows = []
    phases = {p['tick']: p for p in run.phases}
    for i, counts in enumerate(run.node_changes):
        tick = run.first_tick + i
        ph = phases.get(tick, {})
        comp, kind = {}, {}
        for n in np.flatnonzero(counts):
            c = prov.nodes[n]['component']
            comp[c] = comp.get(c, 0) + int(counts[n])
            k = prov.nodes[n]['kind']
            kind[k] = kind.get(k, 0) + int(counts[n])
        rows.append(dict(tick=tick, phase=int(ph.get('phase', -1)), at=int(ph.get('at', -1)),
                         changed=int(run.changed[i]), components=comp, kinds=kind))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--no-survey', action='store_true')
    a = p.parse_args(argv)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    net = RL.LensNetwork.load()
    prov = RL.Provenance()
    report = dict(clean=CLEAN, corrupt=CORRUPT)
    if not a.no_survey:
        report['survey'] = survey(net, ood_cases())
        print('survey', time.time() - t0, flush=True)
    clean = RL.fresh(net, D.prompt(CLEAN), provenance=prov)
    corrupt = RL.fresh(net, D.prompt(CORRUPT), provenance=prov)
    ct, kt = clean.tokens, corrupt.tokens
    first = next(i for i, (x, y) in enumerate(zip(ct, kt)) if x != y and i > 6)
    finish = WRITE_AT * TPT          # finish tick of position WRITE_AT-1: its logits choose the token at WRITE_AT
    start = finish - TPT + 1          # begin tick of position WRITE_AT-1
    clean_tok, corrupt_tok, intended = ct[WRITE_AT], kt[WRITE_AT], D.NUM + 16
    report['runs'] = dict(clean_tokens=[name(t) for t in ct[:16]], corrupt_tokens=[name(t) for t in kt[:16]],
                          first_difference_after_prompt=first, write_position=WRITE_AT, finish_tick=finish,
                          begin_tick=start, clean_ticks=clean.ticks, corrupt_ticks=corrupt.ticks,
                          microticks_changed_wires_mean=float(np.mean(corrupt.changed[1:])))
    assert first == WRITE_AT and all(ct[i] == kt[i] for i in range(WRITE_AT) if i != 5)
    base = summary_logits(corrupt.bank_at(finish)[net.output_wires('logits')], clean_tok, corrupt_tok, intended)
    cbase = summary_logits(clean.bank_at(finish)[net.output_wires('logits')], clean_tok, corrupt_tok, intended)
    report['logits_at_finish'] = dict(corrupt=base, clean=cbase)
    print('runs', time.time() - t0, base, cbase, flush=True)

    def outcome(src, dst, tick, patches=None, flat=None):
        r = RL.replay(net, dst.flat_at(tick) if flat is None else flat, tick, patches={tick: patches} if patches else None,
                      ticks=finish - tick + 1)
        return summary_logits(logits_after(r), clean_tok, corrupt_tok, intended)

    # Sanity: replay without patches reproduces each run's logits exactly.
    assert outcome(None, corrupt, start) == base and outcome(None, clean, start) == cbase

    # 1. K/V cache entries (state inputs at the begin tick of position 12's forward), per layer and position.
    cache = []
    for direction, src, dst in (('denoise', clean, corrupt), ('noise', corrupt, clean)):
        sflat = src.flat_at(start)
        for layer in range(4):
            for pos in range(WRITE_AT):
                idx = np.concatenate([net.port_index(k, (layer, pos)).ravel() for k in ('KT', 'KS', 'VT', 'VS')])
                if np.array_equal(sflat[idx], dst.flat_at(start)[idx]):
                    continue
                flat = dst.flat_at(start).copy()
                flat[idx] = sflat[idx]
                cache.append(dict(direction=direction, layer=layer, position=pos, **outcome(src, dst, start, flat=flat)))
    report['cache_patching'] = cache
    print('cache', time.time() - t0, flush=True)

    # 2. Source ops during position 12's forward, per tick (begin, blocks 1-4, finish), both directions.
    ops = []
    comps = sorted({n['component'] for n in prov.nodes})
    ow = net.packed['ow'].astype(np.int64)
    gate_comp = prov.node_component[prov.wire_node[ow]]
    wires = {c: ow[gate_comp == i] for i, c in enumerate(prov.components)}
    for tick in range(start, finish + 1):
        cb, kb = clean.bank_at(tick), corrupt.bank_at(tick)
        for c in comps:
            w = wires.get(c, np.zeros(0, np.int64))
            if not len(w):
                continue
            diff = w[cb[w] != kb[w]]
            if not len(diff):
                continue
            row = dict(tick=tick, phase=(tick - 1) % TPT, component=c, changed=int(len(diff)))
            row['denoise'] = outcome(clean, corrupt, tick, RL.patch_from(cb, diff))
            row['noise'] = outcome(corrupt, clean, tick, RL.patch_from(kb, diff))
            ops.append(row)
    report['op_patching'] = ops
    print('ops', time.time() - t0, flush=True)

    # 3. Heads: the per-head attention output (attn.mix einsum, H x DH) at each block of position 12's forward.
    mix = next(i for i, n in enumerate(prov.nodes) if n['component'] == 'attn.mix' and n['op'] == 'einsum')
    elems = RL.element_wires(prov, mix)
    heads = []
    for block in range(4):
        tick = start + 1 + block
        cb, kb = clean.bank_at(tick), corrupt.bank_at(tick)
        for h in range(4):
            w = np.array([elems[e] for e in range(h * 32, h * 32 + 32) if e in elems])
            heads.append(dict(block=block + 1, head=h, tick=tick, changed=int(np.sum(cb[w] != kb[w])),
                              denoise=outcome(clean, corrupt, tick, RL.patch_from(cb, w)),
                              noise=outcome(corrupt, clean, tick, RL.patch_from(kb, w))))
    report['head_patching'] = heads
    print('heads', time.time() - t0, flush=True)

    # 4. Attention patterns of position 12's query (probabilities observer, H x N) per block, both runs.
    pattern = []
    pw = net.observer_wires('probabilities')
    for block in range(4):
        tick = start + 1 + block
        for label, run in (('clean', clean), ('corrupt', corrupt)):
            pr = run.bank_at(tick)[pw].reshape(4, -1)[:, :WRITE_AT]
            pattern.append(dict(block=block + 1, run=label, top=[[int(j), int(pr[h, j])] for h in range(4)
                                                                 for j in [int(np.argmax(pr[h]))]],
                                to_operand=[int(pr[h, 5]) for h in range(4)], total=int(pr.sum(axis=1)[0])))
    report['attention'] = pattern

    # 5. Exact residual decomposition of position 12's stream: x_out = x_in + attn + ffn per block (+ skill).
    res = {}
    xm_node = next(i for i, n in enumerate(prov.nodes) if n['component'] == 'attn.residual' and n['op'] == 'clip')
    o_node = next(i for i, n in enumerate(prov.nodes) if n['component'] == 'attn.o' and n['op'] == 'linear')
    for label, run in (('clean', clean), ('corrupt', corrupt)):
        rows = []
        for block in range(4):
            tick = start + 1 + block
            b = run.bank_at(tick)
            x_in = run.flat_at(tick)[net.port_index('x').ravel()]
            attn = b[[RL.element_wires(prov, o_node)[e] for e in range(128)]]
            xm = b[[RL.element_wires(prov, xm_node)[e] for e in range(128)]]
            out_ = b[net.observer_wires('block_residual').ravel()]
            rows.append(dict(block=block + 1, exact_attn=bool(np.array_equal(x_in + attn, xm)),
                             attn_norm1=int(np.abs(attn).sum()), ffn_norm1=int(np.abs(out_ - xm).sum()),
                             x_in_norm1=int(np.abs(x_in).sum())))
        res[label] = rows
    report['residual'] = res

    # 6. Exact attributions. (a) The logit accumulators acc[t] = sum_d codes[d] W[t,d] at the finish tick, cut at
    #    the final norm's codes; (b) the child's copied operand: t[21] (owner 1's question) at its begin tick.
    att = {}
    b = corrupt.bank_at(finish)
    un = next(i for i, n in enumerate(prov.nodes) if n['component'] == 'unembed' and n['op'] == 'linear')
    acc = RL.reduction_gates(net, prov, un, 128)
    stops = RL.output_stops(net, prov, ['final.norm'])
    for tok in (corrupt_tok, clean_tok, intended):
        r = RL.attribute(net, acc[tok], stop=stops, prov=prov)
        att[f'acc[{name(tok)}]'] = dict(value=r['value'], gates=r['gates'], leaves=len(r['leaves']),
                                         sum_exact=sum(k * v for k, v in r['leaves'].values()) == r['value'],
                                         by_kind=RL.aggregate(net, prov, r['leaves'], 'kind'),
                                         top=list(RL.aggregate(net, prov, r['leaves'], 'element').items())[:6],
                                         through=through_by_component(prov, r['through']))
    copy_tick = 21 * TPT + 1
    b = corrupt.bank_at(copy_tick)
    tw = int(net.output_wires('t', 21))
    r = RL.attribute(net, tw, prov=prov)
    att['t[21] (child copy)'] = dict(value=r['value'], token=name(r['value']), gates=r['gates'],
                                     by_component=RL.aggregate(net, prov, r['leaves']),
                                     by_element=list(RL.aggregate(net, prov, r['leaves'], 'element').items())[:6])
    report['attribution'] = att
    print('attribution', time.time() - t0, flush=True)

    # 8. Transplants: block 2's K/V entry of the operand position (layer index 1, position 5) taken from
    #    nested(0 + b) for every b in 0..30, written into the corrupted run's cache before position 12's forward.
    #    Which token does the root then write, and how far is each V entry from the corrupted one (L1 of the
    #    dequantized levels * scale)?
    from .packed_reglu import PackedNetwork
    plain = PackedNetwork(net.packed)
    entry = np.concatenate([net.port_index(k, (1, 5)).ravel() for k in ('KT', 'KS', 'VT', 'VS')])

    def v_entry(flat):
        s = net.typed(flat)
        return s['VT'][1, 5].astype(np.int64) * s['VS'][1, 5][:, None]
    v16 = v_entry(corrupt.flat_at(start))
    trans = []
    for b_ in range(31):
        r = RL._Run(plain)
        r.run(D.prompt(['nested', 0, b_, 0]), 7)   # the prompt only: position 5's K/V are written
        src = net.flat(r.state)
        flat = corrupt.flat_at(start).copy()
        flat[entry] = src[entry]
        o = outcome(None, corrupt, start, flat=flat)
        trans.append(dict(operand=b_, writes=o['argmax'], logit_intended16=o['intended'],
                          v_l1_to_operand16=int(np.abs(v_entry(src) - v16).sum()), v_l1_norm=int(np.abs(v_entry(src)).sum())))
    report['transplant'] = trans
    print('transplant', time.time() - t0, flush=True)

    # 7. The static learned-to-compiled boundary: which learned / model wires compiled gates read.
    bnd = RL.boundary(net, prov)
    report['boundary'] = [dict(source=k[0], reader=k[1], **v) for k, v in bnd.items()]
    report['seconds'] = time.time() - t0
    from .reglu_lens_view import write_viewer
    write_viewer(out / 'viewer.html', dict(
        case=CORRUPT, tokens=[name(t) for t in corrupt.tokens], owners=corrupt.owners, timeline=timeline(corrupt, prov),
        report={k: report[k] for k in ('runs', 'logits_at_finish', 'cache_patching', 'op_patching', 'head_patching',
                                       'attention', 'attribution', 'boundary', 'transplant')}))
    (out / 'case_study.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(dict(runs=report['runs'], logits=report['logits_at_finish']), indent=1))
    return report


if __name__ == '__main__':
    main()
