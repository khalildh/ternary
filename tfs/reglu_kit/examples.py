"""The worked examples of docs/reglu_kit.md, run through the kit and checked against the numbers of
docs/reglu_lens.md and docs/reglu_gates.md (python -m tfs.reglu_kit reproduce [--quick]).

  book      the block-4 book-path transplant (reglu_lens.md section 6): on every held-out leaf, block 4's K/V cache
            entries of BOOK (slot 1) and '+' (slot 3) taken from the other book before the PUBLISH forward make the
            circuit write the other book's label: 72/72 (--quick: the first 12 leaves)
  repair14  the 14-gate repair (reglu_gates.md section 2): 14 kv.quant.V output gates of tick 33 from the clean run
            nested(0 + 12) written into nested(0 + 16): logit(12) = 924,697, logit(4) = 509,833, the root writes 12,
            and (not --quick) the whole run then equals the clean run token for token
  vcache    block 2's V entry at the operand slot from the clean run before position 12's forward
            (reglu_lens.md section 4): logit(12) - logit(4) = +1,421,854
  commit    the proved transplant's states (reglu_lens.md section 9): 108 differing values, and the four commitments
            cdbe259312abfc7f -> 96d38cc44dc1c5be (patched) and 6a407fef260b32fa -> 169e4a0772d1b92e (control); only
            when its widths are present (build/reglu_stark_lens/lens.widths)
"""
import json
import time
from pathlib import Path
from ternary.paths import ROOT
from tfs import actor_mid_data as D
from .core import Task, task_set, donor_of, tick_of

CORRUPT, CLEAN = 'nested:0,16,0@13', 'nested:0,12,0@13'
REPAIR14 = ROOT / 'docs' / 'results' / 'reglu_gates' / 'gates.json'
LENS_STARK = ROOT / 'build' / 'reglu_stark_lens'
EXPECT = dict(book_other_label=72, repair_logit12=924697, repair_logit4=509833, repair_writes='12',
              vcache_margin=1421854, commit_differ=108,
              commit=dict(patched=('cdbe259312abfc7f', '96d38cc44dc1c5be'), control=('6a407fef260b32fa', '169e4a0772d1b92e')))


def book_transplant(kit, tasks, log=None):
    tick = tick_of(6, 'begin')        # the PUBLISH forward's begin tick (37): the prompt's cache is written
    hits = 0
    rows = []
    for t in tasks:
        e = kit.effect(t, tick, 'cache:4.1+cache:4.3', 'resample', donor_of(t, 'other-book'))
        hits += e['donor_hit']
        rows.append((t.key, e['base_token'], e['token'], e['donor_token']))
    return dict(n=len(tasks), writes_other_book=hits, sample=rows[:4])


def repair14(kit, to_end=True):
    gates = json.loads(REPAIR14.read_text())['cuts']['repair_quant_outputs']['gates']
    spec = 'gate:' + ','.join(str(g['wire']) for g in gates)
    e = kit.effect(CORRUPT, 33, spec, 'resample', CLEAN, to_end=to_end)
    lg = dict(e['top_logits'])
    out = dict(gates=len(gates), token=e['token'], logit12=lg.get('12'), logit4=lg['12'] - e['donor_margin'],
               margin_change=e['dmargin'])
    if to_end:
        clean = kit.trace(Task.parse(CLEAN.split('@')[0]))
        plen = len(clean.task.prompt)     # the prompts differ (16 vs 12 at position 5); everything after must match
        out['whole_run_equals_clean'] = e['tokens'][plen:] == [D_name(t) for t in clean.tokens][plen:]
        out['tokens'] = len(e['tokens'])
        out['published'] = e['tokens'][-2] if len(e['tokens']) > 1 else None
    return out


def D_name(t):
    from .core import name
    return name(t)


def vcache(kit):
    e = kit.effect(CORRUPT, 73, 'cache:2.5.V', 'resample', CLEAN)
    return dict(token=e['token'], logit12_minus_logit4=e['donor_margin'], edits=e['state_edits'])


def commitments(kit, log=print):
    from .prove import prove_patch
    s = LENS_STARK
    r = prove_patch(kit, CORRUPT, 73, 'cache:2.5.V', 'resample', CLEAN, ticks=7, out=ROOT / 'build' / 'reglu_kit' / 'commit7',
                    rprog=s / 'inline.rprog', widths=s / 'lens.widths', setup=s / 'lens.setup', prove=False, log=log)
    c = r['commitments']
    return dict(differ=r['start_states_differ']['differ'], ports=sorted(r['start_states_differ']['ports']),
                patched=(c['patched']['start'][:16], c['patched']['end'][:16]),
                control=(c['control']['start'][:16], c['control']['end'][:16]), covered=r['covered'])


def reproduce(kit, quick=False, log=print):
    t0 = time.time()
    rep = {}
    leaves = task_set('leaf-test')
    if quick:
        leaves = leaves[:12]
    b = book_transplant(kit, leaves, log)
    rep['book'] = dict(b, expect=len(leaves), match=b['writes_other_book'] == len(leaves))
    log(f"book transplant: {b['writes_other_book']}/{b['n']} ({time.time() - t0:.0f} s)")
    r = repair14(kit, to_end=not quick)
    m = r['token'] == EXPECT['repair_writes'] and r['logit12'] == EXPECT['repair_logit12'] and \
        r['logit4'] == EXPECT['repair_logit4'] and r.get('whole_run_equals_clean', True)
    rep['repair14'] = dict(r, match=bool(m))
    log(f"repair14: {r} ({time.time() - t0:.0f} s)")
    v = vcache(kit)
    rep['vcache'] = dict(v, match=v['logit12_minus_logit4'] == EXPECT['vcache_margin'] and v['token'] == '12')
    if (LENS_STARK / 'lens.widths').exists() and (LENS_STARK / 'inline.rprog').exists():
        c = commitments(kit, log)
        rep['commit'] = dict(c, match=c['differ'] == EXPECT['commit_differ'] and tuple(c['patched']) ==
                             EXPECT['commit']['patched'] and tuple(c['control']) == EXPECT['commit']['control'])
    else:
        rep['commit'] = dict(skipped=f'no widths at {LENS_STARK}', match=True)
    rep['all_match'] = all(v['match'] for v in rep.values() if isinstance(v, dict))
    rep['seconds'] = round(time.time() - t0, 1)
    return rep
