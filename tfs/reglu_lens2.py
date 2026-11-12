"""Exact mechanisms of the recurrent ReGLU toy, at the tensor level (docs/reglu_lens.md, sections 6-9).

Python, not tern: it reads the trained checkpoint and the circuit's .npz archive with NumPy and drives the C wire-bank
executor of tfs/reglu_lens.py, none of which tern can load.

The circuit is the integer transformer of tern/intref_hybrid_decode.py lowered gate by gate (the rebuilt program
hashes to the shipped one, docs/reglu_lens.md section 1), so every integer of the forward is a wire value of the
circuit. `Model.forward` recomputes one position's forward exactly (the logits equal both Decoder.forward_rows and
the circuit's logits register: tests/test_reglu_lens2.py) and exposes every intermediate tensor as a named site that
can be read or replaced. The analyses run here because a tensor-level replay of one forward takes milliseconds,
against ~0.1 s per microtick for the 6.09M-wire bank; the decisive interventions are re-run on the shipped circuit.

Sites of a block l (the residual units are Q16):
    x       the block's input residual (D)            q, k, v   the projections after RoPE / quantization (D)
    probs   the attention probabilities (H, n)        O         the attention output per head before the int8 quant (H, DH)
    attn    the attention's residual write: xm - x    xm        the residual after attention (D)
    pp      the FFN's code projections (2F)           xy        the FFN's F*F pair activations (the units)
    ffn     the FFN's residual write: out - xm        inject    the skill's result vector (block CUT only, D)
    y       the skill's 31 one-hot result wires       out       the block's output residual (D)
and after the last block: final (the norm's int8 codes, D) and logits (V).
"""
import json
from fractions import Fraction
from pathlib import Path
import numpy as np
from tern import intref as R
from tern import intref_hybrid as H
from tern import intref_hybrid_decode as HD
from tern import intref_train as RT
from . import actor_mid_data as D
from . import reglu_lens as RL

I64 = np.int64
RESULTS = RL.ROOT / 'docs' / 'results' / 'reglu_lens'


def name(t):
    t = int(t)
    if D.NUM <= t < D.LABEL:
        return str(t - D.NUM)
    if t >= D.LABEL:
        return f'label{t - D.LABEL}'
    names = ('BOS ASK GO PUBLISH RET RESULT DONE ERROR QUOTE QEND PAD UNKNOWN BOOK_A BOOK_B BOOK_RAW + = DELEGATE '
             'NEST SIBLINGS CHAIN THEN DEEP').split()
    return names[t]


class Cache:
    """The K/V cache of one actor's positions (levels int8 and scales int32 per layer, position, head)."""

    def __init__(self, cfg, n):
        shp = (cfg.NL, n, cfg.H, cfg.DH)
        self.KT, self.VT = np.zeros(shp, np.int8), np.zeros(shp, np.int8)
        self.KS, self.VS = np.zeros(shp[:3], np.int32), np.zeros(shp[:3], np.int32)

    def copy(self):
        c = Cache.__new__(Cache)
        for k in ('KT', 'VT', 'KS', 'VS'):
            setattr(c, k, getattr(self, k).copy())
        return c


class Model:
    """The trained integer hybrid of the toy (d128, 4 blocks, 4 heads, F8, KVQ4) with the skill's frozen result port."""

    def __init__(self, checkpoint=None, data=None, tmax=None):
        cfg, par = HD.load_params(Path(checkpoint or RL.source('checkpoint')))
        self.cfg = cfg
        self.dec = HD.Decoder(cfg, par, tmax=tmax or 160)
        self.projection = np.load(Path(data or RL.source('data')) / 'projection.npy').astype(I64)   # (31, D)
        self.books = D.BOOKS

    # ------------------------------------------------------------------------------------------------- forward
    def forward(self, cache, pos, tok, y=None, edit=None, capture=None, posn=None, visible=None):
        """The forward of token `tok` at cache slot `pos` (RoPE position posn, default pos), attending to the slots
        `visible` (default 0..pos). y: the skill's 31 result wires (one-hot of the sum, or None: no skill), added after
        block CUT as y @ projection. edit(layer, site, value) -> value replaces a site's value (None keeps it);
        capture: a dict filled with {(layer, site): value}. Writes this position's K/V into `cache`. Returns the
        logits (V,)."""
        cfg, dec = self.cfg, self.dec
        Dm, Hh, DH = cfg.D, cfg.H, cfg.DH
        posn = pos if posn is None else posn
        vis = np.arange(pos + 1) if visible is None else np.asarray(visible)

        def site(l, s, v):
            if edit is not None:
                r = edit(l, s, v)
                if r is not None:
                    v = np.asarray(r, I64).reshape(np.shape(v))
            if capture is not None:
                capture[(l, s)] = np.array(v, I64)
            return v

        def note(l, s, v):              # read-only sites (the quantizers' scales)
            if capture is not None:
                capture[(l, s)] = np.array(v, I64)

        x = H.embed(dec.W8['E'], dec.e['E'], np.array([tok]))
        P = np.array([posn])
        for l in range(cfg.NL):
            x = site(l, 'x', x)
            hq, ha, _ = RT.inorm(x, dec.g[f'{l}.ga'], cfg.D0)
            qkv = H.lin(hq, ha, dec.W8[f'{l}.qkv'], dec.e[f'{l}.qkv'], 20, H.QKV_MAX)
            q = site(l, 'q', dec.rope_rows(qkv[:, :Dm], P, True, l))
            k = site(l, 'k', H.kv_quant(dec.rope_rows(qkv[:, Dm:2 * Dm], P, False, l), dec.c))
            v = site(l, 'v', H.kv_quant(qkv[:, 2 * Dm:], dec.c))
            for z, Tc, Sc in ((k, cache.KT, cache.KS), (v, cache.VT, cache.VS)):
                n_, s_ = dec.scale_levels(z.reshape(Hh, DH))
                Tc[l, pos] = n_
                Sc[l, pos] = s_
            kt, ks = cache.KT[l, vis].astype(I64), cache.KS[l, vis].astype(I64)      # (n, H, DH), (n, H)
            d = np.einsum('hd,nhd->hn', q.reshape(Hh, DH), kt) * ks.T
            S = H.rshr(d * H.isq(DH), 23)
            mx = S.max(axis=-1, keepdims=True)
            e = R.iexp(S - mx)
            p = site(l, 'probs', H.qprobs(e, e.sum(axis=-1, keepdims=True), H.PBITS))
            pw = p * cache.VS[l, vis].astype(I64).T
            O = np.einsum('hn,nhd->hd', pw, cache.VT[l, vis].astype(I64))
            O = site(l, 'O', H.clampc(H.rshr(O, H.PBITS - 4), H.I32MAX))
            o8, ao = H.quant(O.reshape(1, Dm))
            note(l, 'o8', o8)
            note(l, 'ao', ao)
            xm = H.lin(o8, ao, dec.W8[f'{l}.o'], dec.e[f'{l}.o'], 16, H.I32MAX, res=x)
            a = site(l, 'attn', xm - x)
            xm = site(l, 'xm', x + a)
            mq, ma, _ = RT.inorm(xm, dec.g[f'{l}.gm'], cfg.D0)
            pp = site(l, 'pp', H.lin(mq, ma, dec.W8[f'{l}.xy'], dec.e[f'{l}.xy'], 16, H.P_MAX))
            _, c8, ac, _ = H.gated_codes(pp, cfg, None)
            xy, axy = H.pair(c8, ac, cfg)
            note(l, 'axy', axy)
            xy = site(l, 'xy', xy)
            out = H.cube(xy, axy, dec.W8[f'{l}.C'], dec.e[f'{l}.C'], xm, cfg)
            f = site(l, 'ffn', out - xm)
            out = xm + f
            if l == D.CUT and y is not None:
                yy = site(l, 'y', np.asarray(y, I64).reshape(31))
                inj = site(l, 'inject', yy @ self.projection)
                out = H.clampc(out + inj, H.I32MAX)
            x = site(l, 'out', out)
        fq, fa, _ = RT.inorm(x, dec.g['gf'], cfg.D0)
        site(cfg.NL, 'final', fq)
        note(cfg.NL, 'fa', fa)
        lg = H.lin(fq, fa, dec.W8['E'], dec.e['E'], 16, H.I32MAX)[0]
        return site(cfg.NL, 'logits', lg)

    # ---------------------------------------------------------------------------------------------- leaf tasks
    def leaf(self, a, b, book, s=None, edit=None, capture=None, edit_prompt=None, cache=None):
        """A direct leaf `BOS BOOK a + b =` then PUBLISH (position 6), whose forward gets the skill's result one-hot
        of s (default a + b; s=-1: no skill) after block 2. Returns (logits of the PUBLISH forward, the cache).
        edit_prompt(position, layer, site, value) edits the prompt positions' forwards; `cache`: start from it
        instead (positions 0..5 already written)."""
        toks = D.leaf(a, b, book) + [D.PUBLISH]
        if cache is None:
            cache = Cache(self.cfg, 7)
            for i, t in enumerate(toks[:6]):
                self.forward(cache, i, t, edit=None if edit_prompt is None else
                             (lambda l, st, v, i=i: edit_prompt(i, l, st, v)))
        s = a + b if s is None else s
        y = None if s < 0 else np.eye(31, dtype=I64)[s]
        lg = self.forward(cache, 6, D.PUBLISH, y=y, edit=edit, capture=capture)
        return lg, cache

    def label(self, s, book):
        return D.encoded(s, book)


def leaf_cases(split='test'):
    """The held-out direct leaves (72: 36 operand pairs x books A, B) or the training ones."""
    train, tests = D.cases()
    return [tuple(c[1:4]) for c in (tests['leaf'] if split == 'test' else train) if c[0] == 'leaf']


def argmax(lg):
    return int(np.argmax(lg))


# ------------------------------------------------------------------------------------- 1. the leaf mechanism
BLOCK3, BLOCK4 = 2, 3          # layer indices of blocks 3 and 4
PUBLISH_AT = 6                 # the PUBLISH position of a direct leaf: its forward predicts the label


class Leaves:
    """The held-out direct leaves with every site of their PUBLISH forward captured, and their prompt caches."""

    def __init__(self, model, cases=None):
        self.m = model
        self.cases = list(cases or leaf_cases())
        self.caps, self.caches, self.logits = {}, {}, {}
        for c in self.cases:
            cap = {}
            self.logits[c], self.caches[c] = model.leaf(*c, capture=cap)
            self.caps[c] = cap

    def target(self, c, s=None):
        return D.encoded(c[0] + c[1] if s is None else s, c[2])

    def outcome(self, c, edit=None, cache=None, s=None):
        lg, _ = self.m.leaf(*c, s=s, edit=edit, cache=(cache or self.caches[c]).copy())
        return argmax(lg)

    def swap(self, donor, sites=(), cache_entries=(), parts=None, inject_donor_sum=False):
        """Resample patching: every case's PUBLISH forward with `sites` [(layer, site)] (or only the elements `parts`
        {(layer, site): indices}) and the cache entries [(layer, position)] (K and V) taken from donor(case). Counts
        the cases that write the case's own label and the donor's (per book)."""
        own, don, n = [0, 0], [0, 0], 0
        for c in self.cases:
            d = donor(c)
            if d is None:
                continue
            dc = self.caps[d]
            parts_ = dict(parts or {})

            def edit(l, s, v):
                if (l, s) in sites:
                    return dc[(l, s)]
                if (l, s) in parts_:
                    v = v.copy()
                    idx = parts_[(l, s)]
                    v.reshape(-1)[idx] = dc[(l, s)].reshape(-1)[idx]
                    return v
            cache = self.caches[c].copy()
            for layer, pos in cache_entries:
                for k in ('KT', 'KS', 'VT', 'VS'):
                    getattr(cache, k)[layer, pos] = getattr(self.caches[d], k)[layer, pos]
            t = self.outcome(c, edit, cache, s=d[0] + d[1] if inject_donor_sum else None)
            own[c[2]] += t == self.target(c)
            don[c[2]] += t == self.target(d)
            n += 1
        return dict(own=sum(own), donor=sum(don), n=n, own_by_book=own, donor_by_book=don)


def other_book(c):
    return (c[0], c[1], 1 - c[2])


def other_sum(cases):
    """Donor: the next held-out case of the same book with a different sum (a fixed, deterministic choice)."""
    def donor(c):
        same = [d for d in cases if d[2] == c[2] and d[0] + d[1] != c[0] + c[1]]
        return same[(cases.index(c) * 7) % len(same)]
    return donor


def code_shares(lv, layer):
    """Per FFN code (2F) of `layer`: the share of its variance over the held-out leaves explained by the book and by
    the sum (between-group variance / total)."""
    cs = np.array([H.gated_codes(lv.caps[c][(layer, 'pp')], lv.m.cfg, None)[1][0] for c in lv.cases], float)
    books = np.array([c[2] for c in lv.cases])
    sums = np.array([c[0] + c[1] for c in lv.cases])
    tot = cs.var(0)
    mu = cs.mean(0)

    def share(groups):
        means = {g: cs[groups == g].mean(0) for g in set(groups.tolist())}
        return ((np.array([means[g] for g in groups.tolist()]) - mu) ** 2).mean(0) / np.maximum(tot, 1e-9)
    return np.round(share(books), 3).tolist(), np.round(share(sums), 3).tolist()


def margin_terms(m, cap, t, r):
    """Exact decomposition of the label margin M = e_t acc_t - e_r acc_r (acc = the unembedding's integer
    accumulator over the final norm's int8 codes, e the per-token scale: logit_t = rshr(acc_t rshr(a e_t, 24), 16))
    of a PUBLISH forward, by the residual's parts: x2 (blocks 1-2), inject (the skill), attn3 / attn4 per head, ffn3,
    ffn4 per pair (F*F), each the linear part through the final norm at the row's fixed scale, plus the rounding
    terms (the final norm's, and the attention / FFN rescales'). Fractions; the terms sum to M exactly (checked)."""
    dec, cfg = m.dec, m.cfg
    E8, Ee, gf = dec.W8['E'].astype(object), dec.e['E'].astype(object), dec.g['gf'].astype(object)
    w = Ee[t] * E8[t] - Ee[r] * E8[r]                                    # (D,) Python ints
    q = cap[(cfg.NL, 'final')][0].astype(object)
    M = int((w * q).sum())
    x4 = cap[(BLOCK4, 'out')][0]
    v = R.rshr(x4.astype(I64) * dec.g['gf'], 16)
    mabs = int(np.abs(v).max())
    den = Fraction(1, 65536 * mabs)
    coef = w * gf * 127                                                  # the margin per unit of residual (x den)

    def lin(vec):
        return Fraction(int((coef * np.asarray(vec).astype(object)).sum())) * den
    terms = {}
    terms['x2'] = lin(cap[(D.CUT, 'out')][0] - cap[(D.CUT, 'inject')].ravel())
    terms['inject'] = lin(cap[(D.CUT, 'inject')].ravel())
    for layer, tag in ((BLOCK3, '3'), (BLOCK4, '4')):
        # attention: projected_d = rshr(acc_d mult_d, 16), acc_d = sum_e o8_e W[d, e] split by head
        o8 = cap[(layer, 'o8')][0].astype(object)
        mult = R.rshr(cap[(layer, 'ao')].astype(I64)[:, None] * dec.e[f'{layer}.o'][None, :].astype(I64), 24)[0]
        Wo = dec.W8[f'{layer}.o'].astype(object)
        attn = cap[(layer, 'attn')][0]
        head_vecs = [np.array([(Fraction(int(a) * int(mu), 65536)) for a, mu in
                               zip((Wo[:, h * cfg.DH:(h + 1) * cfg.DH] * o8[h * cfg.DH:(h + 1) * cfg.DH]).sum(axis=1), mult)],
                              dtype=object) for h in range(cfg.H)]
        for h in range(cfg.H):
            terms[f'attn{tag}.h{h}'] = sum((c_ * hv for c_, hv in zip(coef, head_vecs[h])), Fraction(0)) * den
        terms[f'attn{tag}.rounding'] = lin(attn) - sum(terms[f'attn{tag}.h{h}'] for h in range(cfg.H))
        # FFN: y_d = rshr(acc_d mult_d, 22), acc_d = sum_k C8[d, k] xy_k
        xy = cap[(layer, 'xy')][0].astype(object)
        a2 = int(R.rshr(np.array([int(cap[(layer, 'axy')].ravel()[0]) * H.sqd(cfg.D0)], I64), 14)[0])
        multc = R.rshr(np.int64(a2) * dec.e[f'{layer}.C'].astype(I64), 34)
        C8 = dec.W8[f'{layer}.C'].astype(object)
        ffn = cap[(layer, 'ffn')][0]
        # pair k's margin: sum_d coef_d C8[d,k] xy_k mult_d / 2^22 (x den)
        per = (coef * multc.astype(object))[:, None] * C8                # (D, F*F)
        pk = [Fraction(int(per[:, k].sum()) * int(xy[k]), 1 << 22) * den for k in range(cfg.F * cfg.F)]
        if tag == '4':
            for k in range(cfg.F * cfg.F):
                terms[f'ffn4.p{k}'] = pk[k]
        else:
            terms['ffn3'] = sum(pk, Fraction(0))
        terms[f'ffn{tag}.rounding'] = lin(ffn) - sum(pk, Fraction(0))
    terms['final.rounding'] = Fraction(M) - sum(terms.values(), Fraction(0))
    assert sum(terms.values(), Fraction(0)) == M
    return M, terms


def runner_up(lg, t):
    """The strongest other token (over the whole vocabulary)."""
    rest = np.delete(np.arange(len(lg)), t)
    return int(rest[np.argmax(lg[rest])])


BOOK_CODES = [0, 3, 4, 8, 9, 11, 12]     # FFN4 code projections that carry the book (found by leaf_mechanism)


def group_terms(terms, book_codes=BOOK_CODES):
    """margin_terms grouped: ffn4 pairs (i, j) with a book code on either side vs the others, roundings summed."""
    g = {}
    F = 8
    for k, v in terms.items():
        if k.startswith('ffn4.p'):
            i, j = int(k[6:]) // F, F + int(k[6:]) % F
            key = 'ffn4.book_pairs' if (i in book_codes or j in book_codes) else 'ffn4.sum_pairs'
        elif k.endswith('rounding'):
            key = 'rounding'
        else:
            key = k
        g[key] = g.get(key, 0) + v
    return g


def permutation_cycles(p):
    seen, out = set(), []
    for i in range(len(p)):
        if i in seen:
            continue
        cyc, j = [], i
        while j not in seen:
            seen.add(j)
            cyc.append(j)
            j = int(p[j])
        out.append(cyc)
    return out


def leaf_mechanism(lv):
    """Section 6 of docs/reglu_lens.md: the factorization of the leaf answer, by resample patching over every held-out
    leaf (both books), and the exact margin decomposition."""
    m, cases = lv.m, lv.cases
    out = dict(cases=len(cases), correct=int(sum(argmax(lv.logits[c]) == lv.target(c) for c in cases)))
    osum = other_sum(cases)
    sw = {}
    # (a) the residual entering block 3, minus the skill (blocks 1-2 at PUBLISH): from every other held-out case
    n = k = 0
    for c in cases:
        for d in cases:
            if d == c:
                continue
            x2 = lv.caps[d][(D.CUT, 'out')] - lv.caps[d][(D.CUT, 'inject')]
            inj = lv.caps[c][(D.CUT, 'inject')]
            e = lambda l, s, v, x2=x2, inj=inj: x2 + inj if (l, s) == (D.CUT, 'out') else None
            k += lv.outcome(c, e) == lv.target(c)
            n += 1
    sw['x2_from_any_other_case'] = dict(own=int(k), n=n)
    sw['inject_from_other_sum'] = lv.swap(osum, sites=[(D.CUT, 'inject')])
    sw['x3_from_other_book'] = lv.swap(other_book, sites=[(BLOCK4, 'x')])
    sw['x3_from_other_sum'] = lv.swap(osum, sites=[(BLOCK4, 'x')])
    sw['block3_attn_ffn_from_other_sum'] = lv.swap(osum, sites=[(BLOCK3, 'attn'), (BLOCK3, 'ffn')])
    sw['attn4_from_other_book'] = lv.swap(other_book, sites=[(BLOCK4, 'attn')])
    sw['xm4_from_other_book'] = lv.swap(other_book, sites=[(BLOCK4, 'xm')])
    sw['ffn4_pairs_from_other_book'] = lv.swap(other_book, sites=[(BLOCK4, 'xy')])
    heads = {}
    for hs in ([0], [1], [2], [3], [0, 3], [1, 2], [0, 1, 2, 3]):
        idx = np.concatenate([np.arange(h * 32, h * 32 + 32) for h in hs])
        heads['+'.join(map(str, hs))] = lv.swap(other_book, parts={(BLOCK4, 'O'): idx})
    sw['block4_heads_from_other_book'] = heads
    # greedy: the smallest set of FFN4 code projections whose values from the other book carry its label
    codes, chosen = {}, []
    while True:
        best = max((j for j in range(16) if j not in chosen),
                   key=lambda j: lv.swap(other_book, parts={(BLOCK4, 'pp'): chosen + [j]})['donor'])
        chosen.append(best)
        r = lv.swap(other_book, parts={(BLOCK4, 'pp'): list(chosen)})
        codes['+'.join(map(str, chosen))] = r['donor']
        if r['donor'] == len(cases):
            break
    sw['ffn4_codes_greedy_from_other_book'] = codes
    rest = [j for j in range(16) if j not in chosen]
    sw['ffn4_book_codes'] = sorted(chosen)
    sw['ffn4_other_codes_from_other_book'] = lv.swap(other_book, parts={(BLOCK4, 'pp'): rest})
    sw['ffn4_x_half_from_other_book'] = lv.swap(other_book, parts={(BLOCK4, 'pp'): list(range(8))})
    sw['ffn4_y_half_from_other_book'] = lv.swap(other_book, parts={(BLOCK4, 'pp'): list(range(8, 16))})
    entries = {}
    for layer in (BLOCK3, BLOCK4):
        for pos in range(6):
            entries[f'block{layer + 1}.pos{pos}'] = lv.swap(other_book, cache_entries=[(layer, pos)])['donor']
    sw['single_cache_entry_from_other_book'] = entries
    sw['cache_book_and_plus_block4'] = lv.swap(other_book, cache_entries=[(BLOCK4, 1), (BLOCK4, 3)])
    sw['cache_book_block4'] = lv.swap(other_book, cache_entries=[(BLOCK4, 1)])
    sw['cache_all_blocks34_but_book_and_plus'] = lv.swap(
        other_book, cache_entries=[(l, p) for l in (BLOCK3, BLOCK4) for p in range(6) if (l, p) not in ((BLOCK4, 1), (BLOCK4, 3))])
    sw['cache_all_blocks34'] = lv.swap(other_book, cache_entries=[(l, p) for l in (BLOCK3, BLOCK4) for p in range(6)])
    out['swaps'] = sw
    # attention of the PUBLISH query onto positions 0..6 (of 32768), mean over the cases
    for layer in (BLOCK3, BLOCK4):
        out[f'block{layer + 1}_attention'] = np.mean([lv.caps[c][(layer, 'probs')] for c in cases], axis=0).round().astype(int).tolist()
    out['code_shares'] = {f'block{l + 1}': dict(zip(('book', 'sum'), code_shares(lv, l))) for l in (BLOCK3, BLOCK4)}
    # the learned map sum -> label: inject every s into every held-out leaf of the book
    table = {}
    for book in (0, 1):
        rows = []
        for s in range(31):
            got = [argmax(m.leaf(*c, s=s, cache=lv.caches[c].copy())[0]) for c in cases if c[2] == book]
            rows.append(dict(sum=s, label=int(D.BOOKS[book, s]), correct=int(sum(g == D.encoded(s, book) for g in got)),
                             n=len(got)))
        table['AB'[book]] = rows
    out['sum_to_label'] = table
    out['inject_any_sum'] = dict(correct=sum(r['correct'] for b in table.values() for r in b),
                                 n=sum(r['n'] for b in table.values() for r in b))
    # B's sum for A's label: a readout additive in (sum part, book part) at one norm scale cannot follow a
    # permutation with cycles (h(t) > h(pi(t)) around a cycle); count them
    inv_a = np.argsort(D.BOOKS[0])
    cyc = permutation_cycles(np.array([int(D.BOOKS[1][inv_a[t]]) for t in range(31)]))
    out['codebook_cycles'] = dict(lengths=sorted(len(c_) for c_ in cyc), fixed_points=sum(len(c_) == 1 for c_ in cyc))
    # exact margins: (i) own label vs the strongest other token; (ii) own label vs the other book's label for the
    # same sum, summed over both books of every pair (the book-separating margin)
    mean_terms = {}
    for c in cases:
        t = lv.target(c)
        M, terms = margin_terms(m, lv.caps[c], t, runner_up(lv.logits[c], t))
        for key, v in group_terms(terms).items():
            mean_terms.setdefault(key, []).append(float(v / M))
    out['margin_vs_runner_up'] = {k: dict(mean=round(float(np.mean(v)), 4), min=round(float(np.min(v)), 4),
                                          max=round(float(np.max(v)), 4)) for k, v in mean_terms.items()}
    sep, total, positive = {}, Fraction(0), 0
    for c in cases:
        if c[2] != 0:
            continue
        d = other_book(c)
        for x, y in ((c, d), (d, c)):
            M, terms = margin_terms(m, lv.caps[x], lv.target(x), lv.target(y))
            total += M
            positive += M > 0
            for key, v in group_terms(terms).items():
                sep[key] = sep.get(key, Fraction(0)) + v
    out['book_separating_margin'] = dict(
        cases=2 * sum(c[2] == 0 for c in cases), positive=int(positive),
        shares={k: round(float(v / total), 4) for k, v in sorted(sep.items(), key=lambda kv: -abs(kv[1]))},
        exact=sum(sep.values(), Fraction(0)) == total)
    return out


# ---------------------------------------------------------------------------------- on the shipped circuit
PUBLISH_BEGIN = TPT_BEGIN = 6 * PUBLISH_AT + 1     # the microtick that starts the PUBLISH forward (6 per position)
PUBLISH_FINISH = 6 * PUBLISH_AT + 6


def circuit_leaf_checks(lv, net=None):
    """The decisive leaf interventions re-run on the shipped circuit (tfs/reglu_lens.LensNetwork), each a replay of
    the PUBLISH forward's six microticks from an edited state: the logits register must equal the tensor-level
    forward's logits exactly. (a) unpatched; (b) the block-4 K/V cache entries of BOOK and '+' from the other book;
    (c) the result port shifted by +1 (the circuit's intervention_delta input, target owner 0)."""
    net = net or RL.LensNetwork.load()
    m = lv.m
    runs = {}
    for c in lv.cases:
        runs[c] = RL.fresh(net, D.leaf(*c), limit=PUBLISH_AT + 2)
    rows = dict(baseline=[0, 0], book_transplant=[0, 0, 0], port_plus1=[0, 0, 0])

    def logits_after(flat):
        r = RL.replay(net, flat, PUBLISH_BEGIN, ticks=6)
        return r.state['logits'].astype(I64)
    for c in lv.cases:
        flat = runs[c].flat_at(PUBLISH_BEGIN)
        lg = logits_after(flat)
        rows['baseline'][0] += np.array_equal(lg, lv.logits[c])
        rows['baseline'][1] += 1
        d = other_book(c)
        dflat = runs[d].flat_at(PUBLISH_BEGIN)
        f = flat.copy()
        for pos in (1, 3):
            idx = np.concatenate([net.port_index(k, (BLOCK4, pos)).ravel() for k in ('KT', 'KS', 'VT', 'VS')])
            f[idx] = dflat[idx]
        lg = logits_after(f)
        cache = lv.caches[c].copy()
        for pos in (1, 3):
            for k in ('KT', 'KS', 'VT', 'VS'):
                getattr(cache, k)[BLOCK4, pos] = getattr(lv.caches[d], k)[BLOCK4, pos]
        ref, _ = m.leaf(*c, cache=cache)
        rows['book_transplant'][0] += np.array_equal(lg, ref)
        rows['book_transplant'][1] += argmax(lg) == lv.target(d)
        rows['book_transplant'][2] += 1
        s = c[0] + c[1]
        if s < 30:
            f = flat.copy()
            f[net.port_index('intervention_target')] = 0
            f[net.port_index('intervention_delta')] = 1
            lg = logits_after(f)
            ref, _ = m.leaf(*c, s=s + 1, cache=lv.caches[c].copy())
            rows['port_plus1'][0] += np.array_equal(lg, ref)
            rows['port_plus1'][1] += argmax(lg) == lv.target(c, s + 1)
            rows['port_plus1'][2] += 1
    return dict(baseline=dict(equal=int(rows['baseline'][0]), n=rows['baseline'][1]),
                book_transplant=dict(equal=int(rows['book_transplant'][0]), writes_other_book=int(rows['book_transplant'][1]),
                                     n=rows['book_transplant'][2]),
                port_plus1=dict(equal=int(rows['port_plus1'][0]), writes_label_of_s_plus_1=int(rows['port_plus1'][1]),
                                n=rows['port_plus1'][2]))


# --------------------------------------------------------------------------------- 2. cross-tick dataflow
TPT = 6                 # microticks per position: begin, blocks 1-4, finish


def begin_tick(p):
    """The microtick that writes position p's token into token memory t[p] and starts its forward."""
    return TPT * p + 1


class Conversation:
    """One actor conversation on the shipped circuit and its exact replays from edited states.

    Between microticks the state S_t is the only carrier, so dataflow across ticks is exactly a set of state entries.
    Position p's forward leaves three carriers: its token in token memory t[p] (written at the begin tick; read by the
    compiled side: copies, the skill's tail, the controller), its K/V cache row C[p] (all four layers, read by later
    forwards of the same owner) and the logits register (read by the clock's argmax at the next begin tick, which
    writes t[p+1]). The patches edit one carrier alone: t[p] right after its begin tick (the forward already embedded
    the original token, so only token-memory readers see the edit), or C[p] right after block 4 wrote it."""

    def __init__(self, net, case):
        self.net, self.case = net, case
        self.run = RL.fresh(net, D.prompt(case))
        self.tokens = list(self.run.tokens)
        self.owners = list(self.run.owners)
        self.n = len(self.tokens)
        plen = int(self.run.state['prompt_length'][0])
        forced = {r['at']: r['forced'] or r['skill_forced'] for r in self.run.records}
        self.kind = ['prompt' if p < plen else 'copy' if forced.get(p) else 'learned' for p in range(self.n)]

    def replay(self, tick, edits):
        """Tokens of the run continued from the recorded state at `tick` with {flat index: value} written into it."""
        flat = self.run.flat_at(tick).copy()
        for i, v in edits.items():
            flat[i] = v
        r = RL.replay(self.net, flat, tick)
        if r.state['fault'][0]:
            return None
        return list(r.tokens)

    def changed(self, tokens):
        """Positions whose token differs from the clean run (a fault or a different length counts from its start)."""
        if tokens is None:
            return ['fault']
        out = [p for p in range(min(len(tokens), self.n)) if tokens[p] != self.tokens[p]]
        if len(tokens) != self.n:
            out.append(min(len(tokens), self.n))
        return out

    def hits(self, tokens, p):
        """Does a replay's token list (None: a fault) differ from the clean run at position p?"""
        return tokens is None or len(tokens) <= p or tokens[p] != self.tokens[p]

    def alt_token(self, t):
        if D.NUM <= t < D.LABEL:
            return t + 1 if t - D.NUM < 30 else t - 1
        if t >= D.LABEL:
            return D.LABEL + (t - D.LABEL + 1) % 31
        return D.PAD

    def token_patch(self, p):
        idx = int(self.net.port_index('t', p))
        return self.replay(begin_tick(p) + 1, {idx: self.alt_token(self.tokens[p])})

    def cache_patch(self, p, layers=(0, 1, 2, 3)):
        idx = np.concatenate([self.net.port_index(k, (l, p)).ravel() for k in ('KT', 'KS', 'VT', 'VS') for l in layers])
        return self.replay(begin_tick(p) + 5, {int(i): 0 for i in idx})

    def copy_sources(self, prov):
        """Exact attribution of every copied token t[p] at its begin tick (tfs/reglu_lens.attribute): {p: leaves by
        element} (a copy is state.t[source] with coefficient 1; a literal marker is constant cells)."""
        out = {}
        for p in range(self.n):
            if self.kind[p] != 'copy':
                continue
            self.run.bank_at(begin_tick(p))
            r = RL.attribute(self.net, int(self.net.output_wires('t', p)), prov=prov)
            leaves = {}
            for key, (k, v) in r['leaves'].items():
                e = leaves.setdefault(RL.leaf_key(self.net, prov, key, 'element'), [0, 0])
                e[0] += int(k)
                e[1] += int(k) * int(v)
            out[p] = dict(value=r['value'], token=name(r['value']), leaves={k: dict(coefficient=c_, term=t_)
                                                                          for k, (c_, t_) in leaves.items()})
        return out


def dataflow(conv, prov=None, layers=True):
    """The cross-tick dependency trace of a conversation's final answer (the root's last label): for every position
    p, the positions whose tokens change when t[p] alone or C[p] alone is edited (the run replayed exactly to its
    end), the first one changed (the direct reader), and whether the answer changes; for rows that matter, which
    layer of C[p] does; and the exact attribution of every compiled copy."""
    answer = max(p for p in range(conv.n) if conv.tokens[p] >= D.LABEL and conv.owners[p] == 0)
    rows = []
    for p in range(conv.n - 1):
        row = dict(pos=p, token=name(conv.tokens[p]), owner=int(conv.owners[p]), kind=conv.kind[p])
        for what, fn in (('memory', conv.token_patch), ('cache', conv.cache_patch)):
            if what == 'cache' and p >= answer:
                continue
            toks = fn(p)
            ch = conv.changed(toks)
            row[what] = dict(first=ch[0] if ch else None, answer=conv.hits(toks, answer), changed=ch[:12],
                             n_changed=len(ch))
        if layers and row.get('cache', {}).get('answer'):
            row['cache_layers'] = {}
            for l in range(4):
                toks = conv.cache_patch(p, (l,))
                ch = conv.changed(toks)
                row['cache_layers'][f'block{l + 1}'] = dict(first=ch[0] if ch else None, answer=conv.hits(toks, answer))
        rows.append(row)
    out = dict(case=list(conv.case), tokens=[name(t) for t in conv.tokens], owners=conv.owners, kind=conv.kind,
               answer_position=answer, answer=name(conv.tokens[answer]), rows=rows)
    copies = conv.copy_sources(prov) if prov is not None else {}
    out['copies'] = {str(p): v for p, v in copies.items()}
    # the answer's dependency graph: every carrier whose edit changes the answer, with its direct reader (the first
    # other position that changes) and, for a cache row, the one block whose entry alone does it; plus the compiled
    # copies (exact attribution: t[p] = 1 * t[source]) that link the actors
    edges = []
    for row in rows:
        p = row['pos']
        m_ = row['memory']
        if m_['answer']:
            reader = next((c for c in m_['changed'] if c != p), None)
            edges.append(dict(source=f'memory[{p}]', reader=reader, via='token memory (compiled read)'))
        c = row.get('cache')
        if c and c['answer']:
            blocks = [b for b, v in row.get('cache_layers', {}).items() if v['answer']]
            edges.append(dict(source=f'cache[{p}]', reader=c['first'], via='+'.join(blocks) or 'joint'))
    for p, v in copies.items():
        src = [k for k, e in v['leaves'].items() if k.startswith('state.t[') and e['coefficient'] == 1]
        if len(src) == 1 and len(v['leaves']) == 1:
            edges.append(dict(source=src[0].replace('state.t', 'memory'), reader=int(p), via='compiled copy (coefficient 1)'))
    out['edges'] = edges
    out['carriers_tested'] = dict(memory=len(rows), cache=sum('cache' in r for r in rows),
                                  cache_layers=4 * sum('cache_layers' in r for r in rows))
    out['answer_carriers'] = dict(memory=sum(r['memory']['answer'] for r in rows),
                                  cache=sum(bool(r.get('cache', {}).get('answer')) for r in rows))
    return out


# ------------------------------------------------------------------- 3. the number representation, 0/60
OPERAND_POS = (3, 5)      # BOS NEST BOOK a + b QEND: the operand positions of a nested root's prompt
QUESTION_OPS = (11, 13)   # ... ASK BOS DELEGATE BOOK a' + b' QEND: where the root writes them
BLOCK2 = 1


def ood_cases():
    return [tuple(c) for c in D.cases()[1]['ood_nested']]


def root(m, case, edit_prompt=None, n=8, cache=None):
    """The nested root's prompt and its first n greedy tokens (ASK and the child question), on the tensor model: the
    root's positions are owner 0 with plain positions, so this is the circuit's root exactly (tested against the
    survey). edit_prompt(position, layer, site, value) edits a prompt forward; `cache` (written by the prompt)
    skips the prompt. Returns (all tokens, cache, captures of the prompt forwards {position: {(layer, site): v}})."""
    toks = list(D.prompt(case))
    caps = {}
    if cache is None:
        cache = Cache(m.cfg, len(toks) + 16)
        for i, t in enumerate(toks):
            caps[i] = {}
            lg = m.forward(cache, i, t, capture=caps[i],
                           edit=None if edit_prompt is None else (lambda l, s, v, i=i: edit_prompt(i, l, s, v)))
    else:
        cache = cache.copy()
        lg = None
    out = list(toks)
    if lg is None:
        raise ValueError('a cache needs the last prompt logits: use root_from')
    for i in range(n):
        t = argmax(lg)
        out.append(t)
        lg = m.forward(cache, len(out) - 1, t)
    return out, cache, caps


def root_from(m, case, cache, n=8, edit=None):
    """root() continued from a prompt cache whose last prompt position (6) is recomputed (with `edit` on it)."""
    toks = list(D.prompt(case))
    cache = cache.copy()
    lg = m.forward(cache, len(toks) - 1, toks[-1], edit=edit)
    out = list(toks)
    for _ in range(n):
        t = argmax(lg)
        out.append(t)
        lg = m.forward(cache, len(out) - 1, t)
    return out


def written(tokens):
    """The operands the root wrote into its child question (names), or None if the question is malformed."""
    q = tokens[7:15]
    if len(q) < 8 or q[0] != D.ASK:
        return None
    return [name(q[4]), name(q[6])]


def v_entry(cache, pos, layer=BLOCK2):
    """The dequantized V cache entry (H*DH,) of `layer` at `pos`: levels times the per-head scale."""
    return (cache.VT[layer, pos].astype(I64) * cache.VS[layer, pos].astype(I64)[:, None]).ravel()


def number_geometry(m):
    """For each out-of-range nested case: the operand slot holding the out-of-range number n, and for every k in 0..30
    in that slot (the rest of the prompt fixed) the block-2 V entry at the slot and the residual entering block 2
    there; what the root writes for each k; the nearest in-range neighbour of n by several metrics, as a prediction
    of the wrong operand; and a PCA of the entries fitted on 0..15."""
    Wo = [m.dec.W8[f'{BLOCK2}.o'].astype(np.float64)]
    rows, V, X, ctx_of = [], [], [], []
    for ci, case in enumerate(ood_cases()):
        kind, a, b, book = case
        slot = 0 if a >= 16 else 1
        n_ = (a, b)[slot]
        pos = OPERAND_POS[slot]
        vs, xs, wr = [], [], []
        for k in range(31):
            c = (kind, a, k, book) if slot else (kind, k, b, book)
            toks, cache, caps = root(m, c)
            vs.append(v_entry(cache, pos))
            xs.append(caps[pos][(BLOCK2, 'x')].ravel())
            w = written(toks)
            wr.append(None if w is None else w[slot])
        V.append(vs)
        X.append(xs)
        rows.append(dict(case=list(case), slot=slot, operand=n_, writes=wr[n_], writes_by_k=wr,
                         in_range_copied=sum(wr[k] == str(k) for k in range(16)),
                         other_operand_kept=None))
        ctx_of.append(ci)
    V = np.array(V, np.float64)          # (60, 31, 128)
    X = np.array(X, np.float64)
    metrics = {
        'v_l2': lambda v, ref: np.linalg.norm(ref - v, axis=-1),
        'v_cosine': lambda v, ref: -(ref @ v) / (np.linalg.norm(ref, axis=-1) * np.linalg.norm(v) + 1e-9),
        'v_o_projected_l2': lambda v, ref: np.linalg.norm((ref - v) @ Wo[0].T, axis=-1),
        'v_l1': lambda v, ref: np.abs(ref - v).sum(-1),
        'x_l2': None,
    }
    # the in-range subspace: a PCA of the entries, centered per context, fitted on 0..15 only
    Vc = V - V[:, :16].mean(axis=1, keepdims=True)
    fit = Vc[:, :16].reshape(-1, Vc.shape[-1])
    _, sv, vt = np.linalg.svd(fit, full_matrices=False)
    ev = (sv ** 2) / (sv ** 2).sum()
    pcs = Vc @ vt[:3].T                                    # (60, 31, 3)
    radius = np.linalg.norm(pcs, axis=-1)                  # distance from the in-range centre in that subspace
    # a linear probe V -> one-hot k fitted on the in-range entries only (least squares, centered per context)
    Y = np.tile(np.eye(16), (len(rows), 1))
    probe, *_ = np.linalg.lstsq(np.c_[fit, np.ones(len(fit))], Y, rcond=None)
    metrics['pc3_cosine'] = None
    metrics['linear_probe'] = None
    pred = {k: 0 for k in metrics}
    for i, r in enumerate(rows):
        n_ = r['operand']
        r['predicted'] = {}
        for k, f in metrics.items():
            if k == 'x_l2':
                d = np.linalg.norm(X[i, :16] - X[i, n_], axis=-1)
            elif k == 'pc3_cosine':
                ref, v = pcs[i, :16], pcs[i, n_]
                d = -(ref @ v) / (np.linalg.norm(ref, axis=-1) * np.linalg.norm(v) + 1e-9)
            elif k == 'linear_probe':
                d = -(np.r_[Vc[i, n_], 1.0] @ probe)
            else:
                d = f(V[i, n_], V[i, :16])
            p = int(np.argmin(d))
            r['predicted'][k] = p
            pred[k] += str(p) == r['writes']
        r['v_l1_norm'] = int(np.abs(V[i, n_]).sum())
        # causal test of the angular code: move the entry out to the in-range shell along its own direction in the
        # in-range subspace (dropping its other components), re-quantize it to cache levels, and let the root write
        case = tuple(r['case'])
        pos = OPERAND_POS[r['slot']]
        centre = V[i, :16].mean(axis=0)
        u = pcs[i, n_] / max(np.linalg.norm(pcs[i, n_]), 1e-9)
        z = centre + float(radius[i, :16].mean()) * (u @ vt[:3])
        zq = H.levels(np.round(z).astype(I64).reshape(1, -1), m.cfg).reshape(m.cfg.H, m.cfg.DH)
        lev, sc = m.dec.scale_levels(zq)
        _, cache, _ = root(m, case, n=0)
        cache.VT[BLOCK2, pos], cache.VS[BLOCK2, pos] = lev, sc
        w = written(root_from(m, case, cache))
        r['shell_writes'] = None if w is None else w[r['slot']]
    mean_pc = pcs.mean(axis=0)
    rk = np.argsort(np.argsort(mean_pc[:16, 0])).astype(float)
    rho = float(np.corrcoef(np.arange(16), rk)[0, 1])           # Spearman (no ties)
    # similarity structure among in-range entries: cosine of k vs k+d, averaged over contexts and k
    cos = np.einsum('cid,cjd->cij', V, V) / (np.linalg.norm(V, axis=-1)[:, :, None] * np.linalg.norm(V, axis=-1)[:, None, :])
    by_gap = [float(np.mean([cos[:, k, k + d].mean() for k in range(16 - d)])) for d in range(1, 16)]
    norms = np.abs(V).sum(-1).mean(axis=0)
    # consistency: which value each out-of-range operand collapses to, over its contexts
    collapse = {}
    for r in rows:
        collapse.setdefault(f"{'ab'[r['slot']]}={r['operand']}", []).append(r['writes'])
    shell = dict(writes_pc3_prediction=sum(r['shell_writes'] == str(r['predicted']['pc3_cosine']) for r in rows),
                 writes_as_unpatched=sum(r['shell_writes'] == r['writes'] for r in rows),
                 writes_in_range=sum(r['shell_writes'] in [str(k) for k in range(16)] for r in rows), n=len(rows))
    majority = max(set(r['writes'] for r in rows), key=lambda w: sum(r['writes'] == w for r in rows))
    return dict(cases=len(rows), shell_rescale=shell,
                majority_baseline=dict(value=majority, correct=sum(r['writes'] == majority for r in rows), n=len(rows)),
                rows=rows, prediction_accuracy={k: dict(correct=int(v), n=len(rows)) for k, v in pred.items()},
                in_range_copied=dict(correct=sum(r['in_range_copied'] for r in rows), n=16 * len(rows)),
                written_out_of_range_by_k={str(k): int(sum(r['writes_by_k'][k] == str(k) for r in rows)) for k in range(16, 31)},
                pca=dict(explained=np.round(ev[:6], 4).tolist(), pc1_spearman_0_15=round(rho, 4),
                         radius_in_range=round(float(radius[:, :16].mean())), radius_out_of_range=round(float(radius[:, 16:].mean())),
                         radius_failing=round(float(np.mean([radius[i, r['operand']] for i, r in enumerate(rows)]))),
                         mean_pc=np.round(mean_pc, 1).tolist()),
                cosine_by_gap_0_15=np.round(by_gap, 4).tolist(), mean_l1_by_k=np.round(norms).astype(int).tolist(),
                collapse=collapse)


def readout_image(m, case=('nested', 0, 16, 0), pos=5, per_scale=400, random=600, seed=0):
    """Which operands can the root write at all, whatever block 2's V entry at the operand slot holds? Synthetic
    entries in `case`: directions on spheres of 0.5-2.5 times the in-range shell radius in the in-range subspace,
    and random 128-dim entries, each re-quantized to cache levels. A repair through that entry (or through the
    embedding that feeds it) needs some entry that makes the root write 16..30."""
    import collections
    kind, a, _, book = case
    V = np.array([v_entry(root(m, (kind, a, k, book), n=0)[1], pos) for k in range(16)], float)
    ctr = V.mean(0)
    _, _, vt = np.linalg.svd(V - ctr, full_matrices=False)
    radius = np.linalg.norm((V - ctr) @ vt[:3].T, axis=1).mean()
    _, base, _ = root(m, case, n=0)
    rng = np.random.default_rng(seed)

    def write(z):
        zq = H.levels(np.round(z).astype(I64).reshape(1, -1), m.cfg).reshape(m.cfg.H, m.cfg.DH)
        lev, sc = m.dec.scale_levels(zq)
        c = base.copy()
        c.VT[BLOCK2, pos], c.VS[BLOCK2, pos] = lev, sc
        w = written(root_from(m, case, c))
        return 'malformed' if w is None else w[1 if pos == 5 else 0]
    counts = collections.Counter()
    for scale in (0.5, 1.0, 1.5, 2.5):
        for _ in range(per_scale):
            u = rng.normal(size=3)
            counts[write(ctr + scale * radius * (u / np.linalg.norm(u)) @ vt[:3])] += 1
    spread = np.abs(V - ctr).mean()
    for _ in range(random):
        counts[write(ctr + rng.normal(size=V.shape[1]) * spread * rng.uniform(0.5, 4))] += 1
    out_of_range = sum(v for k, v in counts.items() if k.isdigit() and int(k) >= 16)
    return dict(case=list(case), probes=sum(counts.values()), writes=dict(sorted(counts.items())),
                writes_16_to_30=out_of_range)


# --------------------------------------------------------------------------- 4. a proved intervention
PROOF_CORRUPT = ('nested', 0, 16, 0)
PROOF_DONOR = ('nested', 0, 12, 0)
PROOF_FROM = 6 * 12             # S_72: the input state of microtick 73, which begins position 12's forward
PROOF_TICKS = 7                 # S_72 -> S_79: blocks 1-4 and finish of position 12, then the begin of 13 writes t[13]


def write_states(path, states):
    import struct
    states = np.asarray(states, np.int64)
    with open(path, 'wb') as f:
        f.write(b'RGLUSTS1' + struct.pack('<QQ', states.shape[1], states.shape[0]))
        f.write(states.astype('<i8').tobytes())


def proof_states(out_dir, net=None):
    """The two state sequences of the proved transplant (docs/reglu_lens.md section 9): S_72..S_79 of the failing run
    nested(0 + 16, A), and S'_72..S'_79 from S'_72 = S_72 with block 2's V cache entry at the operand slot (VT and VS
    of layer 1, slot 5: 128 levels + 4 scales) copied from nested(0 + 12, A)'s S_72. Each next state is the packed
    program's raw output prefix (what the prover checks). Returns a summary: the entries that differ, and the token
    each sequence writes at position 13."""
    from .packed_reglu import PackedNetwork
    net = net or RL.LensNetwork.load()
    plain = PackedNetwork(net.packed)
    corrupt = RL.fresh(net, D.prompt(PROOF_CORRUPT))
    donor = RL.fresh(net, D.prompt(PROOF_DONOR))
    s = corrupt.flat_at(PROOF_FROM + 1)
    entry = np.concatenate([net.port_index(k, (BLOCK2, 5)).ravel() for k in ('VT', 'VS')])
    p = s.copy()
    p[entry] = donor.flat_at(PROOF_FROM + 1)[entry]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(corrupt=list(PROOF_CORRUPT), donor=list(PROOF_DONOR), from_state=PROOF_FROM, ticks=PROOF_TICKS,
                   patched_entries=int(np.sum(p != s)), entry_size=len(entry))
    for tag, s0 in (('unpatched', s), ('patched', p)):
        seq = [s0]
        for _ in range(PROOF_TICKS):
            seq.append(np.asarray(plain.step(seq[-1])[:len(s0)], np.int64).copy())
        write_states(out_dir / f'{tag}.states', seq)
        final = net.typed(seq[-1])
        summary[tag] = dict(t13=name(final['t'][13]), logits_argmax=name(int(np.argmax(final['logits']))),
                            at=int(final['at'][0]))
    summary['clean_run_t13'] = name(corrupt.tokens[13])
    return summary


def read_states(path):
    import struct
    b = Path(path).read_bytes()
    assert b[:8] == b'RGLUSTS1'
    n, t = struct.unpack('<QQ', b[8:24])
    return np.frombuffer(b[24:], '<i8').reshape(t, n)


def proof_claim(out_dir, net=None):
    """What the two proved sequences say, read from the states files the verifier binds by their commitments: the
    entries in which the two start states differ (by port and index) and the token each final state holds at t[13]."""
    net = net or RL.LensNetwork.load()
    u, p = read_states(Path(out_dir) / 'unpatched.states'), read_states(Path(out_dir) / 'patched.states')
    diff = np.flatnonzero(u[0] != p[0])
    ports = sorted({k for k, v in net.layout.items() for i in diff if v['start'] <= i < v['stop']})
    where = {k: sorted({tuple(int(x) for x in np.unravel_index(i - net.layout[k]['start'], net.layout[k]['shape'])[:2])
                        for i in diff if net.layout[k]['start'] <= i < net.layout[k]['stop']}) for k in ports}
    t13 = int(net.port_index('t', 13))
    return dict(start_states_differ=int(len(diff)), ports=ports, layer_slot=where,
                unpatched_final_t13=name(u[-1][t13]), patched_final_t13=name(p[-1][t13]), ticks=len(u) - 1)


# ----------------------------------------------------------------------------------------------------------- CLI
def _write(name_, obj):
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name_
    path.write_text(json.dumps(obj, indent=1) + '\n')
    print('wrote', path)


def main(argv=None):
    import argparse
    import time
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=['leaf', 'dataflow', 'numbers'])
    p.add_argument('--case', default='nested,1,9,0', help='dataflow: kind,a,b,book')
    p.add_argument('--no-circuit', action='store_true', help='skip the re-runs on the shipped circuit')
    a = p.parse_args(argv)
    t0 = time.time()
    if a.what == 'dataflow':
        kind, *rest = a.case.split(',')
        conv = Conversation(RL.LensNetwork.load(), (kind, *map(int, rest)))
        out = dataflow(conv, RL.Provenance())
        out['seconds'] = round(time.time() - t0, 1)
        _write('dataflow_' + '_'.join(a.case.split(',')) + '.json', out)
        return
    m = Model()
    if a.what == 'numbers':
        out = number_geometry(m)
        out['readout_image'] = readout_image(m)
        out['seconds'] = round(time.time() - t0, 1)
        _write('number_geometry.json', out)
        return
    if a.what == 'leaf':
        lv = Leaves(m)
        out = leaf_mechanism(lv)
        if not a.no_circuit:
            out['circuit'] = circuit_leaf_checks(lv)
        out['seconds'] = round(time.time() - t0, 1)
        _write('leaf_mechanism.json', out)


if __name__ == '__main__':
    main()
