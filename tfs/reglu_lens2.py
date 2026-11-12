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
    p.add_argument('what', choices=['leaf'])
    p.add_argument('--no-circuit', action='store_true', help='skip the re-runs on the shipped circuit')
    a = p.parse_args(argv)
    t0 = time.time()
    m = Model()
    if a.what == 'leaf':
        lv = Leaves(m)
        out = leaf_mechanism(lv)
        if not a.no_circuit:
            out['circuit'] = circuit_leaf_checks(lv)
        out['seconds'] = round(time.time() - t0, 1)
        _write('leaf_mechanism.json', out)


if __name__ == '__main__':
    main()
