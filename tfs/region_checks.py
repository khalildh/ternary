"""Noninterference checks, usable on random fixtures and the trained checkpoint."""
import hashlib
import numpy as np

from tern import intref_hybrid_decode as HD
from .region import Clock
from . import region_data as D


def check(cfg, params, nets):
    def clock():
        return Clock(cfg, params, nets)

    def child(private):
        c = clock()
        c.feed([D.BOS, *private, D.ASK, *D.prompt(('pet',), 'sam', 1), D.GO])
        c.drain()
        return c

    def same_cache(a, b, owner):
        ia, ib = np.where(np.array(a.owners) == owner)[0], np.where(np.array(b.owners) == owner)[0]
        for key in ('KT', 'KS', 'VT', 'VS'):
            assert np.array_equal(getattr(a.base, key)[:, ia], getattr(b.base, key)[:, ib]), key

    a = child([D.IDS['red']])
    b = child([D.IDS['blue'], D.IDS['green']])
    assert np.array_equal(a.logits, b.logits), 'parent secret or prefix length leaked into child'
    same_cache(a, b, 1)

    # A broken implementation reuses question rows contextualized in the parent.
    def stale_question(secret):
        dec = HD.Decoder(cfg, params, tmax=512)
        prefix = [D.BOS, secret]
        question = D.prompt(('pet',), 'sam', 1)
        dec.prefill(np.array(prefix + question).reshape(-1, 1))
        begin = len(prefix)
        dec.attention_view = lambda p, n: (np.arange(p, p+n),
                np.arange(p+n)[None, :] >= begin)
        return dec.step([D.PUBLISH])[0]

    neg_question = not np.array_equal(stale_question(D.IDS['red']), stale_question(D.IDS['blue']))
    assert neg_question, 'question-cache negative control was insensitive'

    def publish(scratch):
        c = child([D.IDS['red']])
        c.feed([*scratch, D.PUBLISH, D.IDS['buddy'], D.RET])
        c.drain()
        return c

    a = publish([D.IDS['red']])
    b = publish([D.IDS['blue'], D.IDS['green']])
    assert np.array_equal(a.logits, b.logits), 'private scratch leaked into parent result'
    same_cache(a, b, 0)

    # Intentionally replace the fresh parent answer KV with the child's KV.
    def stale_answer(c):
        source = next(i for i, (t, r) in enumerate(zip(c.tokens, c.owners))
                      if r == 1 and t == D.RET) - 1
        dest = len(c.tokens) - 2  # public answer before DONE
        for key in ('KT', 'KS', 'VT', 'VS'):
            cache = getattr(c.base, key)
            cache[:, dest] = cache[:, source]
        return c.append(D.PUBLISH).copy()

    neg_answer = not np.array_equal(stale_answer(a), stale_answer(b))
    assert neg_answer, 'answer-cache negative control was insensitive'

    # Nested calls, siblings, depth cap, and result registry.
    c = child([D.IDS['red']])
    c.feed([D.ASK, *D.prompt(('pet',), 'mom', 2), D.GO]); c.drain()
    assert c.state['depth'] == 2
    c.feed([D.ASK, *D.prompt(('pet',), 'dad', 2), D.GO]); c.drain()
    assert c.tokens[-2:] == [D.ERROR, D.DONE] and c.state['serial'] == 2
    c.feed([D.PUBLISH, D.IDS['buddy'], D.RET]); c.drain()
    assert c.state['owner'] == 1 and c.state['depth'] == 1
    c.feed([D.QUOTE, D.ASK, D.GO, D.RET, D.QUOTE])
    assert c.state['serial'] == 2 and c.state['request'] == 0
    c.feed([D.PUBLISH, D.IDS['buddy'], D.RET]); c.drain()
    assert c.state['owner'] == 0
    c.feed([D.ASK, *D.prompt(('pet',), 'dad', 1), D.GO]); c.drain()
    assert c.state['owner'] == 3  # never reuse a sibling's cache owner
    c.feed([D.PUBLISH, D.IDS['max'], D.RET]); c.drain()
    c.feed([D.PUBLISH, D.IDS['max'], D.RET])
    assert c.state['halt'] == 1
    assert c.forbidden_nonzero == 0 and c.layer_checks == cfg.NL * len(c.tokens)
    root_results = [e for e in c.registry_events if e['owner'] == 0]
    assert [e['indices'] for e in root_results] == [[0], [1]], root_results
    assert all(e['quoted'] == 1 and e['closed'] == 1 for e in root_results)

    replay = clock()
    replay.feed(c.tokens)
    assert c.records == replay.records
    assert c.registry_events == replay.registry_events
    assert np.array_equal(c.logits, replay.logits)

    # Every isolated row must be bit-identical to an independent decoder for
    # that region, not just have the same argmax. These are test-only decoders.
    bank = {}
    for rec in c.records:
        dec = bank.setdefault(rec['owner'], None)
        if dec is None:
            dec = bank[rec['owner']] = HD.Decoder(cfg, params, tmax=512)
        lg = dec.step([rec['token']])[0]
        assert hashlib.sha256(lg.tobytes()).hexdigest() == rec['logit_sha256']

    full = HD.Decoder(cfg, params, tmax=512)
    full.attention_view = c.view
    logits = full.prefill(np.array(c.tokens).reshape(-1, 1), chunk=len(c.tokens))[0]
    assert np.array_equal(logits, c.logits)
    for key in ('KT', 'KS', 'VT', 'VS'):
        assert np.array_equal(getattr(full, key), getattr(c.base, key)), key

    # Payload delimiters are inert during forced answer copying and do not
    # forge front-net registry records.
    quoted = child([D.IDS['red']])
    quoted.feed([D.PUBLISH, D.QUOTE, D.ASK, D.GO, D.RESULT, D.DONE, D.RET, D.QUOTE, D.RET])
    quoted.drain()
    assert quoted.state['serial'] == 1 and quoted.state['owner'] == 0
    assert len(quoted.registry_events) == 1
    assert quoted.registry_events[0]['indices'] == [0]

    return dict(parent_secret_and_length_isolated=True, child_scratch_and_length_isolated=True,
                stale_question_negative_control_detected=neg_question,
                stale_answer_negative_control_detected=neg_answer,
                nested_and_sibling_regions=True, depth_cap=2, quoted_controls_inert=True,
                public_registry_indices=[0, 1], replay_identical=True,
                fresh_decoder_logits_exact=True, full_incremental_cache_exact=True,
                forbidden_attention_nonzero=c.forbidden_nonzero,
                layer_attention_checks=c.layer_checks, replay_tokens=len(c.tokens))
