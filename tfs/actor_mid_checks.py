"""Structural tests independent of whether the learned policy succeeds."""
import hashlib
import numpy as np
from tern import intref_hybrid as H
from tern import intref_hybrid_decode as HD
from . import actor_mid_data as D
from .actor_mid import Clock


def scripted(clock,case):
    """Test-only recursive oracle feeds a teacher's flat execution to the clock."""
    def visit(doc):
        children=iter(doc[2])
        for t in doc[0]:
            owner=clock.state['owner']
            clock.append(t)
            if clock.state['owner']>owner:
                visit(next(children))
        assert next(children,None) is None
    visit(D.teacher(case,clock.mode))
    return clock


def check(cfg,params,nets,skill):
    def clock(mode='inline',**kw):return Clock(cfg,params,nets,skill,mode,**kw)
    def same(a,b,owner):
        ia=np.flatnonzero(np.array(a.owners)==owner);ib=np.flatnonzero(np.array(b.owners)==owner)
        assert [r['logit_sha256'] for r in a.records if r['owner']==owner]==[r['logit_sha256'] for r in b.records if r['owner']==owner]
        for k in ('KT','KS','VT','VS'):
            assert np.array_equal(getattr(a.base,k)[:,ia],getattr(b.base,k)[:,ib]),k
    def child(secret,mode='inline'):
        c=clock(mode);c.feed([D.BOS,*secret,D.ASK,*D.leaf(4,7,0),D.GO]);c.drain();return c
    for mode in ('inline','token'):
        a=child([D.NUM+2],mode);b=child([D.NUM+27,D.PAD,D.NUM+9],mode)
        a.append(D.PUBLISH);b.append(D.PUBLISH)
        same(a,b,1)
        assert len(a.events)==len(b.events)==1 and a.events[0]['owner']==1
        a=child([D.NUM+2],mode);b=child([D.NUM+2],mode)
        for c,private in ((a,[D.NUM+3]),(b,[D.NUM+21,D.NUM+10,D.PAD])):
            c.feed([*private,D.PUBLISH,D.encoded(11,0),D.RET]);c.drain()
        same(a,b,0)

    # Same child prefix and model, with only the result port zeroed out.
    on=clock(trace=True);off=clock('zero',trace=True)
    for c in (on,off):
        c.feed([D.BOS,D.ASK,*D.leaf(4,7,0),D.GO]);c.drain()
        c.append(D.PUBLISH)
    assert on.events[0]['after_block']==2 and on.events[0]['owner']==1
    for k in ('KT','KS','VT','VS'):
        assert np.array_equal(getattr(on.base,k)[:2],getattr(off.base,k)[:2])
    assert any(not np.array_equal(getattr(on.base,k)[2:],getattr(off.base,k)[2:]) for k in ('KT','KS','VT','VS'))
    assert not np.array_equal(on.blocks[-1][2],off.blocks[-1][2])
    assert not np.array_equal(on.logits,off.logits)

    # Exact request syntax is inert in quotes and publications, including when
    # that publication is forced back into the parent region.
    q=clock();q.feed([D.BOS,D.QUOTE,*D.leaf(2,3,0),D.PUBLISH,D.QUOTE]);assert not q.events
    q.feed([D.ASK,D.BOS,D.QEND,D.GO]);q.drain()
    q.feed([D.PUBLISH,*D.leaf(2,3,0),D.PUBLISH,D.RET]);q.drain()
    assert not q.events and q.state['serial']==1

    reports=[]
    for mode in ('inline','token'):
        for case,owners,event_owners in [(('nested',4,7,0),2,[2]),
                (('siblings',4,7,1,2,9),2,[1,2]),(('chain',2,3,0,4),2,[1,2]),
                (('deep',4,7,0),2,[])]:
            c=scripted(clock(mode),case)
            assert c.public_answer()==D.teacher(case,mode)[3]
            assert c.state['halt'] and c.state['serial']==owners
            assert [e['owner'] for e in c.events]==event_owners
            assert c.forbidden_nonzero==0 and c.layer_checks==cfg.NL*len(c.tokens)
            replay=clock(mode);replay.feed(c.tokens)
            assert c.records==replay.records and c.events==replay.events
            assert c.registry_events==replay.registry_events
            for k in ('KT','KS','VT','VS'):assert np.array_equal(getattr(c.base,k),getattr(replay.base,k))
            # Independent per-owner fresh decoders, fed the recorded numeric
            # port ledger, must match EVERY logit and K/V cell. No shared cache.
            events={e['at']:e for e in c.events};bank={}
            for rec in c.records:
                owner=rec['owner']
                if owner not in bank:bank[owner]=HD.Decoder(cfg,params,tmax=512)
                dec=bank[owner];event=events.get(rec['at'])
                delta=skill.projection[event['delivered']] if event and mode=='inline' else np.zeros(cfg.D,np.int64)
                dec.block_transform=lambda l,x,p,d=delta:H.clampc(x+d,H.I32MAX) if l==D.CUT else x
                lg=dec.step([rec['token']])[0]
                assert hashlib.sha256(lg.tobytes()).hexdigest()==rec['logit_sha256']
            for owner,dec in bank.items():
                ix=np.flatnonzero(np.array(c.owners)==owner)
                for k in ('KT','KS','VT','VS'):
                    assert np.array_equal(getattr(c.base,k)[:,ix],getattr(dec,k)[:,:len(ix)])
            reports.append(dict(mode=mode,case=list(case),tokens=len(c.tokens),skill_owners=event_owners))
    return dict(parent_secret_and_length_isolated=True,child_scratch_and_length_isolated=True,
        skill_in_child_after_block=2,lower_cache_unchanged=True,upper_cache_and_logits_changed=True,
        request_quote_publication_and_copy_gates=True,replay_and_all_owner_cache_exact=True,
        forbidden_attention_nonzero=0,scripted=reports)
