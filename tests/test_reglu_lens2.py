"""tfs/reglu_lens2.py: the tensor-level forward equals the decoder and the shipped circuit, the margin decomposition
is exact, and the leaf mechanism's decisive interventions hold. Skips without the trained checkpoint (a local build
product, docs/reglu_lens.md) or the circuit archive (python -m tfs.reglu_weights)."""
import numpy as np
import pytest
from tfs import actor_mid_data as D
from tfs import reglu_lens as RL

needs_checkpoint = pytest.mark.skipif(not RL.source('checkpoint').exists() or not RL.source('data').exists(),
                                      reason='no trained checkpoint (docs/reglu_lens.md, SOURCES)')
CASE = (1, 9, 0)        # a held-out leaf: BOS BOOK_A 1 + 9 =


@pytest.fixture(scope='module')
def model():
    from tfs import reglu_lens2 as L2
    return L2.Model()


@needs_checkpoint
def test_forward_equals_decoder(model):
    from tern import intref_hybrid as H
    from tern import intref_hybrid_decode as HD
    a, b, book = CASE
    cfg, par = HD.load_params(RL.source('checkpoint'))
    dec = HD.Decoder(cfg, par, tmax=160)
    inj = np.eye(31, dtype=np.int64)[a + b] @ model.projection
    dec.block_transform = lambda l, x, p: H.clampc(x + inj, H.I32MAX) if l == D.CUT and p[0] == 6 else x
    for t in D.leaf(a, b, book) + [D.PUBLISH]:
        lg = dec.step([t])
    got, _ = model.leaf(a, b, book)
    assert np.array_equal(lg[0], got)
    assert int(np.argmax(got)) == D.encoded(a + b, book)


@needs_checkpoint
def test_margin_terms_sum_exactly(model):
    from tfs import reglu_lens2 as L2
    cap = {}
    lg, _ = model.leaf(*CASE, capture=cap)
    t = D.encoded(CASE[0] + CASE[1], CASE[2])
    M, terms = L2.margin_terms(model, cap, t, L2.runner_up(lg, t))
    assert M > 0 and sum(terms.values()) == M
    assert len([k for k in terms if k.startswith('ffn4.p')]) == 64


@needs_checkpoint
def test_book_and_sum_paths(model):
    """The book enters through block 4's cache entries of BOOK and '+'; the sum through the skill's one-hot."""
    from tfs import reglu_lens2 as L2
    a, b, book = CASE
    _, own = model.leaf(a, b, book)
    _, other = model.leaf(a, b, 1 - book)
    cache = own.copy()
    for pos in (1, 3):
        for k in ('KT', 'KS', 'VT', 'VS'):
            getattr(cache, k)[L2.BLOCK4, pos] = getattr(other, k)[L2.BLOCK4, pos]
    lg, _ = model.leaf(a, b, book, cache=cache)
    assert int(np.argmax(lg)) == D.encoded(a + b, 1 - book)
    lg, _ = model.leaf(a, b, book, s=a + b + 3, cache=own.copy())
    assert int(np.argmax(lg)) == D.encoded(a + b + 3, book)


@needs_checkpoint
def test_circuit_equals_tensor_forward(model):
    from tfs import reglu_lens2 as L2
    net = RL.LensNetwork.load()
    r = RL.fresh(net, D.leaf(*CASE), limit=8)
    lg = r.bank_at(L2.PUBLISH_FINISH)[net.output_wires('logits')]
    ref, _ = model.leaf(*CASE)
    assert np.array_equal(lg, ref)


@needs_checkpoint
def test_root_operand_lives_in_block2_v_entry(model):
    """nested(0 + 16, A): the root writes 4; the block-2 V entry of 0 + 12 at the operand slot makes it write 12."""
    from tfs import reglu_lens2 as L2
    toks, cache, _ = L2.root(model, ('nested', 0, 16, 0))
    assert L2.written(toks) == ['0', '4']
    _, donor, _ = L2.root(model, ('nested', 0, 12, 0))
    cache = cache.copy()
    cache.VT[L2.BLOCK2, 5], cache.VS[L2.BLOCK2, 5] = donor.VT[L2.BLOCK2, 5], donor.VS[L2.BLOCK2, 5]
    assert L2.written(L2.root_from(model, ('nested', 0, 16, 0), cache)) == ['0', '12']


def test_conversation_copies_are_exact():
    """On the shipped circuit: a delegated child's copied operand is the root's written token with coefficient 1,
    and editing that token in token memory alone changes the child's copy."""
    from tfs import reglu_lens2 as L2
    prov_dir = RL.OUT / 'inline' / 'nodes.json'
    if not prov_dir.exists():
        pytest.skip('no provenance sidecar (python -m tfs.reglu_lens provenance)')
    net = RL.LensNetwork.load()
    conv = L2.Conversation(net, ('delegate', 1, 9, 0))
    p = next(i for i in range(conv.n) if conv.kind[i] == 'copy' and conv.tokens[i] == D.NUM + 9)
    conv.run.bank_at(L2.begin_tick(p))
    r = RL.attribute(net, int(net.output_wires('t', p)), prov=RL.Provenance())
    (key, (coef, value)), = r['leaves'].items()
    src = next(i for i in range(p) if conv.owners[i] == 0 and conv.tokens[i] == D.NUM + 9 and conv.kind[i] == 'learned')
    assert coef == 1 and value == D.NUM + 9 and RL.leaf_key(net, RL.Provenance(), key, 'element') == f'state.t[{src}]'
    assert p in conv.changed(conv.token_patch(src))


def test_proved_transplant_states(tmp_path):
    """The two state sequences the STARK proves: they start apart only in block 2's V entry at the operand slot, and
    the root then writes 12 (patched) or 4 (unpatched) on the shipped circuit."""
    from tfs import reglu_lens2 as L2
    s = L2.proof_states(tmp_path)
    assert s['unpatched']['t13'] == '4' and s['patched']['t13'] == '12'
    c = L2.proof_claim(tmp_path)
    assert c['ports'] == ['VS', 'VT'] and c['layer_slot'] == {'VS': [(1, 5)], 'VT': [(1, 5)]}
    assert c['start_states_differ'] == 108 and c['patched_final_t13'] == '12'
