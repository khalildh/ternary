import json

import numpy as np
import pytest

from tfs import task_fuzz as F
from tfs import tools as TL


def test_family_split_excludes_values_and_generation_seed():
    families, ids, templates = {}, set(), set()
    for split in F.SPLITS:
        cases = list(F.generate(35, split, seed=123))
        assert cases == list(F.generate(35, split, seed=123))
        for case in cases:
            assert case['id'] not in ids
            ids.add(case['id'])
            assert families.setdefault(case['family'], split) == split
            assert F.split_of(case['task']) == split
            assert case['template'].startswith(split+':')
            F.evaluate(case['task'])
            templates.add(case['template'])
    assert len(templates) == 6
    a = dict(pattern='single', nodes=[dict(id='n0', skill='calc', op='add', args=[1, 2])], result='n0')
    b = dict(pattern='single', nodes=[dict(id='n0', skill='calc', op='add', args=[999, 0])], result='n0')
    assert F.family(a) == F.family(b)
    assert F.split_of(a) == F.split_of(b)


def test_generator_covers_composition_and_error_classes():
    tags = set()
    for split in F.SPLITS:
        cases = list(F.generate(35, split, seed=4))
        assert cases[0]['mode'] == 'direct'
        tags.update(t for case in cases for t in case['coverage'])
    assert {f'pattern:{p}' for p in F.PATTERNS} <= tags
    assert {'mode:direct', 'mode:delegated', 'value:zero', 'operation:sort/count'} <= tags


def test_oracle_rejects_invalid_dag_and_bounds():
    with pytest.raises(ValueError, match='forward'):
        F.evaluate(dict(nodes=[dict(id='n0', skill='calc', op='add', args=[F.ref('n1'), 1])], result='n0'))
    with pytest.raises(ValueError, match='domain'):
        F.oracle('calc', 'add', [-1, 1])
    assert F.oracle('calc', 'div', [1, 0]) == {'error': 'calc_err'}


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    ts = TL.Toolset.plan(300, ['calc', 'sort'])
    v = F.CompiledVerifier(ts, tmp_path_factory.mktemp('fuzz-circuits'))
    return ts, v


def case(mode='direct'):
    task = dict(pattern='mixed', nodes=[dict(id='n0',skill='sort',op='max',args=[[1,3,2]]),
                dict(id='n1',skill='calc',op='add',args=[F.ref('n0'),4])], result='n1')
    return dict(id=F.fingerprint(task), family=F.family(task), task=task, mode=mode, question='Return max(1,3,2)+4.')


def test_real_compiled_skills_match_oracle_and_mask_forced_tokens(compiled):
    ts, verifier = compiled
    result = F.execute(case(), ts, lambda s: [x+1 for x in s.encode()], verifier)
    assert result['answer'] == 7
    assert result['verification']['all_next_tokens_equal']
    ids, mask = result['document']['ids'], result['document']['mask']
    for call in result['calls']:
        lo, hi = call['span']
        assert mask[lo:lo+len(call['input_tokens'])] == [1]*len(call['input_tokens'])
        assert mask[lo+len(call['input_tokens']):hi] == [0]*len(call['forced_tokens'])
        assert hi <= len(ids)


def test_compiled_verifier_rejects_corrupted_expected_trace(compiled):
    ts, verifier = compiled
    w = F.WitnessWriter(ts)
    w.put([0]); w.put(ts.get('calc').lay.call(1, 'add', 2), True)
    w.expected[-2] = 123
    with pytest.raises(AssertionError, match='compiled/reference'):
        verifier.verify(w)
    w.expected.pop()
    with pytest.raises(AssertionError, match='incomplete'):
        verifier.verify(w)


def test_no_tool_control_has_no_skill_calls(compiled):
    ts, verifier = compiled
    c = case('no_tool')
    c['task'] = dict(pattern='single', nodes=[dict(id='n0',skill='calc',op='add',args=[2,3])],result='n0')
    c['question'] = 'What is 2+3?'
    result = F.execute(c,ts,lambda s:[x+1 for x in s.encode()],verifier)
    assert result['answer'] == 5 and result['calls'] == []
    assert result['verification']['all_next_tokens_equal']


def test_failed_certification_is_saved_and_not_exported(tmp_path, monkeypatch, compiled):
    _, verifier = compiled
    monkeypatch.setattr(F,'CompiledVerifier',lambda *_a,**_kw:verifier)
    def broken(*_a,**_kw): raise AssertionError('injected circuit mismatch')
    monkeypatch.setattr(F,'execute',broken)
    with pytest.raises(AssertionError,match='injected'):
        F.build(tmp_path/'bad',count=1,actor=False)
    failure = json.loads((tmp_path/'bad/failure.json').read_text())
    assert failure['case']['generator_seed'] == 0 and failure['case']['split'] == 'train'
    assert not (tmp_path/'bad/sft/train.bin').exists()


def test_unknown_skill_cannot_be_silently_skipped(tmp_path):
    with pytest.raises(ValueError, match='silently omitted'):
        F.CompiledVerifier(TL.Toolset.plan(300,['calc','fs']), tmp_path)
    with pytest.raises(ValueError, match='both calc and sort'):
        F.CompiledVerifier(TL.Toolset.plan(300,['calc']), tmp_path)


def test_delegation_witness_uses_actual_controller_weights(compiled, tmp_path):
    from tfs.task_fuzz_actor import ActorVerifier
    ts, verifier = compiled
    result = F.execute(case('delegated'), ts, lambda s:[x+1 for x in s.encode()], verifier)
    controller = ActorVerifier(tmp_path/'controller', lambda s:[x+1 for x in s.encode()])
    witness = controller.run(result)
    assert witness['all_state_cells_equal'] and witness['result'] == 1
    assert witness['native_actor_token_replay'] is False
    assert witness['graph_sha256']
    kinds = {t['event'][0] for t in witness['transitions']}
    from tfs import actor_ref as A
    assert {A.SPAWN,A.WAIT,A.ANSWER,A.CALL,A.RESULT,A.ACK} <= kinds
    assert any(t['state_after'][controller.cfg.at(0)] == A.WAITING for t in witness['transitions'])


def test_dataset_writer_produces_wide_disjoint_files(tmp_path, monkeypatch, compiled):
    # Reuse the actual exported circuits while exercising the standalone builder.
    ts, verifier = compiled
    monkeypatch.setattr(F, 'CompiledVerifier', lambda *_a, **_kw: verifier)
    manifest = F.build(tmp_path/'dataset', count=2, seed=7, actor=False)
    assert manifest['actor_sft_exported'] is False
    assert manifest['corpus_dtype'] == 'uint32'
    assert not (tmp_path/'dataset/heldout/train.bin').exists()
    for split in F.SPLITS:
        directory = tmp_path/'dataset'/('heldout' if split == 'test' else 'sft')
        name = 'eval' if split == 'test' else split
        ids = np.fromfile(directory/f'{name}.bin', np.uint32)
        mask = np.fromfile(directory/f'{name}.mask.bin', np.uint8)
        assert len(ids) == len(mask) > 0 and np.isin(mask,[0,1]).all()
        assert json.loads((directory/'meta.json').read_text())['dtype'] == 'uint32'
    with pytest.raises(FileExistsError): F.build(tmp_path/'dataset',count=1)


def test_checkpoint_tokenizer_and_chat_template_roundtrip(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    # Character-level fixture with real tokenizer serialization and chat role IDs.
    vocab = {s:i for i,s in enumerate(['<bos>', '<unk>', '<|user|>', '<|assistant|>', '<|end|>'])}
    vocab.update({chr(i):len(vocab)+i-32 for i in range(32,127)})
    tok = Tokenizer(models.WordLevel(vocab, unk_token='<unk>'))
    tok.pre_tokenizer = pre_tokenizers.Split('', behavior='isolated')
    ts = TL.Toolset.plan(tok.get_vocab_size(), ['calc','sort'])
    step = tmp_path/'prepared'
    step.mkdir()
    ts.export(step, log=lambda *_:None)
    tok.save(str(step/'tokenizer.json'))
    out = tmp_path/'dataset'
    manifest = F.build(out, count=1, step=step, actor=False)
    assert manifest['toy_byte_codec'] is False and manifest['tokenizer_sha256']
    assert (out/'sft/tokenizer.json').read_bytes() == (step/'tokenizer.json').read_bytes()
    for split in F.SPLITS:
        episode = json.loads((out/f'{split}.jsonl').read_text())
        doc = episode['skill_document']
        assert doc['ids'][:2] == [0, vocab['<|user|>']]
        assert doc['mask'][:2] == [0,0]
        assert doc['ids'][-1] == vocab['<|end|>'] and doc['mask'][-1] == 1
        assert vocab['<|assistant|>'] in doc['ids']
